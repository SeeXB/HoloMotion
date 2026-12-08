"""Project cross-scale experience onto actions observed in the target task."""

from dataclasses import dataclass, fields

import torch


@dataclass(frozen=True)
class Experiment:
    directions: tuple[tuple[str, str], ...] = ()
    representation: str = "object"
    filter_experience: bool = True
    independent: bool = False
    frozen_solo: bool = False
    world_model: bool = False


SOLO_TO_CO = (("SoloCarry", "CoCarry"),)
CO_TO_SOLO = (("CoCarry", "SoloCarry"),)
BIDIRECTIONAL = SOLO_TO_CO + CO_TO_SOLO

EXPERIMENTS = {
    "b1": Experiment(independent=True),
    "b2": Experiment(SOLO_TO_CO),
    "b3": Experiment(CO_TO_SOLO),
    "b4": Experiment(),
    "b5": Experiment(frozen_solo=True),
    "cbpc": Experiment(BIDIRECTIONAL),
    "no-solo-to-co": Experiment(CO_TO_SOLO),
    "no-co-to-solo": Experiment(SOLO_TO_CO),
    "no-filter": Experiment(BIDIRECTIONAL, filter_experience=False),
    "no-object-centric": Experiment(BIDIRECTIONAL, representation="world"),
    "raw-trajectories": Experiment(BIDIRECTIONAL, representation="raw"),
    "cbpc-supermimic": Experiment(BIDIRECTIONAL, world_model=True),
    "no-supermimic": Experiment(BIDIRECTIONAL),
}


@dataclass
class Experience:
    context: torch.Tensor
    effect: torch.Tensor
    phase: torch.Tensor
    contact: torch.Tensor
    success: torch.Tensor
    failure: torch.Tensor
    drop: torch.Tensor
    fall: torch.Tensor
    valid: torch.Tensor
    observation: torch.Tensor
    action: torch.Tensor
    advantage: torch.Tensor
    box_before: torch.Tensor
    box_after: torch.Tensor
    env_slot: torch.Tensor

    @classmethod
    def pack(cls, chunks, *, capacity=None):
        data = {}
        for field in fields(cls):
            stacked = torch.cat(
                [getattr(chunk, field.name) for chunk in chunks]
            )
            data[field.name] = stacked[-capacity:] if capacity else stacked
        return cls(**data)


def _contacts(obs, *, object_frame):
    palms = obs.palm_in_box if object_frame else obs.palm_in_env
    force = (obs.support_force / 15.0).clamp_max(3.0)
    contact = (obs.support_force > 0.5).float()
    if object_frame:
        # Treat the two ends symmetrically. Maintain the distribution across
        # active hands, since a contact centroid can hide an unsupported end.
        palms = palms.abs() * 5.0
    return torch.cat(
        (
            palms.mean(dim=(1, 2)),
            palms.std(dim=(1, 2), unbiased=False),
            force.mean(dim=(1, 2))[:, None],
            contact.mean(dim=(1, 2))[:, None],
        ),
        dim=-1,
    )


def describe_transition(
    obs, step, action, representation: str, *, raw_history=None
) -> Experience:
    nxt = step.observation
    if representation == "object":
        before, after = obs.object_features, nxt.object_features
        before = before * before.new_tensor(
            [10, 10, 10, 3, 3, 3, 0.5, 0.5, 0.5, 1]
        )
        after = after * after.new_tensor(
            [10, 10, 10, 3, 3, 3, 0.5, 0.5, 0.5, 1]
        )
    else:
        before, after = obs.raw_context, nxt.raw_context
    if representation == "raw":
        # Match three contiguous raw states and the immediate next state.
        context = raw_history.flatten(1)
        effect = after
    else:
        current_contacts = _contacts(
            obs, object_frame=representation == "object"
        )
        next_contacts = _contacts(nxt, object_frame=representation == "object")
        context = torch.cat((before, current_contacts), dim=-1)
        effect = torch.cat(
            (after - before, next_contacts - current_contacts), dim=-1
        )
    contact = (obs.support_force > 0.5).float().mean(dim=(1, 2))
    phase = (contact >= 0.5).long() + (obs.raw_context[:, 2] > 0.02).long() * 2
    return Experience(
        context,
        effect,
        phase,
        contact,
        step.outcome.success,
        step.outcome.failure,
        step.outcome.drop,
        step.outcome.fall,
        step.metrics["invalid"] == 0,
        obs.actor,
        action,
        torch.zeros_like(contact),
        obs.raw_context,
        nxt.raw_context,
        torch.arange(contact.shape[0], device=contact.device),
    )


class ExperienceBuffer:
    """Bounded replay, one instance per agent scale."""

    def __init__(self, capacity: int = 8192):
        self.capacity = capacity
        self.data: Experience | None = None

    def extend(self, rollouts, advantage):
        recent = Experience.pack(rollouts)
        recent.advantage = advantage
        chunks = [recent] if self.data is None else [self.data, recent]
        self.data = Experience.pack(chunks, capacity=self.capacity)


@dataclass
class TransferBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    weights: torch.Tensor
    chosen_ids: torch.Tensor


@torch.no_grad()
def project_experience(
    source: Experience, target: Experience, *, filtered: bool, limit: int = 256
) -> tuple[TransferBatch | None, dict[str, int]]:
    """Match source state/effect to a target transition with a feasible action.

    The target learner clones its own action that reproduced the closest
    observed object response. This projection permits different numbers of
    agents and keeps supervised actions inside each task's controls.
    """
    donors = source.valid
    candidates = target.valid
    if filtered:
        donors = (
            donors
            & ~source.failure
            & ((source.advantage > 0) | source.success)
        )
        candidates = candidates & ~target.failure & (target.advantage > 0)
    donor_ids = donors.nonzero(as_tuple=True)[0]
    candidate_ids = candidates.nonzero(as_tuple=True)[0]
    candidate_count = candidate_ids.numel()
    if donor_ids.numel() > limit:
        rank = source.advantage[donor_ids] + 2.0 * source.success[donor_ids]
        donor_ids = donor_ids[rank.topk(limit).indices]
    stats = {
        "donors": donor_ids.numel(),
        "candidates": candidate_count,
        "accepted": 0,
        "accepted_with_contacts": 0,
    }
    if donor_ids.numel() == 0 or candidate_count == 0:
        return None, stats

    context_distance = (
        torch.cdist(source.context[donor_ids], target.context[candidate_ids])
        / source.context.shape[-1] ** 0.5
    )
    effect_distance = (
        torch.cdist(source.effect[donor_ids], target.effect[candidate_ids])
        / source.effect.shape[-1] ** 0.5
    )
    distance = context_distance + 2.0 * effect_distance
    if filtered:
        same_phase = (
            source.phase[donor_ids, None] == target.phase[candidate_ids][None]
        )
        similar_contact = (
            source.contact[donor_ids, None]
            - target.contact[candidate_ids][None]
        ).abs() <= 0.5
        admissible = (
            same_phase
            & similar_contact
            & (context_distance < 0.35)
            & (effect_distance < 0.18)
        )
        distance.masked_fill_(~admissible, torch.inf)
    nearest = distance.min(dim=1)
    accepted = torch.isfinite(nearest.values)
    stats["accepted"] = int(accepted.sum().item())
    if stats["accepted"] == 0:
        return None, stats

    chosen = candidate_ids[nearest.indices[accepted]]
    stats["accepted_with_contacts"] = int(
        (
            (source.contact[donor_ids[accepted]] > 0)
            & (target.contact[chosen] > 0)
        )
        .sum()
        .item()
    )
    quality = source.advantage[donor_ids[accepted]] + target.advantage[chosen]
    weights = (quality.clamp(-3.0, 3.0) - nearest.values[accepted]).softmax(
        dim=0
    )
    return TransferBatch(
        target.observation[chosen],
        target.action[chosen],
        weights * stats["accepted"],
        chosen,
    ), stats
