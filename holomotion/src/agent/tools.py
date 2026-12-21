"""Stateless tool protocol bound to a single matched physical observation."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from holomotion.src.agent.controller import ROLES
from holomotion.src.agent.io import encoded
from holomotion.src.agent.memory import concise_feedback
from holomotion.src.agent.policy import (
    PHASES,
    Decision,
    Id,
    Short,
    Strict,
    validate,
)

Role = Literal["solo", "co"]
Phase = Literal[
    "approach",
    "crouch",
    "contact",
    "grasp",
    "initial_lift",
    "lift",
    "hold",
    "lower",
    "release",
]


class Empty(Strict):
    pass


class PhaseRequest(Strict):
    phase: Phase


class PhaseReport(Strict):
    phase: Phase
    solo: dict
    co: dict


class Status(Strict):
    step: int
    solo: dict
    co: dict


class Search(Strict):
    donor: Role | None = None
    source: Literal["physx", "imagined"] | None = None
    origin: Literal["natural_execution", "reference_initialized"] | None = None
    sign: Literal["positive", "negative"] | None = None
    phase: Phase | None = None
    lane: str | None = Field(default=None, max_length=24)
    limit: int = Field(default=8, ge=1, le=18)
    offset: int = Field(default=0, ge=0, le=4096)


class Groups(Strict):
    matches: int
    groups: list[dict]


class Inspect(Strict):
    group_id: str = Field(max_length=105)


class Detail(Strict):
    group_id: str
    summary: dict
    recent: list[dict]


class World(Strict):
    role: Role
    horizon: Literal[1, 8, 24]


class WMReport(Strict):
    role: Role
    horizon: int
    reliability: dict


class History(Strict):
    phase: Phase | None = None
    failure: Phase | None = None
    recipient: Role | None = None
    contact: float | None = Field(default=None, ge=0, le=1)
    trend: Literal["positive", "negative"] | None = None
    version: int | None = Field(default=None, ge=1)
    limit: int = Field(default=3, ge=1, le=4)


class Memories(Strict):
    episodes: list[dict]


class Evaluation(Strict):
    feedback: dict | None


class Update(Strict):
    decision_id: Id
    base_version: int
    issued_at_step: int
    hypothesis: Short
    reflection: Short
    decision_summary: Short
    confidence: float
    review_after_steps: int
    valid_for_steps: int
    metrics_to_watch: list[Short]


class Disable(Update):
    rule_id: Id


class Rollback(Update):
    rollback_version: int = Field(ge=1)


def tiny(gid, g):
    return dict(
        id=gid,
        eligible=g["mass"],
        physical=g["physical_mass"],
        peak=g["peak_frame"],
        coverage=g["frame_coverage"],
        box_cm=g["box_cm"],
        contact=g["contact"],
        fail=g["failure_frequency"],
    )


def summary(obs):
    keys = (
        "elapsed_s remaining actor_updates world_updates env_fps "
        "experience_through actor_grad_norm control"
    ).split()
    out = {k: obs[k] for k in keys}
    p = obs["physical"]
    out.update(
        physx=p["overall"],
        failure_phase=p["failure_phase"],
        training_conditional=p["completed_from_start_le120"],
        ground_sr=p["complete_ground_sr"],
        ground_n=p["ground_evaluation_n"],
        stages={
            k: [
                x[q]
                for q in (
                    "samples",
                    "failures",
                    "entered",
                    "pass_rate",
                    "lag_cm",
                    "contact",
                    "slip_mm",
                    "box_cm",
                    "rotation_deg",
                )
            ]
            for k, x in p["phases"].items()
        },
        world={
            h: x["overall"]
            for h, x in obs["world"].get("horizons", {}).items()
        },
    )
    return out


class Toolbox:
    registry = {
        "get_training_status": (
            Empty,
            Status,
            "Both trainers. PhysX random starts, no cold evaluation.",
        ),
        "get_phase_metrics": (
            PhaseRequest,
            PhaseReport,
            "Detailed online metrics and counts by phase.",
        ),
        "compare_solo_co_capability": (
            PhaseRequest,
            PhaseReport,
            "Compare identical phases and eligible group support.",
        ),
        "list_experience_groups": (
            Search,
            Groups,
            "Search eligible donor groups ordered by mass. Copy exact IDs.",
        ),
        "inspect_experience_group": (
            Inspect,
            Detail,
            "Frame support, contact, slip, errors, peak vector and usage.",
        ),
        "get_world_model_reliability": (
            World,
            WMReport,
            "Model error against real replay at a horizon by phase.",
        ),
        "get_transfer_history": (
            History,
            Memories,
            "Previous windows filtered by phase, prior failure or "
            "similar contact and pass trend.",
        ),
        "evaluate_previous_decision": (
            Empty,
            Evaluation,
            "Latest post-minus-pre deltas and actual use.",
        ),
        "get_best_known_policy": (
            History,
            Memories,
            "Largest positive phase pass deltas. Correlations only.",
        ),
        "apply_transfer_policy": (
            Decision,
            Decision,
            "Commit complete policy. Use [] for no rules.",
        ),
        "disable_transfer_rule": (
            Disable,
            Decision,
            "Commit previous rules minus one named rule.",
        ),
        "rollback_transfer_policy": (
            Rollback,
            Decision,
            "Commit the rules of an earlier accepted version.",
        ),
        "schedule_next_review": (
            Update,
            Decision,
            "Commit unchanged rules with a new lifetime and review.",
        ),
    }
    actions = set(list(registry)[-4:])

    def __init__(self, memory, obs, old, feedback):
        self.memory = memory
        self.obs = obs
        self.old = old
        self.feedback = feedback
        self.cfg = memory.info["config"]
        self.step = obs["solo"]["step"]
        self.version = obs["solo"]["control"]["version"]
        self.groups = obs["solo"]["groups"] | obs["co"]["groups"]
        self.queried = False

    @classmethod
    def schemas(cls):
        return [
            dict(
                type="function",
                function=dict(
                    name=k,
                    description=desc,
                    parameters=input_schema.model_json_schema(),
                ),
            )
            for k, (input_schema, _, desc) in cls.registry.items()
        ]

    def call(self, name, args):
        inp, out, _ = self.registry[name]
        q = inp.model_validate(args)
        if name in self.actions:
            return self.action(name, q)
        result = out.model_validate(self.query(name, q))
        self.queried = True
        return result

    def query(self, name, q):
        if name == "get_training_status":
            return dict(
                step=self.step, **{r: summary(self.obs[r]) for r in ROLES}
            )
        if name in ("get_phase_metrics", "compare_solo_co_capability"):
            result = {"phase": q.phase}
            for r in ROLES:
                p = self.obs[r]["physical"]["phases"][q.phase]
                if name == "compare_solo_co_capability":
                    g = [
                        x
                        for x in self.obs[r]["groups"].values()
                        if x["phase"] == q.phase
                    ]
                    p = p | dict(
                        by_source_sign={
                            s + "_" + k: sum(
                                x["mass"]
                                for x in g
                                if x["source"] == s and x["sign"] == k
                            )
                            for s in ("physx", "imagined")
                            for k in ("positive", "negative")
                        },
                        low_physical_support=sum(
                            x["physical_mass"] == 0 for x in g
                        ),
                        geometry="short box"
                        if r == "solo"
                        else "long box with distinct facing A/B",
                    )
                result[r] = p
            return result
        if name == "list_experience_groups":
            filters = q.model_dump(
                exclude_none=True, exclude={"limit", "offset"}
            )
            groups = [
                tiny(gid, g)
                for gid, g in self.groups.items()
                if all(g[k] == v for k, v in filters.items())
            ]
            groups.sort(key=lambda x: -x["eligible"])
            return dict(
                matches=len(groups),
                groups=groups[q.offset : q.offset + q.limit],
            )
        if name == "inspect_experience_group":
            g = self.groups[q.group_id]
            alt = (
                q.group_id.replace(":imagined:", ":physx:")
                if g["source"] == "imagined"
                else q.group_id.replace(":physx:", ":imagined:")
            )
            other = self.groups.get(alt)
            gap = (
                None
                if other is None
                else {
                    k: round(g[k] - other[k], 5)
                    for k in (
                        "contact",
                        "box_cm",
                        "lag_cm",
                        "rotation_deg",
                        "slip_mm",
                    )
                    if g[k] is not None and other[k] is not None
                }
            )
            matches = []
            for v, x in reversed(list(self.memory.effects.items())):
                for rule in x["selected_rules"]:
                    if rule["group_id"] == q.group_id:
                        role = rule["direction"].split("_to_")[1]
                        matches.append(
                            dict(
                                version=v,
                                activation=x["actual_activation"].get(
                                    rule["rule_id"]
                                ),
                                change=x["observed_effect"][role]["phases"][
                                    g["phase"]
                                ].get("pass_rate"),
                            )
                        )
            return dict(
                group_id=q.group_id,
                summary=g
                | dict(
                    stratum_minus_other_source=gap,
                    confidence_inputs=["physical_mass", "frame_coverage"],
                    used_rules=len(matches),
                    cold_sr=None,
                ),
                recent=matches[:4],
            )
        if name == "get_world_model_reliability":
            wm = self.obs[q.role]["world"]
            return dict(
                role=q.role,
                horizon=q.horizon,
                reliability=wm.get("horizons", {}).get(str(q.horizon), wm),
            )
        if name == "evaluate_previous_decision":
            return dict(feedback=concise_feedback(self.feedback))
        if name in ("get_transfer_history", "get_best_known_policy"):
            opts = q.model_dump()
            if name == "get_best_known_policy":
                opts["trend"] = "positive"
            return dict(episodes=self.memory.retrieve(**opts))
        raise ValueError("Unknown tool")

    def action(self, name, q):
        old = self.old["rules"] if self.old else []
        if name == "apply_transfer_policy":
            d = q
        else:
            data = q.model_dump()
            action = "KEEP"
            rules = old
            if name == "disable_transfer_rule":
                rule = data.pop("rule_id")
                rules = [r for r in old if r["rule_id"] != rule]
                if len(rules) == len(old):
                    raise ValueError("Rule ID not active")
                action = "REDUCE" if rules else "DISABLE"
            if name == "rollback_transfer_policy":
                action = "ROLLBACK"
            d = Decision(**data, action=action, rules=rules)
        if d.action == "ROLLBACK":
            if (
                d.rollback_version not in self.memory.records
                or d.rollback_version >= self.version
            ):
                raise ValueError("Unknown earlier version")
            d = Decision.model_validate(
                d.model_dump()
                | dict(
                    rules=self.memory.records[d.rollback_version][
                        "selected_rules"
                    ]
                )
            )
        if d.action == "KEEP" and old != d.model_dump()["rules"]:
            raise ValueError("KEEP cannot change rules")
        if d.decision_id in {
            x["decision_id"] for x in self.memory.records.values()
        }:
            raise ValueError("Duplicate decision_id")
        if self.memory.info["mode"] == "precheck" and not self.version:
            if not self.queried:
                raise ValueError(
                    "First query one data tool for this connectivity test."
                )
            if not any(
                r.weight_multiplier * r.accept_probability > 0 for r in d.rules
            ):
                raise ValueError("Test a nonzero rule.")
        legal = dict(self.groups)
        if d.action in ("KEEP", "ROLLBACK"):
            for r in d.rules:
                legal[r.group_id] = {"frames": [r.frame_range[0]]}
        return validate(d, self.version, self.step, self.cfg, legal)

    def prompt(self):
        candidates = []
        for r in ROLES:
            seq = sorted(
                self.obs[r]["groups"].items(), key=lambda x: -x[1]["mass"]
            )
            seen = set()
            for gid, g in seq:
                key = g["source"], g["sign"], g["lane"] == "shared_box"
                if key in seen:
                    continue
                candidates.append(tiny(gid, g))
                seen.add(key)
        system = (Path(__file__).parent / "prompts/system.md").read_text()
        if self.memory.info["mode"] == "precheck":
            system += (
                "\nConnectivity test with a short deadline. On version 0 "
                "first query one data tool then test one or two supported "
                "box position rules with nonzero weight and probability, "
                "broad supported phase and no conditions. Later assess real "
                "activation and change the strategy. Respond quickly."
            )
        context = dict(
            early_review_alerts=getattr(self, "alerts", []),
            issued_at_step=self.step,
            base_version=self.version,
            review_min=self.cfg["review_min"],
            review_max=self.cfg["review_max"],
            initial_review_hint=self.cfg["initial_review_interval"],
            phase_frames=PHASES,
            online=self.query("get_training_status", Empty()),
            previous_policy=self.old,
            feedback=concise_feedback(self.feedback),
            representative_candidates=candidates,
            history=self.memory.history,
            related=self.memory.retrieve(
                failure=self.obs["co"]["physical"]["failure_phase"], limit=2
            ),
        )
        return [
            dict(role="system", content=system),
            dict(role="user", content=encoded(context)),
        ]
