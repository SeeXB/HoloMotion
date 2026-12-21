"""Physical online metrics are not f0 cold evaluations or imagined outcomes."""

import torch

from holomotion.scripts.weave_hoi.lift.dynamics import contact, rows
from holomotion.src.agent.policy import PHASES
from holomotion.src.env.reference_tracking.mdp import normalize_xi


def ratio(a, b):
    return round(a / b, 6) if b else None


class Observer:
    def __init__(self, c):
        self.c = c
        self.fields = [
            "samples",
            "terminal",
            "reward",
            "box_cm",
            "rotation_deg",
            "lag_cm",
            "contact",
            "all_off",
            "grip_n",
            "slip_mm_total",
            "slip_pairs",
            "offset_cm",
            "completed",
            "nonfailure_end",
            "start_count",
        ]
        self.data = c.q.new_zeros((380, len(self.fields)), dtype=torch.float64)
        self.ends = c.q.new_zeros((380, 380), dtype=torch.float64)

    @torch.no_grad()
    def observe(self, tr, x):
        feat, _, _, touch, metrics, consecutive = x
        lag, cm, deg = metrics[0].unbind(-1)
        hands = touch[0, :, 1:].float()
        hand = feat[0, :, 1:]
        t = tr["f"].long() + 1
        data = torch.stack(
            (
                torch.ones_like(lag),
                tr["term"],
                tr["r"],
                cm,
                deg,
                lag,
                hands.mean(1),
                (hands.sum(1) == 0),
                hand[..., 13].mean(1) * 5,
                hand[..., 3:6].norm(dim=-1).sum(1) * 20,
                consecutive[0, :, 1:].sum(1),
                hand[..., 14].mean(1) * 2,
                tr["done"],
                tr["done"] & ~tr["term"],
                tr["ep_step"] == 0,
            ),
            -1,
        )
        self.data.index_add_(0, t, data.double())
        # Completed episodes by reset frame and last passed frame. Count a
        # failed terminal transition at f as passed only through f-1.
        origin = tr["f"].long() - tr["ep_step"].long()
        self.ends.view(-1).index_add_(
            0, origin * 380 + t - tr["term"].long(), tr["done"].double()
        )

    def snapshot(self):
        x = self.data.cpu().numpy()
        end = self.ends.cpu().numpy()
        self.data.zero_()
        self.ends.zero_()

        def summarize(a, b):
            v = x[a : b + 1].sum(0)
            n = v[0]
            out = dict(
                samples=int(n),
                failures=int(v[1]),
                completed=int(v[12]),
                nonfailure_ends=int(v[13]),
                slip_mm=ratio(float(v[9]), float(v[10])),
                slip_pairs=int(v[10]),
            )
            for j in (2, 3, 4, 5, 6, 7, 8, 11):
                out[self.fields[j]] = ratio(float(v[j]), float(n))
            # All starts at or before the first state of this phase.
            at_risk = int(end[: a + 1, max(a - 1, 0) :].sum())
            passed = int(end[: a + 1, b:].sum())
            out.update(
                entered=at_risk,
                passed=passed,
                pass_rate=ratio(passed, at_risk),
            )
            return out

        stages = {p: summarize(*ab) for p, ab in PHASES.items()}
        natural = end[:121].sum(0)
        prev = int(natural.sum())
        conditional = {}
        for h in (216, 262, 282, 342, 379):
            reached = int(natural[h:].sum())
            conditional[str(h)] = dict(
                passed=reached, denominator=prev, rate=ratio(reached, prev)
            )
            prev = reached
        return dict(
            population="training_physx_random_starts",
            overall=summarize(0, 379),
            phases=stages,
            completed_from_start_le120=conditional,
            complete_ground_sr=None,
            ground_evaluation_n=0,
            failure_phase=max(stages, key=lambda k: stages[k]["failures"])
            if x[:, 1].sum()
            else None,
        )


@torch.no_grad()
def reliability(learner, step):
    """Separate seeded samples; no rollout actor, optimizer or update graph."""
    buf = learner.buffer
    if buf.size < 24:
        return {"available": False, "reason": "insufficient_replay"}
    gen = torch.Generator(device=buf.device).manual_seed(73129 + step)
    w = buf.sample_windows(256, 24, generator=gen)
    mdp = learner.mdp
    state = mdp.unpack_state(w["s"][:, 0])
    out = {}
    for j in range(24):
        last = state
        state = learner.wm.step(
            state, w["a"][:, j], normalize_xi(w["xi"][:, j])
        )
        if j + 1 not in (1, 8, 24):
            continue
        truth = mdp.unpack_state(w["s1"][:, j])
        pred = state[0]
        t = truth[2]
        valid = w["mask"][:, j].bool()
        if not torch.isfinite(pred[valid]).all():
            return dict(available=False, reason="nonfinite_prediction")
        err = (pred[:, :3] - truth[0][:, :3]).norm(dim=-1) * 100
        delta = contact(rows(pred)).float() - contact(rows(truth[0])).float()
        pterm = mdp.failed(pred, state[2], last[1])[0].any(-1)
        aterm = mdp.failed(truth[0], t, mdp.unpack_state(w["s"][:, j])[1])[
            0
        ].any(-1)
        m = torch.stack(
            (
                valid,
                err * valid,
                delta.abs().mean((1, 2)) * valid,
                delta.mean((1, 2)) * valid,
                pterm & valid,
                aterm & valid,
            ),
            -1,
        )
        stats = m.new_zeros(380, 6).index_add_(0, t.long(), m).cpu().numpy()

        def row(data):
            n, e, gap, bias, pt, at = data.sum(0).tolist()
            return dict(
                n=int(n),
                box_cm=ratio(e, n),
                contact_gap=ratio(gap, n),
                contact_bias=ratio(bias, n),
                predicted_terminal=ratio(pt, n),
                physical_terminal=ratio(at, n),
            )

        out[str(j + 1)] = dict(
            overall=row(stats),
            phases={k: row(stats[a : b + 1]) for k, (a, b) in PHASES.items()},
        )
    return dict(available=True, source="replay_prefix", horizons=out)
