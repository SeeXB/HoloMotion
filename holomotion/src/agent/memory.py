"""Store decision history and non-causal physical feedback."""

import csv
from collections import defaultdict

from holomotion.src.agent.controller import ROLES, pair
from holomotion.src.agent.io import append, digest, lines, read
from holomotion.src.agent.policy import parse_group


def historical(repo):
    folder = repo / "physx_handoff_20261221_0153/stats/final"

    def rows(name):
        return list(csv.DictReader((folder / name).open()))

    facts = []
    for x in rows("pooled.csv"):
        if int(x["switch"]) == 0 or (
            x["src"] == "V10" and x["dst"] == "V9" and x["switch"] == "216"
        ):
            facts.append(
                {
                    k: x[k] if k in ["src", "dst"] else int(x[k])
                    for k in (
                        "src",
                        "dst",
                        "switch",
                        "n",
                        "successes",
                        "pass216",
                        "pass262",
                        "pass282",
                        "pass342",
                    )
                }
            )
    handoff = next(
        x
        for x in rows("paired_pooled.csv")
        if (x["src"], x["dst"], x["gate"], x["stage"], x["subset"])
        == ("V9", "V10", "262", "final", "all_matched")
    )
    warm = read(
        repo
        / (
            "outputs/hoi/grip_radius_v9_lift030_20261218/joint30k/solo/"
            "evaluation/eval_10000.json"
        )
    )
    assert (warm["successes"], warm["n"]) == (3449, 4096)
    return dict(
        kind="historical",
        experiment_id="V9 V10 IP",
        model_id=None,
        decision_id=None,
        scope=(
            "Frozen co actors. Three disturbance batches per model, one "
            "training seed. Not agent decisions or independent training "
            "replicas."
        ),
        confidence="measured, protocol-specific",
        source=[
            str(folder.relative_to(repo) / n)
            for n in ["pooled.csv", "paired_pooled.csv"]
        ]
        + ["grip_radius_v9_lift030_20261218/joint30k/STATUS.md"],
        co=facts,
        co_v9_to_v10_f262={
            k: int(handoff[k]) for k in ("n", "rescued", "lost")
        },
        solo_v9_warm_10k=dict(successes=warm["successes"], n=warm["n"]),
    )


def compact(obs):
    def one(x):
        p = x["physical"]
        return dict(
            step=x["step"],
            overall=p["overall"],
            phases=p["phases"],
            failure=p["failure_phase"],
            progress=p["completed_from_start_le120"],
            world={
                h: v["overall"]
                for h, v in x["world"].get("horizons", {}).items()
            },
            fps=round(x["env_fps"], 2),
            actor_updates=x["actor_updates"],
        )

    return {k: one(x) for k, x in obs.items()}


def change(a, b):
    return {
        k: round(b[k] - x, 5)
        for k, x in a.items()
        if type(x) in (float, int) and type(b.get(k)) in (float, int)
    }


def performance_delta(before, after):
    def one(a, b):
        def delta(key):
            return {
                p: change(x, b[key][p])
                for p, x in a[key].items()
                if p in b[key]
            }

        return dict(
            overall=change(a["overall"], b["overall"]),
            fps=round(b["fps"] - a["fps"], 2),
            phases=delta("phases"),
            progress=delta("progress"),
            world=delta("world"),
            failure=b["failure"],
        )

    return {k: one(before[k], after[k]) for k in ROLES}


def activation(root, v, step):
    acc = defaultdict(
        lambda: dict(
            exposed=0.0,
            condition_met=0.0,
            accepted=0.0,
            active=0.0,
            loss_sum=0.0,
            feature_slope_sum=0.0,
        )
    )
    for r in ROLES:
        for m in lines(root / (r + "_metrics.jsonl")):
            if m["step"] > step:
                continue
            for x in m["transfer"]:
                if x["version"] != v:
                    continue
                group = acc[x["rule"]["rule_id"]]
                for k in group:
                    group[k] += x[k]
    return {
        k: {f: round(z, 6) for f, z in x.items()}
        | dict(
            trigger_rate=round(x["active"] / x["exposed"], 5)
            if x["exposed"]
            else 0.0
        )
        for k, x in acc.items()
    }


def concise_feedback(f):
    if not f:
        return None
    out = dict(
        version=f["version"],
        window=f["window"],
        evidence="PhysX training deltas, correlation only",
        activation=f["actual_activation"],
    )
    for role, x in f["observed_effect"].items():
        out[role] = dict(
            overall=x["overall"],
            failure=x["failure"],
            fps=x["fps"],
            pass_change={k: v.get("rate") for k, v in x["progress"].items()},
            by_phase={
                k: [
                    v.get(i)
                    for i in ("pass_rate", "lag_cm", "contact", "slip_mm")
                ]
                for k, v in x["phases"].items()
            },
            world_box_change={
                k: v.get("box_cm") for k, v in x["world"].items()
            },
        )
    return out


class Memory:
    def __init__(self, root, repo, info, model):
        self.path = root / "agent_memory.jsonl"
        self.info = info
        self.root = root
        self.model = model
        if not self.path.exists():
            append(self.path, historical(repo))
        data = lines(self.path)
        self.history = data[0]
        self.records = {
            x["version"]: x for x in data if x["kind"] == "decision"
        }
        self.effects = {
            x["version"]: x for x in data if x["kind"] == "feedback"
        }

    def open(self, rec):
        if rec["version"] in self.records:
            return
        d = rec["decision"]
        step = rec["step"]
        obs = pair(self.root, step)
        if rec["feedback"]:
            self.store(rec["feedback"], d)
        entry = dict(
            kind="decision",
            experiment_id=self.info["experiment_id"],
            decision_id=d["decision_id"],
            version=rec["version"],
            model_id=rec["model_id"],
            training_step=step,
            applied=rec["ack"]["step"],
            observation_summary=compact(obs),
            available_experience_groups=sorted(
                obs["solo"]["groups"] | obs["co"]["groups"]
            ),
            hypothesis=d["hypothesis"],
            selected_rules=d["rules"],
            expected_effect=[r["expected_effect"] for r in d["rules"]],
            actual_activation=None,
            observed_effect=None,
            confidence=d["confidence"],
            failure_reason=None,
            reflection=d["reflection"],
            next_action=d["action"],
            digest=digest(d),
        )
        self.records[rec["version"]] = entry
        append(self.path, entry)

    def feedback(self, obs):
        v = obs["co"]["control"]["active_version"]
        if v == 0:
            return
        base = self.records[v]
        step = obs["co"]["step"]
        return dict(
            version=v,
            window=[base["training_step"], base["applied"], step],
            actual_activation=activation(self.root, v, step),
            observed_effect=performance_delta(
                base["observation_summary"], compact(obs)
            ),
        )

    def store(self, f, d):
        v = f["version"]
        if v in self.effects:
            return
        act = f["actual_activation"]
        entry = (
            self.records[v]
            | f
            | dict(
                kind="feedback",
                reflection=d["reflection"] if d else None,
                next_action=d["action"] if d else None,
                evidence="online correlation only",
                failure_reason="no_activation"
                if self.records[v]["selected_rules"]
                and not any(x["active"] for x in act.values())
                else None,
            )
        )
        self.effects[v] = entry
        append(self.path, entry)

    def finish(self, obs):
        f = self.feedback(obs)
        if f:
            self.store(f, None)

    def retrieve(
        self,
        *,
        phase=None,
        failure=None,
        recipient=None,
        contact=None,
        trend=None,
        version=None,
        limit=3,
    ):
        matches = []
        for v, x in self.effects.items():
            if version and version != v:
                continue
            for role in [recipient] if recipient else ROLES:
                baseline = x["observation_summary"][role]
                if failure and baseline["failure"] != failure:
                    continue
                rules = [
                    r
                    for r in x["selected_rules"]
                    if r["direction"].endswith("_to_" + role)
                    and (not phase or parse_group(r["group_id"])[3] == phase)
                ]
                if not rules and phase:
                    continue
                if not rules and x["selected_rules"]:
                    continue
                key = phase or baseline["failure"]
                if not key:
                    continue
                perf = x["observed_effect"][role]["phases"][key]
                delta = perf.get("pass_rate")
                if trend == "positive" and (delta is None or delta <= 0):
                    continue
                if trend == "negative" and (delta is None or delta >= 0):
                    continue
                base = baseline["phases"][key]["contact"]
                dist = (
                    abs(contact - base)
                    if contact is not None and base is not None
                    else 1
                    if contact is not None
                    else 0
                )
                matches.append(
                    (
                        dist,
                        abs(delta or 0) if trend else v,
                        dict(
                            version=v,
                            role=role,
                            phase=key,
                            failure=baseline["failure"],
                            baseline_contact=base,
                            pass_rate_delta=delta,
                            lag_delta=perf.get("lag_cm"),
                            groups=[r["group_id"] for r in rules],
                            reflection=x["reflection"],
                            evidence="correlation only",
                        ),
                    )
                )
        return [
            x[2] for x in sorted(matches, key=lambda x: (x[0], -x[1]))[:limit]
        ]
