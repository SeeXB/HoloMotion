"""Export the recorded trainer measurements as tables and figures."""

import csv

from holomotion.src.agent.backbone import ROOT
from holomotion.src.agent.cold import SEEDS
from holomotion.src.agent.controller import ROLES
from holomotion.src.agent.io import encoded, lines, read
from holomotion.src.agent.policy import PHASES, parse_group

GATES = (216, 262, 282, 342)
DIRECTIONS = ("solo_to_co", "co_to_solo")
DIR_LABEL = {"solo_to_co": "单人到双人", "co_to_solo": "双人到单人"}
LABEL = {"solo": "单人", "co": "双人"}


def table(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def share(n, d):
    return n / d if d else None


def percent(x):
    return "无样本" if x is None else f"{x * 100:.3f}%"


def numeric(x):
    return "—" if x is None else f"{x:+.3f}"


def metrics(root):
    training = []
    transfer = []
    for role in ROLES:
        for q in lines(root / f"{role}_metrics.jsonl"):
            p = q["physical"]
            base = {
                k: v
                for k, v in q.items()
                if k not in ("physical", "transfer", "world", "control")
            }
            base.update(
                q["control"],
                population=p["population"],
                failure_phase=p["failure_phase"],
            )
            base.update(p["overall"])
            for h, v in p["completed_from_start_le120"].items():
                base.update(
                    {f"train_start_le120_{h}_{k}": y for k, y in v.items()}
                )
            for h, v in q["world"].get("horizons", {}).items():
                base.update(
                    {f"wm_{h}_{k}": y for k, y in v["overall"].items()}
                )
            for phase, values in p["phases"].items():
                base.update({phase + "_" + k: y for k, y in values.items()})
            training.append(base)
            for t in q["transfer"]:
                r = t["rule"]
                donor, s, o, phase, lane, sign = parse_group(r["group_id"])
                transfer.append(
                    dict(
                        observation=q["step"],
                        **{k: v for k, v in t.items() if k != "rule"},
                        donor=donor,
                        source=s,
                        origin=o,
                        phase=phase,
                        lane=lane,
                        sign=sign,
                        **{
                            k: v
                            for k, v in r.items()
                            if k
                            not in (
                                "expected_effect",
                                "conditions",
                                "frame_range",
                            )
                        },
                        first=r["frame_range"][0],
                        last=r["frame_range"][1],
                        conditions=encoded(r["conditions"]),
                        actor_loss_contribution=t["loss_sum"] / (4096 * 24),
                    )
                )
    table(root / "training_metrics.csv", training)
    table(root / "transfer_history.csv", transfer)
    return training, transfer


def score_row(role, protocol, seed, score, gate_counts):
    n = score["n"]
    row = dict(
        task=role,
        protocol=protocol,
        seed=seed,
        step=10000,
        n=n,
        supported=score.get("supported"),
        successes=score["successes"],
        sr=share(score["successes"], n),
        mean_box_cm=score.get("mean_cm"),
        mean_angle_deg=score.get("mean_deg"),
        initial_sha256=score.get("initial_sha256"),
        actor_checkpoint_sha256=score.get("actor_checkpoint_sha256"),
    )
    previous = n
    for g, q in zip(GATES, gate_counts, strict=True):
        row[f"pass{g}"] = q
        row[f"p{g}"] = share(q, n)
        row[f"conditional{g}"] = share(q, previous)
        previous = q
    row["p262_342"] = share(row["pass342"], row["pass262"])
    row["p342_success"] = share(score["successes"], row["pass342"])
    row["p262_success"] = share(score["successes"], row["pass262"])
    return row


def evaluations(root):
    import torch

    from holomotion.src.utils.artifacts import fingerprint

    holdout = read(root / "run.json")["config"]["first_holdout_seed"]
    out = []
    with (
        ROOT / "physx_handoff_20261221_0153/stats/final/experiments.csv"
    ).open() as f:
        baselines = {
            int(x["seed"]): x
            for x in csv.DictReader(f)
            if x["src"] == "V9" and x["switch"] == "0"
        }
    for role in ROLES:
        batches = []
        expected = fingerprint(root / role / "checkpoint_step_0010000.pt")
        for seed in (None, *SEEDS, holdout):
            folder = (
                root / role / "evaluation"
                if seed is None
                else root / "cold" / str(seed) / role
            )
            path = (
                folder / "eval_10000.json"
                if seed is None
                else folder / "audit.json"
            )
            sc = read(path)
            if seed is not None:
                original = read(folder / "eval_10000.json")
                if sc["actor_checkpoint_sha256"] != expected or any(
                    sc[k] != v for k, v in original.items()
                ):
                    raise ValueError(
                        f"Cold score/checkpoint mismatch: {folder}"
                    )
            trace = torch.load(
                folder / "trace_10000.pt",
                weights_only=False,
                map_location="cpu",
            )
            assert (
                sc["n"] == len(trace["frames"]) == 4096
                and int(trace["success"].sum()) == sc["successes"]
            )
            assert sc["update"] == 10000 and sc["seed"] == (seed or 1729)
            gates = [int((trace["frames"] > g).sum()) for g in GATES]
            protocol = (
                "warm"
                if not seed
                else "holdout"
                if seed == holdout
                else "cold"
            )
            row = score_row(role, protocol, sc["seed"], sc, gates)
            if protocol == "cold":
                batches.append(row)
                if role == "co":
                    row["same_initial_as_v9"] = (
                        row["initial_sha256"] == baselines[seed]["initial"]
                    )
            out.append(row)
        assert (
            len(
                {
                    x["actor_checkpoint_sha256"]
                    for x in out
                    if x["task"] == role and x["protocol"] != "warm"
                }
            )
            == 1
        )
        total = {
            k: sum(x[k] for x in batches)
            for k in ("successes", "supported", "n")
        }
        merged = score_row(
            role,
            "cold_pooled",
            "1729+31021+58037",
            total,
            [sum(x[f"pass{g}"] for x in batches) for g in GATES],
        )
        out.append(merged)
    table(root / "evaluation_results.csv", out)
    return out


def effect_rows(root):
    out = []
    for m in lines(root / "agent_memory.jsonl"):
        if m["kind"] != "feedback":
            continue
        v = m["version"]
        for rule in m["selected_rules"]:
            role = rule["direction"].split("_to_")[1]
            phase = parse_group(rule["group_id"])[3]
            delta = m["observed_effect"][role]["phases"][phase]
            activation = m["actual_activation"].get(rule["rule_id"], {})
            p = m["observation_summary"][role]["phases"][phase]
            n0 = p["entered"]
            n1 = n0 + delta["entered"]
            d = delta.get("pass_rate")
            tag = "insufficient"
            if (
                activation.get("active", 0) > 0
                and min(n0, n1) >= 100
                and d is not None
            ):
                tag = "up" if d > 0 else "down" if d < 0 else "flat"
            out.append(
                dict(
                    version=v,
                    decision=m["decision_id"],
                    applied=m["applied"],
                    end=m["window"][-1],
                    role=role,
                    phase=phase,
                    rule_id=rule["rule_id"],
                    group_id=rule["group_id"],
                    n_before=n0,
                    n_after=n1,
                    pass_delta=d,
                    lag_delta=delta.get("lag_cm"),
                    contact_delta=delta.get("contact"),
                    slip_delta=delta.get("slip_mm"),
                    observed_association=tag,
                    next_action=m["next_action"],
                    **activation,
                )
            )
    table(root / "decision_feedback.csv", out)
    return out


def plots(root, training, transfer, decisions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    palette = ("#126b80", "#ce5728")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "figure.dpi": 145,
            "axes.titlelocation": "left",
        }
    )
    fig, axes = plt.subplots(
        3, 2, figsize=(12, 9), layout="constrained", sharex=True
    )
    for ax, (field, title) in zip(
        axes.flat,
        [
            ("reward", "PhysX reward per transition"),
            ("box_cm", "Box tracking error (cm)"),
            ("contact", "Mean per-hand contact fraction"),
            ("lag_cm", "Signed box height lag (cm)"),
            ("hold_pass_rate", "Conditional hold pass fraction"),
            ("wm_24_box_cm", "24-step model error on replay (cm)"),
        ],
        strict=True,
    ):
        for col, r in zip(palette, ROLES, strict=True):
            rows = [x for x in training if x["task"] == r]
            ax.plot(
                [x["step"] for x in rows],
                [x.get(field) for x in rows],
                lw=1.6,
                color=col,
                label=r.title(),
            )
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(title)
    axes[0, 0].legend(frameon=False, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("Physical vector step")
    mode = read(root / "run.json")["mode"]
    label = "V11" if mode == "formal" else "V11 " + mode.upper()
    limit = max(x["step"] for x in training)
    fig.suptitle(
        f"{label}  /  Online PhysX windows with random starts", size=15
    )
    fig.savefig(root / "agent_training_curves.png")
    plt.close(fig)
    fig, axs = plt.subplots(
        4,
        1,
        figsize=(13, 11),
        layout="constrained",
        sharex=True,
        height_ratios=[1, 1, 1.6, 1.6],
    )
    colors = {"physx": "#137b83", "imagined": "#e28b35"}
    for color, direction, ax in zip(palette, DIRECTIONS, axs[2:], strict=True):
        strength = np.zeros(limit + 1)
        for i, x in enumerate(decisions):
            a = x["ack"]["step"]
            b = min(
                limit + 1,
                x["ack"]["expires"],
                decisions[i + 1]["ack"]["step"]
                if i + 1 < len(decisions)
                else limit + 1,
            )
            rules = [
                r
                for r in x["decision"]["rules"]
                if r["direction"] == direction
            ]
            for rule in rules:
                _, s, _, phase, _, sign = parse_group(rule["group_id"])
                value = rule["weight_multiplier"] * rule["accept_probability"]
                strength[a:b] += value
                y = list(PHASES).index(phase) + (
                    0.17 if s == "imagined" else -0.17
                )
                ax.barh(
                    y,
                    b - a,
                    left=a,
                    height=0.28,
                    alpha=min(0.9, 0.35 + 0.2 * value),
                    color=colors[s],
                    edgecolor="#202834" if sign == "negative" else "none",
                    hatch="///" if sign == "negative" else None,
                    linewidth=0.5,
                )
        axs[0].step(
            np.arange(len(strength)),
            strength,
            where="post",
            label=direction.replace("_to_", " → "),
            color=color,
        )
        ax.set_yticks(range(len(PHASES)), list(PHASES))
        ax.invert_yaxis()
        ax.set_title(direction.replace("_to_", " → "))
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlim(0, limit)
        role = direction.split("_to_")[1]
        losses = {x["step"]: 0.0 for x in training if x["task"] == role}
        for sample in transfer:
            if sample["direction"] == direction:
                losses[sample["observation"]] += sample[
                    "actor_loss_contribution"
                ]
        axs[1].plot(list(losses), list(losses.values()), color=color, lw=1.4)
    axs[1].set_title(
        "Realized transfer penalty  ·  sum over Actor updates in each "
        "statistics window"
    )
    axs[1].grid(axis="y", alpha=0.2)
    axs[0].set_title(
        "Configured intensity  ·  sum of acceptance probability × "
        "relative weight"
    )
    axs[0].legend(ncol=2, frameon=False)
    axs[-1].set_xlabel(
        "Vector step    /    teal = PhysX, orange = imagined, hatched = "
        "negative"
    )
    fig.suptitle(
        f"{label}  /  Effective policy intervals from dual acknowledgments",
        size=15,
    )
    fig.savefig(root / "transfer_policy_timeline.png")
    plt.close(fig)


def audit_conditions(root, decisions, transfer):
    """Retrospective audit for runs started before constraint validation."""
    from holomotion.src.agent.policy import Rule, condition_error

    data = []
    for d in decisions:
        v = d["version"]
        for raw in d["decision"]["rules"]:
            rule = Rule.model_validate(raw)
            issue = condition_error(rule)
            actual = [
                x
                for x in transfer
                if x["version"] == v and x["rule_id"] == rule.rule_id
            ]
            data.append(
                dict(
                    version=v,
                    applied=d["ack"]["step"],
                    rule=rule.rule_id,
                    skill=rule.skill,
                    issue=issue,
                    conditions=encoded(raw["conditions"]),
                    **{
                        k: sum(x[k] for x in actual)
                        for k in (
                            "exposed",
                            "condition_met",
                            "active",
                            "loss_sum",
                        )
                    },
                )
            )
    table(root / "condition_audit.csv", data)
    return data


def render(root):
    from holomotion.src.agent.analysis import result

    info = read(root / "run.json")
    training, transfer = metrics(root)
    decisions = [
        x
        for x in lines(root / "agent_decisions.jsonl")
        if x["ack"]["accepted"]
    ]
    feedback = effect_rows(root)
    audit_conditions(root, decisions, transfer)
    if training:
        plots(root, training, transfer, decisions)
    if info["mode"] != "formal" or not (root / "training_done.json").exists():
        return
    if not all(
        (root / "cold" / str(seed) / r / "audit.json").exists()
        for seed in (*SEEDS, info["config"]["first_holdout_seed"])
        for r in ROLES
    ):
        return
    scores = evaluations(root)
    result(root, training, transfer, decisions, feedback, scores)
