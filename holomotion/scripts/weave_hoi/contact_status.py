"""Read local progress from independent or joint native WEAVE workers."""

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ZONE = ZoneInfo("Asia/Shanghai")
ROLES = {"solo": "单人", "co": "双人"}


def read(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def rate(folder):
    path = folder / "metrics.jsonl"
    if not path.exists():
        return None
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 512 * 1024))
        rows = f.readlines()[1:]
    samples = [json.loads(row) for row in rows if row.endswith(b"\n")]
    trained = [s for s in samples if s.get("actor_updates", 0) > 1]
    if len(trained) < 11:
        return None
    first, last = trained[-51:][0], trained[-1]
    steps = last["vector_steps"] - first["vector_steps"]
    if not steps:
        return None
    return (
        last["observation_monotonic_s"] - first["observation_monotonic_s"]
    ) / steps


def score(result):
    if "sr" not in result:
        return "待评估"
    return f"{result['sr']:.2%} （{result['successes']:,}/{result['n']:,}）"


def report(root, previous=None, control=None):
    now = dt.datetime.now(ZONE)
    specs = {
        r: read(root / r / "specification.json")
        or read(root / f"{r}_config.json")
        for r in ROLES
    }
    spec = next((v for v in specs.values() if v), {})
    joint = spec.get("joint", True)
    roles = {r: name for r, name in ROLES.items() if joint or specs[r]}
    args = spec.get("arguments", spec.get("config", {}))
    budget = args.get("max_vector_steps", 30000)
    interval = args.get("evaluate_steps", 10000)
    ticks = range(interval, budget + 1, interval)
    state = {role: read(root / role / "progress.json") for role in roles}
    complete = all((root / r / "summary.json").exists() for r in roles)
    stop = read(root / "stop.json") or read(root / "solo" / "stop.json")
    newest = min(
        (
            (root / k / "progress.json").stat().st_mtime
            for k, x in state.items()
            if x
        ),
        default=now.timestamp(),
    )
    stale = now.timestamp() - newest > 300 and not complete
    phase = (
        "训练已停止"
        if stop
        else "训练已完成"
        if complete
        else "超过 5 分钟未更新，检查进程及日志"
        if stale
        else "训练中"
    )
    lines = [
        "# G1 + Inspire " + ("联合训练" if joint else "独立训练"),
        "",
        f"{phase} · 北京时间 {now:%Y-%m-%d %H:%M:%S}",
        "",
        f"sub7_smallbox_030_v00 · 种子 {args.get('seed', 1729)} · "
        f"每路 {args.get('num_envs', 4096)} 环境 · 预算 {budget:,} 步",
        "",
        "| 任务 | 环境步 | Actor 更新 | 世界模型更新 | 最近存档 | 秒/环境步 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    estimates = []
    for role, name in roles.items():
        data = state[role]
        step = data.get("vector_steps", 0)
        last = read(root / role / "latest_checkpoint.json").get(
            "vector_steps", 0
        )
        speed = rate(root / role)
        formatted = "采样中" if speed is None else f"{speed:.3f}"
        if speed is not None:
            estimates.append((step, speed))
        lines.append(
            f"| {name} | {step:,} | {data.get('actor_updates', 0):,} | "
            f"{data.get('world_updates', 0):,} | {last:,} | {formatted} |"
        )
    if stop:
        lines += [
            "",
            f"单人 10k 正式 SR 为 {stop['solo_sr']:.2%}，"
            f"低于 {stop['threshold']:.0%}。"
            f"训练止于 {stop['vector_steps']:,} 步。",
        ]
    if (
        len(estimates) == len(roles)
        and not complete
        and not stale
        and not stop
    ):
        pending = [
            t
            for t in ticks
            if not all(
                (root / r / "evaluation" / f"eval_{t:05d}.json").is_file()
                for r in roles
            )
        ]
        if pending:

            def eta(t):
                delta = max(max(t - s, 0) * v for s, v in estimates)
                return (now + dt.timedelta(seconds=delta)).strftime(
                    "%m-%d %H:%M"
                )

            finish = (
                f"全程约在 {eta(budget)}。" if pending[0] != budget else ""
            )
            lines += [
                "",
                "按最近最多 500 步估算，"
                f"{pending[0]:,} 步约在 {eta(pending[0])}。"
                f"{finish}存档和评估可能使时间延后。",
            ]
    labels = [f"{name} SR" for name in roles.values()] + [
        f"{name}箱心误差" for name in roles.values()
    ]
    lines += [
        "",
        "## 完整轨迹评估",
        "",
        "| 环境步 | " + " | ".join(labels) + " |",
        "|" + "---:|" * (len(labels) + 1),
    ]
    for t in ticks:
        if stop and t > stop["vector_steps"]:
            continue
        scores = [
            read(root / k / "evaluation" / f"eval_{t:05d}.json") for k in roles
        ]
        cm = [f"{s['mean_cm']:.2f} cm" if s else "—" for s in scores]
        cells = [score(s) for s in scores] + cm
        lines.append(f"| {t:,} | " + " | ".join(cells) + " |")
    if not joint:
        return "\n".join(lines) + "\n", complete or bool(stop), stale
    if control:
        baseline = read(control / "co/evaluation/eval_10000.json")
        current = read(root / "co/evaluation/eval_10000.json")
        lines += ["", f"独立双人 10k 为 {score(baseline)}。"]
        if baseline and current and baseline["n"] == current["n"]:
            gap = current["successes"] - baseline["successes"]
            lines.append(
                f"联合双人相差 {gap:+d} 次成功，"
                f"相差 {100 * gap / baseline['n']:+.2f} 个百分点。"
            )
    if previous:
        old = [
            read(previous / k / "evaluation" / "eval_10000.json")
            for k in ROLES
        ]
        lines += [
            "",
            f"上版联训 10k 为单人 {score(old[0])}，双人 {score(old[1])}。"
            "仅供同进度对照。",
        ]
    exchanges = {
        name: state[k].get("physics_status", {}).get("exchange")
        for k, name in ROLES.items()
    }
    if any(x and "imagined_used" in x for x in exchanges.values()):
        lines += [
            "",
            "## 实际经验使用情况",
            "",
            "| 接收方 | 交换次数 | 已用 / 可用起点 | 来自 PhysX | "
            "来自想象 | 正向 | 负向 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, x in exchanges.items():
            if x and "imagined_used" in x:
                lines.append(
                    f"| {name} | {x['exchanges']:,} | "
                    f"{x['used']:,} / {x['considered']:,} | "
                    f"{x['physx_used']:,} | {x['imagined_used']:,} | "
                    f"{x['positive_used']:,} | {x['negative_used']:,} |"
                )
        lines += [
            "",
            "按非零交换损失统计。一个起点可同时使用两种来源和正负两类经验。",
        ]
        return "\n".join(lines) + "\n", complete or bool(stop), stale
    # Older archives recorded a separate risk predictor and force centroids.
    lines += [
        "",
        "## 实际经验使用情况",
        "",
        "| 接收方 | 交换次数 | 正向起点 | 箱体 / 左手 / 右手 | "
        "风险起点 | 实测点覆盖 | 估计误差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    risks = []
    for k, name in ROLES.items():
        x = state[k].get("physics_status", {}).get("exchange")
        if not x:
            continue
        parts = " / ".join(f"{i:,.0f}" for i in x["positive_box_left_right"])
        share = x["contact_points"] / max(1, x["detected"])
        lines.append(
            f"| {name} | {x['exchanges']:,} | {x['used']:,} | {parts} | "
            f"{x['risk_used']:,} | {share:.2%} | {x['point_mm']:.2f} mm |"
        )
        gains = " / ".join(f"{v:.2f}" for v in x["risk_gains"])
        risks.append(f"- {name}端的风险权重为 {gains}。")
    lines += [
        "",
        "箱体和双手可能同时采用，起点数按每次策略更新累计。"
        "估计误差为受力指节的几何估计与 PhysX 接触点之间的平均距离。",
        "",
        "风险权重依次对应脱手、滑移、弱支撑、箱体失稳。权重为零时该项不影响策略。",
        "",
        *risks,
    ]
    return "\n".join(lines) + "\n", complete or bool(stop), stale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--watch", action="store_true")
    opts = parser.parse_args()
    output = opts.root / "STATUS.md"
    while True:
        body, complete, stale = report(opts.root, opts.previous, opts.control)
        if not opts.watch:
            print(body)
            return
        tmp = output.with_suffix(".md.tmp")
        tmp.write_text(body)
        tmp.replace(output)
        if complete or (
            stale
            and all(
                not (Path("/proc") / f.read_text().strip()).exists()
                for f in opts.root.glob("*.pid")
            )
        ):
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
