"""Render the measured results as a Chinese report."""

from holomotion.src.agent.export import GATES, LABEL, percent
from holomotion.src.agent.io import lines, read


def result(root, training, transfer, decisions, feedback, scores):
    info = read(root / "run.json")
    assert info["mode"] == "formal" and all(
        x["mode"] == "formal" for x in decisions
    )

    def row(role, protocol, seed=1729):
        return next(
            x
            for x in scores
            if x["task"] == role
            and x["protocol"] == protocol
            and (protocol == "cold_pooled" or x["seed"] == seed)
        )

    co = row("co", "cold_pooled")
    solo = row("solo", "cold_pooled")
    base = lines(root / "agent_memory.jsonl")[0]
    h = {x["src"]: x for x in base["co"] if x["switch"] == 0}
    delta = {
        k: (co["sr"] - v["successes"] / v["n"]) * 100 for k, v in h.items()
    }
    calls = lines(root / "api_calls.jsonl")
    doc = [
        "# V11 单人和双人协同搬箱实验",
        "",
        f"双人三批冷评估合计 **{co['successes']}/{co['n']}"
        f"（{percent(co['sr'])}）**，相对 V9 变化 {delta['V9']:+.3f} "
        "个百分点。"
        f"单人三批冷评估为 {percent(solo['sr'])}，训练结束时为 "
        f"{percent(row('solo', 'warm')['sr'])}。",
        "",
    ]
    notes = root / "review.md"
    if notes.is_file():
        doc.extend([notes.read_text(encoding="utf-8").strip(), ""])
    doc.extend(
        [
            "## 同一 10k 检查点的 PhysX 结果",
            "",
            "每个任务只加载自身 Actor，冷评估为每批单独创建进程。"
            "新扰动单列，三批合并只用 1729、31021、58037。"
            "所有扰动共享一个训练种子。表中通过某帧要求在该帧结束后仍存"
            "活。完整成功还要求全程存活、曾经托起且最后放下释放。",
            "",
            "|任务|评估|扰动|成功数|完整 SR|过 216|过 262|过 282|过 "
            "342|216→262|262→282|262→342|",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for x in scores:
        prev = [percent(x["p" + str(g)]) for g in GATES]
        cond = [
            percent(x[f])
            for f in ("conditional262", "conditional282", "p262_342")
        ]
        doc.append(
            "|"
            + "|".join(
                [
                    LABEL[x["task"]],
                    x["protocol"],
                    str(x["seed"]),
                    f"{x['successes']}/{x['n']}",
                    percent(x["sr"]),
                    *prev,
                    *cond,
                ]
            )
            + "|"
        )
    doc.extend(["", "## 历史比较", ""])
    for k, x in h.items():
        doc.append(
            f"- {k} 双人冷评估为 {x['successes']}/{x['n']}，V11 变化 "
            f"{delta[k]:+.3f} 个百分点。"
        )
    doc.extend(
        [
            "",
            "|三批双人冷评估|f216|f262|f282|f342|完整成功|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    fields = [f"pass{x}" for x in GATES] + ["successes"]
    for name, x in [*h.items(), ("V11", co)]:
        counts = "|".join(str(x[k]) for k in fields)
        doc.append(f"|{name}|{counts}|")
    for name in ("V9", "V10"):
        changes = [100 * (co[k] - h[name][k]) / co["n"] for k in fields]
        doc.append(
            f"|相对 {name} 变化（百分点）|"
            + "|".join(f"{n:+.3f}" for n in changes)
            + "|"
        )
    doc.extend(stage_summary(h, co))
    doc.extend(equal_budget(root, h["V9"], co, row("co", "warm")))
    doc.extend(paired_results(root, scores))
    doc.extend(["", "### 单人历史成绩", ""])
    for name, warm, cold in [
        ("独立单人 S", 1928, 1993),
        ("联合 V10", 3085, 3156),
        ("联合 V9", 3449, None),
    ]:
        line = (
            f"- 相对{name}，单人训练内成功率变化 "
            f"{(row('solo', 'warm')['sr'] - warm / 4096) * 100:+.3f} "
            "个百分点。"
        )
        if cold is not None:
            line += (
                "同扰动 1729 冷评估变化 "
                f"{(row('solo', 'cold')['sr'] - cold / 4096) * 100:+.3f} "
                "个百分点。"
            )
        doc.append(line)
    doc.extend(
        [
            "",
            "## 决策与开销",
            "",
            f"模型 {decisions[0]['model_id']}，在线请求 {len(calls)} 次，"
            f"双端确认生效 {len(decisions)} 次，回滚 "
            f"{sum(x['decision']['action'] == 'ROLLBACK' for x in decisions)}"
            " 次。",
            "",
        ]
    )
    doc.extend(details(root, training, transfer, decisions, feedback, scores))
    (root / "result.md").write_text("\n".join(doc) + "\n")


def signature(rules):
    """Compare executable parameters only."""
    skip = {"rule_id", "expected_effect"}
    return [{k: v for k, v in r.items() if k not in skip} for r in rules]


def counter(items, k):
    return sum(x.get(k) or 0 for x in items)


def details(root, training, transfer, decisions, feedback, scores):
    from statistics import mean, median

    from holomotion.src.agent.audit import initial, snapshots
    from holomotion.src.agent.export import DIR_LABEL, ROLES, share
    from holomotion.src.agent.io import write

    init = initial(root)
    checkpoints = snapshots(root)
    history = lines(root / "agent_memory.jsonl")
    evidence = {x["version"]: x for x in history if x["kind"] == "feedback"}
    calls = lines(root / "api_calls.jsonl")
    resources = lines(root / "resources.jsonl")
    online = [q for q in calls if q["step"] > 0]
    api = [x["latency_s"] for x in online]
    post = read(root / "training_done.json")["finished"]
    elapsed = post - read(root / "run.json")["created"]
    summaries = {r: read(root / r / "summary.json") for r in ROLES}
    timed = max(q["training_budget_end_wall_s"] for q in summaries.values())
    compare = next(
        x
        for x in scores
        if x["protocol"] == "cold_pooled" and x["task"] == "co"
    )
    matched = sum(
        x["same_initial_as_v9"]
        for x in scores
        if x["task"] == "co" and x["protocol"] == "cold"
    )
    goal = (
        "超过"
        if compare["successes"] > 443
        else "持平"
        if compare["successes"] == 443
        else "低于"
    )
    target = "已达到" if compare["sr"] >= 0.05 else "未达到"
    nedit = 0
    modified = []
    previous = []
    for d in decisions:
        current = signature(d["decision"]["rules"])
        if current != previous:
            nedit += 1
            modified.append(d["version"])
        previous = current
    starts = [x["ack"]["step"] for x in decisions] + [10001]
    effective = sum(
        min(x["ack"]["expires"], starts[i + 1]) - starts[i]
        for i, x in enumerate(decisions)
    )
    gaps = [
        (x["ack"]["expires"], starts[i + 1] - 1)
        for i, x in enumerate(decisions)
        if x["ack"]["expires"] < starts[i + 1]
    ]
    assert effective + sum(b - a + 1 for a, b in gaps) == 10001 - starts[0]
    lines_out = [
        f"双人三批合并结果{goal} V9，{target} 5% 的探索目标。相同扰动与 "
        f"V9 初态张量哈希一致的批次为 {matched}/3。",
        f"计入显式空策略，已确认的决策在 {effective} 个物理步有效。"
        f"按有序规则的实际执行参数统计，共 {nedit} 次配置变化，"
        "包含首次开启。复查时间与文字说明的变动单列在决策日志中。",
        f"首次迁移在第 {starts[0]} 步启用。"
        + (
            "此后因过期而关闭迁移的窗口为 "
            + "、".join(f"{a}–{b}（{b - a + 1} 步）" for a, b in gaps)
            + "。这些窗口保留了原生训练。"
            if gaps
            else "后续没有因过期而关闭迁移。"
        ),
        "网络初始化逐张量核对通过 "
        f"{sum(x['exact'] for x in init.values())}/2 组。两端共核验 "
        f"{len(checkpoints)} 对 2k 间隔的模型快照。物理种子为 1729，"
        "训练中两端都从零初始化。单人和双人各运行 4096 个环境、10k "
        "物理步，各收集 4096 万条真实转移。",
        f"从创建实验目录到两端完成训练和内置评估用时 {elapsed / 3600:.3f}"
        f" 小时。原生预算计时取两端较长者，为 {timed / 3600:.3f} 小时。"
        f"合计吞吐 {81920000 / elapsed:.0f} 条真实转移每秒，"
        "包含启动和写盘。",
        f"API 延迟平均 {mean(api):.2f} 秒、中位 {median(api):.2f} 秒、"
        f"最长 {max(api):.2f} 秒，合计 {sum(api):.1f} 秒。传输失败 "
        f"{sum('error' in x for x in online)} 次，请求层重试或协议回退 "
        f"{sum(x['attempt'] > 0 for x in online)} 次，未通过本地校验 "
        f"{sum(x['schema'] in ('invalid', 'rejected') for x in online)} "
        f"次。接口回报输入 {counter(online, 'input_tokens'):,}、输出 "
        f"{counter(online, 'output_tokens'):,} tokens，覆盖 "
        f"{sum(x.get('input_tokens') is not None for x in online)}/"
        f"{len(online)} 次调用。模型重写与复查产生的请求已计入总数。"
        "API 异步运行，"
        "不能把请求耗时直接加到训练时长。",
        "",
        "|任务|Actor 更新|世界模型更新|占用峰值采样 MiB|非同步主机计时 "
        "s|Gloo 与同步等待 s|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in ROLES:
        q = next(x for x in reversed(training) if x["task"] == r)
        peak = max(
            [
                int(v["mib"])
                for v in resources
                if v.get("role") == r and v["mib"].isdigit()
            ]
            or [0]
        )
        lines_out.append(
            f"|{LABEL[r]}|{q['actor_updates']}|{q['world_updates']}"
            f"|{peak}|{q['agent_host_s'] - q.get('sync_s', 0):.1f}"
            f"|{q.get('sync_s', 0):.1f}|"
        )
    lines_out.extend(
        [
            "",
            "主机计时统计经验计算、规则应用与统计收集函数的执行时间，"
            "包含部分设备同步，无法单独度量 GPU 异步算子耗时。Gloo "
            "列含等待另一端的时间。硬件占用每分钟采样一次，"
            "包括图形桌面。缺少无 Agent 的同硬件同步对照，"
            "无法确定纯新增耗时和净提速。",
            *throughput(root, resources, training),
            "",
            "## 单位训练预算的结果",
            "",
            "下表将终点评估 SR 按物理步或训练墙钟归一化。"
            "它描述相同预算下的产出，没有测量从零开始的真实学习斜率。"
            "每千步差值以百分点计。",
            "",
            "|任务|每千步终点 SR 百分点|每小时终点 SR（含启动及内置评估）"
            "百分点|每千步相对历史对照变化|",
            "|---|---:|---:|---|",
        ]
    )
    for role in ROLES:
        x = next(
            x
            for x in scores
            if x["protocol"] == "cold_pooled" and x["task"] == role
        )
        ratios = (
            "，".join(
                f"{k} {(x['sr'] - n / 12288) * 10:+.4f}"
                for k, n in [("V9", 443), ("V10", 11), ("IP", 4)]
            )
            if role == "co"
            else "历史单人只留有单批冷评估"
        )
        lines_out.append(
            f"|{LABEL[role]}|{x['sr'] * 10:.4f}"
            f"|{x['sr'] * 360000 / elapsed:.4f}|{ratios}|"
        )
    lines_out.extend(
        [
            "",
            "## 实际迁移量",
            "",
            "统计对象为接收方想象轨迹中的规则样本，按生存概率加权。"
            "同一步可同时触发多条规则。来源指教师经验，"
            "非零指接收方产生正的辅助惩罚。下表的损失列为各次 Actor "
            "更新的损失均值之和。特征梯度是归一化之前的特征空间斜率之和"
            "，参数梯度另有开关测试。",
            "",
            "|方向|来源|类别|适用量|接受量|非零量|非零占方向总量|损失|特征梯度|",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for d, label in DIR_LABEL.items():
        subset = [x for x in transfer if x["direction"] == d]
        for src in ("physx", "imagined"):
            for sign in ("positive", "negative"):
                t = [
                    x
                    for x in subset
                    if x["source"] == src and x["sign"] == sign
                ]
                amount = counter(t, "active")
                pct = percent(share(amount, counter(subset, "active")))
                lines_out.append(
                    f"|{label}|{src}|{sign}|{counter(t, 'exposed'):,.0f}"
                    f"|{counter(t, 'accepted'):,.0f}|{amount:,.0f}|{pct}"
                    f"|{counter(t, 'actor_loss_contribution'):.5f}"
                    f"|{counter(t, 'feature_slope_sum'):,.2f}|"
                )
    lines_out.extend(
        [
            "",
            "![训练物理指标](agent_training_curves.png)",
            "",
            "![双向决策时间线](transfer_policy_timeline.png)",
            *origin_summary(transfer),
            "",
            "## 分阶段反馈",
            "",
            "统计同一决策版本与接收方、阶段的对应关系。"
            "仅纳入有非零激活且前后两个窗口进入该阶段的回合分别不少于 "
            "100 个的记录。以条件通过率变化排序。"
            "多个规则可以共享同一阶段反馈。",
        ]
    )
    for tag, title in [("up", "上升"), ("down", "下降")]:
        unique = {}
        for x in feedback:
            if x["observed_association"] == tag:
                unique[(x["version"], x["role"], x["phase"])] = x
        top = sorted(unique.values(), key=lambda x: -abs(x["pass_delta"]))[:4]
        lines_out.extend(
            ["", f"### 条件通过率{title}的窗口（{len(unique)} 个）", ""]
        )
        if not top:
            lines_out.append("没有满足样本条件的记录。")
        for x in top:
            lines_out.append(
                f"- v{x['version']} 的{LABEL[x['role']]} {x['phase']} "
                f"阶段变化 {100 * x['pass_delta']:+.2f} 个百分点。"
                f"前后分母分别为 {x['n_before']}、{x['n_after']}。"
                f"后续动作为 {x['next_action'] or '已结束'}。"
            )
    lines_out.extend(example(decisions, evidence, modified))
    from holomotion.src.agent.export import audit_conditions

    conflicts = [
        x for x in audit_conditions(root, decisions, transfer) if x["issue"]
    ]
    if conflicts:
        lines_out.extend(
            [
                "",
                "## 无法产生损失的条件组合",
                "",
                "本次冻结的运行代码只校验了单条件与规则字段，"
                "没有完整校验多个条件能否同时成立。"
                "接触量为逐手的 0 或 1，切向滑移需要相邻两帧保持接触。"
                "接触缺失惩罚在已接触时为零。"
                "因此，未接触与滑移阈值并用等组合无法产生有效训练信号。"
                "控制器收到实际触发计数，但调整阈值未必能消除冲突。"
                "工作区新增了联合校验与回归测试，未改动本轮已发布的规则。"
                "完整清单见 condition_audit.csv。",
                "",
            ]
        )
        for x in conflicts:
            lines_out.append(
                f"- v{x['version']} 的 {x['rule']} 在"
                f" {x['exposed']:,.1f} 加权暴露中，"
                f"条件满足量 {x['condition_met']:,.1f}，"
                f"非零量 {x['active']:,.1f}。"
            )
        for before, after in zip(decisions[:-1], decisions[1:], strict=True):
            for rule in before["decision"]["rules"]:
                if (
                    rule["skill"] != "failure_direction"
                    or not any(
                        x["version"] == before["version"]
                        and x["rule"] == rule["rule_id"]
                        and not x["active"]
                        for x in conflicts
                    )
                    or any(
                        r["rule_id"] == rule["rule_id"]
                        for r in after["decision"]["rules"]
                    )
                ):
                    continue
                lines_out.extend(
                    [
                        "",
                        f"v{before['version']} 选用负经验 {rule['group_id']}，"
                        f"执行目标为 {rule['target']}。"
                        "实际方向和接收方以结构化字段为准。"
                        f"v{after['version']} 收到零触发反馈后移除了这条规则。"
                        "两个方向的合法性与逐样本条件能否同时满足是两个问题。"
                        "该条规则没有贡献梯度，不能用本轮成绩判断负经验的收益。",
                    ]
                )
    changes = lines(root / "controller_limits.jsonl")
    if changes:
        lines_out.extend(["", "## 控制器运行记录", ""])
        for x in changes:
            fields = [
                ("max_context_chars", "上下文字符"),
                ("max_tool_calls", "工具调用次数"),
                ("max_rounds", "交互轮次"),
            ]
            change = "，".join(
                f"{k}上限从 {x['before'][f]} 调至 {x['after'][f]}"
                for f, k in fields
                if x["before"][f] != x["after"][f]
            )
            lines_out.append(
                f"第 {x['step']} 步的观测窗口中，"
                f"本地校验退回的方案因查询预算受限而无法继续纠正。{change}。"
                "此次仅重启 CPU 控制器，训练器继续运行。"
                "初始配置与变更记录见 run_initial.json 和 "
                "controller_limits.jsonl。"
            )
    issues = lines(root / "controller_events.jsonl")
    if issues:
        lines_out.extend(
            [
                "",
                f"未形成可用提案的复查尝试共 {len(issues)} 次。"
                "训练器在规则过期时将其停用。"
                "生效窗口以两端确认记录为准。",
            ]
        )
    lines_out.extend(
        [
            "",
            "## 证据边界",
            "",
            "训练指标来自 PhysX 自适应随机起点回合，"
            "世界模型误差来自固定独立采样器抽取的回放前缀。"
            "正式冷评估只在最后执行。阶段改善可能同时受训练进展、"
            "起点分布、规则并行生效与物理随机性影响。"
            "以上观察不能单独证明某条规则有益或有害。"
            "单个训练种子无法验证泛化和因果贡献。",
            "历史双人数据来自 physx_handoff_20261221_0153/stats/final/"
            "pooled.csv。历史单人 S、V10、V9 分别见 "
            "diagnosis_20261220_2352/experiment_history.md 与 V9 "
            "STATUS.md。冷、热协议分别比较，V10 与 V9 "
            "的网络和经验设置有差异。",
            "可在本目录查阅 initialization_audit.json、"
            "checkpoint_audit.json、agent_decisions.jsonl、"
            "agent_memory.jsonl、api_calls.jsonl、resources.jsonl、"
            "transfer_history.csv、decision_feedback.csv、"
            "training_metrics.csv 和 evaluation_results.csv。",
        ]
    )
    write(
        root / "outcome.json",
        dict(
            changes=nedit,
            changed_versions=modified,
            co_delta_pp_vs_v9=100 * (compare["sr"] - 443 / 12288),
            elapsed_s=elapsed,
            policy_steps=effective,
            expired_windows_inclusive=gaps,
            matched_v9=matched,
        ),
    )
    return lines_out


def example(decisions, evidence, modified):
    """Use one decision with measured usage and a subsequent review."""
    from holomotion.src.agent.export import DIR_LABEL
    from holomotion.src.agent.policy import parse_group

    def safe(x):
        return (
            str(x)
            .replace("\n", " ")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("[", "\\[")[:550]
        )

    candidates = []
    for previous, following in zip(decisions[:-1], decisions[1:], strict=True):
        f = evidence[previous["version"]]
        for r in f["selected_rules"]:
            a = f["actual_activation"].get(r["rule_id"])
            if not a or not a["active"]:
                continue
            successor = next(
                (
                    x
                    for x in following["decision"]["rules"]
                    if x["rule_id"] == r["rule_id"]
                ),
                None,
            )
            altered = successor is None or signature([r]) != signature(
                [successor]
            )
            role = r["direction"].split("_to_")[1]
            phase = parse_group(r["group_id"])[3]
            p = f["observation_summary"][role]["phases"][phase]
            quality = (
                altered,
                following["version"] in modified,
                p["entered"] >= 100,
                a["active"],
            )
            candidates.append((quality, previous, following, r, successor))
    if not candidates:
        return ["", "未找到同时有激活和后续反馈的连续决策。"]
    _, before, after, rule, successor = max(candidates, key=lambda v: v[0])
    v = before["version"]
    f = evidence[v]
    a = f["actual_activation"][rule["rule_id"]]
    role = rule["direction"].split("_to_")[1]
    phase = parse_group(rule["group_id"])[3]
    p = f["observation_summary"][role]["phases"][phase]
    delta = f["observed_effect"][role]["phases"][phase]
    observation = ", ".join(
        f"{k} {p[k]:.3f}"
        for k in ("lag_cm", "contact", "box_cm", "rotation_deg")
        if p[k] is not None
    )
    changes = ", ".join(
        f"{k} {delta[k]:+.3f}"
        for k in ("pass_rate", "lag_cm", "contact", "box_cm", "rotation_deg")
        if k in delta
    )
    if not successor:
        action = "下版未保留这个规则编号。"
    elif signature([rule]) == signature([successor]):
        action = "下版保留了这条规则的执行参数。"
    else:
        action = (
            f"下版规则使用 {successor['skill']}，接受概率 "
            f"{successor['accept_probability']:.2f}，权重 "
            f"{successor['weight_multiplier']:.2f}。"
        )
    return [
        "",
        "## 一次可核对的在线决策",
        "",
        f"1. 第 {before['step']} 步，{LABEL[role]} {phase} "
        f"阶段的物理统计为 {observation}。Qwen "
        f"提出的假设为「{safe(before['decision']['hypothesis'])}」。",
        f"2. 第 {before['ack']['step']} 步，两端确认 v{v}。其中 "
        f"{DIR_LABEL[rule['direction']]} 的 {rule['rule_id']} 选择 "
        f"{rule['group_id']}，施加 {rule['skill']}，目标 {rule['target']}"
        f"，接受概率 {rule['accept_probability']:.2f}，相对权重 "
        f"{rule['weight_multiplier']:.2f}。",
        f"3. 到第 {after['step']} 步反馈时，该规则接受量为 "
        f"{a['accepted']:,.1f}，非零量 {a['active']:,.1f}，对逐次 Actor "
        f"损失的累计贡献 {a['loss_sum'] / 4096 / 24:.6f}。"
        f"接收方物理窗口变化为 {changes}。",
        f"4. 接下来 Qwen 记录「{safe(after['decision']['reflection'])}"
        f"」。v{after['version']} 在第 {after['ack']['step']} 步生效，"
        f"动作为 {after['decision']['action']}。{action}",
        "以上引用是模型给出的简短理由。模型的归因可能有误，应以逐帧统计和确认记录为准。",
    ]


def throughput(root, resources, training):
    from statistics import mode

    from holomotion.src.agent.backbone import V9
    from holomotion.src.agent.export import table

    data = []
    intervals = ((100, 700), (1330, 1460), (1470, 1510), (1600, 9900))
    for model, path in [("V9", V9), ("V11", root)]:
        by_step = {
            q["vector_steps"]: q["training_wall_s"]
            for q in lines(path / "co/metrics.jsonl")
        }
        for start, end in intervals:
            if start not in by_step or end not in by_step:
                continue
            s = (by_step[end] - by_step[start]) / (end - start)
            data.append(
                dict(
                    run=model,
                    start=start,
                    end=end,
                    seconds_per_step=s,
                    joint_transitions_per_second=8192 / s,
                )
            )
    table(root / "throughput.csv", data)
    out = [
        "",
        "### 训练速度",
        "",
        "采用双人进程原生训练计时，相同物理步窗口相减。"
        "两端每步各推进 4096 个环境，表中吞吐按合计 8192 计算。"
        "前两段早于首次规则生效。短窗口容易受两端同步位置影响。",
        "",
        "|窗口|V9 秒/步|V11 秒/步|V11 双端物理转移/秒|",
        "|---|---:|---:|---:|",
    ]
    for a, b in intervals:
        pair = {x["run"]: x for x in data if x["start"] == a}
        if len(pair) == 2:
            out.append(
                f"|{a}–{b}|{pair['V9']['seconds_per_step']:.3f}|"
                f"{pair['V11']['seconds_per_step']:.3f}|"
                f"{pair['V11']['joint_transitions_per_second']:.0f}|"
            )
    out.extend(["", "V9 使用 GPU 0 跑双人，本次双人使用 GPU 1。"])
    for role in ("solo", "co"):
        windows = {q["step"]: q for q in training if q["task"] == role}
        if 1600 in windows and 9900 in windows:
            lo, hi = windows[1600], windows[9900]
            sync = hi["sync_s"] - lo["sync_s"]
            host = hi["agent_host_s"] - lo["agent_host_s"] - sync
            out.append(
                f"第 1600–9900 步{LABEL[role]}平均每步在双端交换调用内"
                f"耗时 {sync / 8300:.4f} 秒，调用以外的 Agent 主机计时"
                f"为 {host / 8300:.4f} 秒。"
            )
        states = [
            (x["gpu"], x["pcie_gen"], x["lanes"])
            for x in resources
            if x.get("role") == role and 1600 <= (x.get("step") or 0) < 9900
        ]
        if states:
            gpu, gen, lanes = mode(states)
            out.append(
                f"稳定段{LABEL[role]} GPU {gpu} 最常见的 PCIe 协商状态为 "
                f"Gen{gen} ×{lanes}。"
            )
    out.append(
        "卡位、经验处理和采样监控同时变化。启动在线迁移前已经存在的耗时差异"
        "不能归给规则生效后的 API 请求。"
    )
    return out


def origin_summary(transfer):
    from holomotion.src.agent.export import share

    out = ["", "按实际非零量统计教师经验的来源、类别和起始位置。", ""]
    for field, name, desc in [
        ("source", "physx", "物理经验"),
        ("source", "imagined", "想象经验"),
        ("sign", "negative", "负经验"),
        ("origin", "natural_execution", "从 f120 或更早的起点连续执行"),
        ("origin", "reference_initialized", "从 f120 之后的参考状态初始化"),
    ]:
        hits = [q for q in transfer if q[field] == name and q["active"] > 0]
        ratio = share(counter(hits, "active"), counter(transfer, "active"))
        first = min((q["version"] for q in hits), default=None)
        since = f"，首次非零在 v{first}" if first else ""
        out.append(f"- {desc}占 {percent(ratio)}{since}。")
    out.extend(
        [
            "",
            "更早的起点仍可能是随机起点。表中的来源只指被选作教师的经验。"
            "SuperMimic 原有的 Actor 更新仍使用 24 步想象轨迹，"
            "两个方向的迁移损失也都作用于接收方的想象轨迹。",
        ]
    )
    return out


def paired_results(root, scores):
    """Pair by environment only for identical initial state and reference."""
    import csv

    import torch

    from holomotion.src.agent.backbone import ROOT
    from holomotion.src.agent.export import table

    archive = ROOT / "physx_handoff_20261221_0153"
    with (archive / "stats/final/experiments.csv").open() as f:
        baseline = {
            (int(x["seed"]), x["src"]): x
            for x in csv.DictReader(f)
            if x["switch"] == "0" and x["src"] in ("V9", "V10")
        }
    pairs = []
    for q in scores:
        if q["task"] != "co" or q["protocol"] != "cold":
            continue
        seed = q["seed"]
        fresh = torch.load(
            root / "cold" / str(seed) / "co/trace_10000.pt",
            map_location="cpu",
            weights_only=False,
        )
        for name in ("V9", "V10"):
            old = baseline.get((seed, name))
            if not old or q["initial_sha256"] != old["initial"]:
                continue
            path = archive / "runs" / old["run"] / "trace_10000.pt"
            if not path.exists():
                continue
            prior = torch.load(path, map_location="cpu", weights_only=False)
            if not torch.equal(prior["ref"], fresh["ref"]):
                continue
            for event in [*GATES, "success"]:
                if event == "success":
                    a, b = prior["success"].bool(), fresh["success"].bool()
                    key = "successes"
                else:
                    a, b = prior["frames"] > event, fresh["frames"] > event
                    key = f"pass{event}"
                assert (
                    a.shape == b.shape == (4096,)
                    and a.sum().item() == int(old[key])
                    and b.sum().item() == q[key]
                )
                pairs.append(
                    dict(
                        baseline=name,
                        seed=seed,
                        event=event,
                        both=(a & b).sum().item(),
                        only_v11=(~a & b).sum().item(),
                        only_baseline=(a & ~b).sum().item(),
                        neither=(~a & ~b).sum().item(),
                    )
                )
    if not pairs:
        return ["", "缺少可核对的同初态、同参考数据，未做逐环境配对。"]
    table(root / "paired_cold.csv", pairs)
    out = [
        "",
        "### 相同初态下的双人结果",
        "",
        "仅在初态张量哈希与参考张量逐项相同的批次按环境编号配对。"
        "表内统计完整成功，分阶段配对见 paired_cold.csv。"
        "不同策略各自从地面跑完全程，不能据此推断中途换策略的效果。",
        "",
        "|历史版本|配对批数|均成功|仅 V11 成功|仅历史版本成功|均失败|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("V9", "V10"):
        rows = [
            r
            for r in pairs
            if r["baseline"] == name and r["event"] == "success"
        ]
        if rows:
            counts = "|".join(
                str(counter(rows, k))
                for k in ("both", "only_v11", "only_baseline", "neither")
            )
            out.append(f"|{name}|{len(rows)}|{counts}|")
    return out


def stage_summary(h, co):
    from holomotion.src.agent.export import share

    transitions = [
        ("起点→216", "n", "pass216"),
        ("216→262", "pass216", "pass262"),
        ("262→282", "pass262", "pass282"),
        ("282→342", "pass282", "pass342"),
        ("342→成功", "pass342", "successes"),
    ]
    out = [
        "",
        "### 双人通过上一阶段后的存活情况",
        "",
        "每一列都以到达该段起点的环境数为分母。",
        "",
        "|版本|" + "|".join(x[0] for x in transitions) + "|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, x in [*h.items(), ("V11", co)]:
        ratios = [percent(share(x[b], x[a])) for _, a, b in transitions]
        out.append(f"|{name}|" + "|".join(ratios) + "|")
    delta = [
        (100 * (co[b] / co[a] - h["V9"][b] / h["V9"][a]), label, a, b)
        for label, a, b in transitions
        if co[a] and h["V9"][a]
    ]
    diff, stage, a, b = min(delta)
    if diff < 0:
        out.extend(
            [
                "",
                f"相对 V9，条件通过率下降最多的是 {stage}，"
                f"V11 为 {co[b]}/{co[a]}，V9 为 {h['V9'][b]}/{h['V9'][a]}，"
                f"相差 {diff:.2f} 个百分点。"
                "不同版本进入该段的状态分布可能不同，"
                "仅凭此表无法分离前段误差累积和本段控制能力。",
            ]
        )
    return out


def equal_budget(root, prior, current, warm):
    """Use training log time *at* 10k, excluding both endpoint evaluations."""
    from holomotion.src.agent.backbone import V9

    def endpoint(folder):
        return next(
            x
            for x in lines(folder / "co/metrics.jsonl")
            if x["vector_steps"] == 10000
        )

    old, new = endpoint(V9), endpoint(root)
    v9w = read(V9 / "co/evaluation/eval_10000.json")
    wall, base = new["training_wall_s"], old["training_wall_s"]
    rate = current["sr"] * 100 * 3600 / wall
    prior_sr = prior["successes"] / prior["n"]
    other = prior_sr * 100 * 3600 / base
    if any(old[k] != new[k] for k in ("actor_updates", "world_updates")):
        raise ValueError("Update counts changed at 10k")
    return [
        "",
        "### 同一训练步的时间成本",
        "",
        f"训练内双人评估 V9 为 {v9w['successes']}/{v9w['n']}"
        f"（{percent(v9w['sr'])}），V11 为 {warm['successes']}/{warm['n']}"
        f"（{percent(warm['sr'])}）。",
        "",
        f"取两个版本双人进程在第 10000 步写入的 training_wall_s，"
        f"均在最终评分之前。两版均完成 {new['world_updates']} 次世界模型更新和"
        f" {new['actor_updates']} 次 Actor 更新。"
        f"V9 用时 {base / 3600:.3f} 小时，V11 用时 {wall / 3600:.3f} 小时"
        f"（{(wall / base - 1) * 100:+.1f}%）。",
        "",
        f"按三批双人冷评估的终点 SR 除以对应训练小时数，"
        f"V9 为 {other:.3f} 个百分点/小时，V11 为 {rate:.3f} 个百分点/小时"
        f"（{(rate / other - 1) * 100:+.1f}%）。以本次耗时，V11 需要达到 "
        f"{percent(prior_sr * wall / base)} 才能持平。"
        "没有在同一时刻评估两个版本，这个比值仅描述终点产出。",
    ]
