# V11 的 G1 单双人协同搬箱

单条动作 `sub7_smallbox_030_v00`，单训练种子 1729。每个物理步两端各收集 4096 个环境的转移。Solo 在 GPU 0 上运行，Co 在 GPU 1 上运行。推理时两个 Actor 各自独立，均不调用 Qwen。

## 查看已启动的实验

在仓库根目录执行。日常查看使用 status。export 在训练中可以更新中间表和图，只有全部评分齐备后才生成最终报告。

```bash
run_dir=outputs/hoi/v11_agent_030_20261221
bash scripts/run_v11_agent_training.sh status --output "$run_dir"
bash scripts/run_v11_agent_training.sh export --output "$run_dir"
```

控制器的摘要在 `controller.log`，双端确认在 `acks/`。训练器原生进度为 `solo/progress.json` 和 `co/progress.json`。从双方每 100 步的观测文件中配对读取，独立控制器会比进度文件略晚。每 2000 步保存两份优化器快照。可恢复的回放只保留最新一份，训练完成后在各自的 `checkpoint_final.pt`。

## 复现条件

- 需要本仓库的 `train.env`、Isaac Lab、两张 32 GiB 卡、G1 + Inspire 资产、本地 WEAVE 数据与固定的 WEAVE 子模块。
- 必须能读取 `outputs/hoi/grip_radius_v9_lift030_20261218/joint30k/{solo,co}/` 的源码快照、配置、初始权重和评分。历史记忆按本地 `physx_handoff_20261221_0153/stats/final/` 的归并 CSV 生成。历史大张量无需保留。Git 工作树本身不包含本机实验归档。
- CPU 控制器使用独立 Python 环境。接口配置从仓库根部的 `.env`、`.env.v11` 和进程环境中按同名键依次覆盖。可以直接使用 `OPENAI_MODEL`、`OPENAI_API_KEY`、`OPENAI_BASE_URL`，或使用 `.env.example` 的 `LLM_*` 命名。同一字段存在两种命名时，LLM 前缀优先。网关需要的思考开关可按服务实际支持情况通过 `LLM_EXTRA_BODY` 提供，默认不发送扩展字段。默认优先原生工具调用，`LLM_TOOL_MODE=json` 强制使用 JSON 工具协议，`LLM_RESPONSE_FORMAT=text` 使用普通文本 JSON。内部推理内容不写日志。

首次安装或迁移到新机器时执行下列准备操作。

```bash
source train.env
"$Train_CONDA_PREFIX/bin/python" -m venv --system-site-packages .venv-v11
.venv-v11/bin/python -m pip install -r holomotion/src/agent/requirements.txt
.venv-v11/bin/python scripts/check_llm_connection.py
taskset -c 16-23 env PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv-v11/bin/python -m pytest -q tests/test_v11_agent.py tests/test_v11_transfer.py
```

上面的 CPU 范围对应实验主机双人训练进程，单人使用 24-31。两种绑核下均验证了 CUDA Graph 中的迁移开关。换机器时按实际 CPU 拓扑选取。

训练入口的 run 子命令会在新的目录执行一次真实小规模验收，随后仅启动一组正式实验及评估。以下命令用于将来明确授权的新实验。已经运行时不要重复执行。precheck 和 formal 可以分开使用，前者的输出目录名必须是后者的目录名追加 `_precheck`。mock 为断开网络的集成测试，不能通过正式启动检查。

```bash
bash scripts/run_v11_agent_training.sh run --output outputs/hoi/NEW_RUN
```

## 设计与数据口径

1. `backbone.py` 按 SHA-256 校验 V9 运行时，复制两端训练源码的并集和当前 Agent 到各自实验的 `engine/`。配置继承 V9 的两机器人单箱动力学、相向观测、排除腕部俯仰与偏航的预览、奖励、优化器和 30k 调度前 10k。插入点为传递重置年龄、保留学习率分母和步末统计与离线保存。当前工作区的常规训练实现不被覆盖。
2. `experience.py` 在合并前分开 Solo、A、B 的局部左右手和共享箱体。供体按物理或想象、起始参考帧、阶段、角色和正负号索引。自然执行表示连续片段的重置帧不晚于 f120，包含随机起点，不能当作 f0 完整成功。保留最近四次交换，每 17 步交换。质量统计基于对应分层，正负号各自报告有效质量与覆盖帧。缺失统计用空值。
3. `executor.py` 在接收端按照逐样本状态筛选，固定大小的张量容纳每方向最多八条规则。力和接触使用连续指力代理，切向滑移需要连续接触且参考支撑面未发生变化。位移单位为厘米、姿态为度、切向滑移为毫米，正高度滞后表示箱子低于参考。教师标签停止梯度，仅对接收方的 Actor 想象目标加惩罚。对 WM 和 Critic 保持原始学习目标。
4. `controller.py` 配对相同步的物理统计。先进行原始世界模型预热，Actor 首次更新后的下一个完整统计窗口才请求决策。首次有效决策前迁移为零。服务只接收结构化摘要和可查询候选项。Pydantic 拒绝未知字段、越界值、失配角色、无效技能或不可用帧。完整快照支持空集，回滚也会生成新版本。
5. `coordinator.py` 在原 Gloo 交换中携带时钟和提交位。两个进程在同一交换边界更新固定张量，生效与过期均以 17 步边界计，失效时间向后对齐。等待服务时使用仍有效的旧规则。长时间没有有效服务，双方在同一边界保存后停止。Memory 以版本关联观测、规则、实际触发和反馈。短窗口变化只展示相关性。
6. 触发量为接收方按生存概率加权的非零惩罚次数。同一样本可被多个规则选中。逐条规则的 `loss_sum` 除以 4096 × 24 是其对该段逐次 Actor 损失的累计贡献。`feature_slope_sum` 是特征空间的局部斜率累积，Actor 参数梯度开关测试单独进行。主机计时包含部分 CUDA 同步。两卡同步等待与异步 API 时长都不能直接视为 Agent 新增训练时间。
7. 正式评分采用原 WEAVE PhysX 完整任务条件。存活过第 h 帧的判定为 `frames > h`。warm 为 10k 训练内评分，cold 为每个角色、每批扰动新进程加载一次同一 10k Actor。三批历史扰动按计数合并，额外扰动 91357 独立列出。Qwen 只接收在线随机起点物理反馈与模型诊断，不接收这些 V11 正式评估结果。

## 10k 检查点怎样评分

V11 每 2000 个物理向量步保存一次检查点。每 100 步的统计来自随机起点训练回合，供控制器选择经验。正式评分发生在第 10000 步，只有一对从零训练的 Actor 参与。

|阶段|运行方式|扰动种子|用途|
|---|---|---|---|
|Warm|保存 10k 快照后，在各自训练进程内使用当前 Actor 和已有 PhysX 场景|1729|与历史训练内成绩比较|
|Cold|每个任务、每批扰动都启动新进程，从本任务 `checkpoint_step_0010000.pt` 严格加载 `pi`|1729、31021、58037|三批成功总数除以 12288，作为主成绩|
|Holdout|同样在新进程中冷启动，复用同一个 10k 检查点|91357|单独报告，不合入主成绩|

每个任务每批 4096 个独立环境。双人环境中两台 G1 共搬一个箱子，每个环境只计一次成功。四批扰动对应同一个训练种子。Warm 和 Cold 都从 f0 开始，清空上一动作和 Transformer 的 KV 历史。相同的扰动种子保证抽取同一组扰动，复用场景与新建场景的仿真执行仍可能有差异。跨版本逐环境配对还需核对初态哈希及参考张量。

### 每个回合怎样执行

1. 按 f0 的关节、基座、箱体参考状态重置。对箱体和每台机器人的基座水平坐标分别施加每轴 ±1 cm、±2 cm 的均匀扰动，基座偏航角 ±3°，53 个关节各 ±0.02 rad，随后裁剪至关节限位。
2. 每 20 ms 更新一次动作。Actor 读取物理观测、上一动作和后续 5、10、15、20 帧的参考目标。双人两台 G1 共享双人策略权重，各自保留独立 KV 历史，每台输出 41 维动作。PD 目标由 PhysX 执行，每次动作推进四个仿真子步。评分期间不更新权重，不调用 Qwen、另一任务的 Actor 或世界模型预测下一帧。
3. 跟踪至 f379。首次失败后该环境不再计入后续存活和成功，不能重置重试。箱体误差与失败判断使用经过地面可行性修正的参考，原始参考位置误差另记为 `raw_cm`。

### 失败和成功判据

任何一台机器人的基座位置误差超过 25 cm、腕或踝关键点高度误差超过 25 cm、箱心位置误差超过 25 cm，都会判失败。基座与箱体的倾斜判据分别比较实际与参考旋转矩阵 `[2,2]` 元素之差的绝对值，阈值为 0.8 和 0.3。两者均为无量纲量，参考允许箱体倾斜。参考要求接触时，若任一台机器人双手都未触箱连续达到 10 帧，同样判失败。多个失败标志可同时出现。

每只手的六个手箱接触通道中，只要有一个力的模长大于 1 N 即计为触箱。离地间隙根据箱体姿态、尺寸和箱心高度计算，取箱体最低点相对地面的高度。

- `weave_sr` 统计完整存活至 f379 的环境比例。
- 主成绩 `sr` 要求全程存活，曾至少一帧箱底离地超过 5 cm 且所有手同时触箱，并且最后 10 帧内至少一帧箱底离地小于 5 cm 且所有手都已放开。
- 通过 f216 等价于 `frames > 216`。阶段条件通过率的分母是通过上一道门槛的环境数。以这轮三批双人为例，6704 个通过 f216，2902 个通过 f262，条件通过率为 43.29%。最终成功 595 个，完整成功率为 595 / 12288，即 4.842%。

### 代码入口

- [训练内评分](../holomotion/scripts/weave_hoi/lift/native.py) 与 [冷评估调度](../holomotion/src/agent/cold.py) 共用 [扰动与 PhysX 评分器](../holomotion/scripts/weave_hoi/lift/evaluation.py)。
- [终止判据](../holomotion/scripts/weave_hoi/lift/task.py)、[手部接触](../holomotion/scripts/weave_hoi/lift/dynamics.py) 和 [物理执行](../holomotion/scripts/weave_hoi/lift/scene.py) 定义回合行为。
- [汇总与一致性检查](../holomotion/src/agent/export.py) 交叉核对评分 JSON、逐环境结果与 10k 快照文件哈希。完整成功数取自 `success`，不能只用存活帧数推断。评估只保留环境 0 的逐帧轨迹，以及所有环境的 `frames` 和 `success`。

## 断点恢复与导出

只在训练进程均已退出且两个 `checkpoint_recovery.pt` 齐备时执行 resume。它校验同一实验、步数、动态 RNG 和策略摘要，归档旧目录、还原配对记忆，再使用冻结的运行时和最新回放恢复。物理回合重新初始化，学习状态和调度继续。evaluate 只补全尚未通过审计的冷评估，使用现有 10k 快照。

```bash
bash scripts/run_v11_agent_training.sh resume --output "$run_dir"
bash scripts/run_v11_agent_training.sh evaluate --output "$run_dir"
```

结果入口为实验目录下的 `result.md`。在线和离线分别查看 `training_metrics.csv` 与 `evaluation_results.csv`。决策审计从 `agent_decisions.jsonl` 的版本号关联 `agent_memory.jsonl`、`api_calls.jsonl`、`transfer_history.csv`、`decision_feedback.csv` 与 `acks/`。版本间的体验差异不足以证明因果关系。

## 本次运行的审计

V11 的两端训练源码冻结在实验目录 `engine/`。本轮第 2000 步附近仅重启了 CPU 控制器并增加查询上限，记录见 `run_initial.json`、`controller_limits.jsonl` 和 `run.json`。复核阶段在工作区增加了规则联合校验，冻结的训练器没有追溯应用这项修正。用 `condition_audit.csv` 查看发生冲突的条件、暴露量和非零激活量。

在 `throughput.csv` 中对比 V9 和 V11 相同训练窗口的每步用时。冷评估按三批扰动的总成功数除以总环境数计算。若保留了历史小型 `trace_10000.pt`，导出器还会在初态哈希和参考张量均相同的批次按环境编号比较双人各阶段，写入 `paired_cold.csv`。

以下命令只核验现有检查点和生成报告，不启动训练或向模型服务发送请求。

```bash
source train.env
run_dir=outputs/hoi/v11_agent_030_20261221
"$Train_CONDA_PREFIX/bin/python" -m holomotion.src.agent.audit "$run_dir"
bash scripts/run_v11_agent_training.sh export --output "$run_dir"
```
