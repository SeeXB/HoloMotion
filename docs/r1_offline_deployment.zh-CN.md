# R1 003 独立部署

所有 R1 任务现使用统一入口和任务配置表。003 的启动命令为：

```bash
bash holomotion/scripts/deployment/run_r1.sh 003 --check
bash holomotion/scripts/deployment/run_r1.sh 003 --run
```

`--list` 列出任务；不带任务或模式时默认检查 003。原 `run_r1_003.sh`
仅转发到上述入口，仍兼容原命令。任务选择、扩展配置和其他模型说明见
[统一 R1 任务部署](r1_largebox_final_deployment.zh-CN.md#统一入口与扩展)。

部署目录为板子上的 `/home/unitree/sxb/HoloMotion`。部署只使用本仓库、NumPy、
ONNX Runtime 和官方 C++ Unitree SDK；无需 Isaac、PyTorch、HoloSoma 或 Python
Unitree SDK。Python 推理通过本机 UDP 向 C++ 进程发送虚拟 PD 目标；C++ 独占
机器人 `rt/lowstate` 与 `rt/lowcmd`。官方站立和控制权释放也通过 C++ RPC 执行。

## 安装与文件

代码基线为 `13216cd`，本次部署增量另存板子上的
`not_for_commit/r1_deploy/deployment_inventory.json`，记录源文件和二进制 SHA256。
机器人网卡为 `eth10`，SDK 为 `/home/unitree/unitree_sdk2`。
独立环境 `.venv-r1-standalone` 使用 Python 3.10；仅安装部署 requirements，
不使用 `--system-site-packages`。在新板子上安装可执行：

```bash
cd ~/sxb/HoloMotion
R1_BASE_PYTHON=/path/to/python3.10 \
  bash holomotion/scripts/deployment/install_r1.sh
```

003 默认已切换为 `models/r1/sub3_largebox_003_dual_engine_fp32_26k_20261122/`，
沿父检查点累计约 26,046 次更新，CPU FP32 ONNX，模型 SHA256：
`a3f117e3dabf418756a52388b2990346d4551b355af227cd9fb4c248cde38ab0`。
该部署 ONNX 在 Isaac PhysX 和原生 MuJoCo 3.16（2 ms 显式 PD）完成完整 003 搬运及
受控放箱；Isaac 先站立 10/60 秒后执行也通过严格夹持检查。模型包中的
`dual_engine_qualification.json`、`standing_qualification.json` 保留物理验收证据。

2026-11-22 的板端 aarch64 无动作复测使用 ORT 1.23.2、NumPy 2.2.6、CPU 单线程，
476 帧回放目标误差为 3.58e-7 rad；正式默认入口的推理 P99 为 4.04 ms、最大 4.46 ms，
均小于 20 ms。C++ 合成状态与停止/限幅检查全部通过。切换记录为
`not_for_commit/r1_deploy/validation/003_dual_engine_26k_deployment.json`。
本轮未启动机器人控制或修改机器人模式，实机抓箱效果尚未验证。

模型包含 476 帧（9.5 秒），从实测官方 Stance 开始。箱体按机器人坐标摆放：
**左右 30.5 cm、前后 24.5 cm、上下 27 cm，质量 0.1 kg**；仍放在贴近脚尖的位置。
此版训练实体左右为 22.45 cm，使用上侧居中夹持和起步避让、末段放置位置调整，
无交互奖励。参考与评测说明见 [箱体任务说明](omomo_box_imitation.zh-CN.md)。
旧 22k、20k 模型和回退入口保留，其他任务仍为未启用的归档。

## 无动作检查

```bash
cd ~/sxb/HoloMotion
bash holomotion/scripts/deployment/run_r1_003.sh --check
```

默认不传参数也是 `--check`。检查核对包内 SHA256、26 关节顺序、PD 参数、
CPU provider、完整 476 帧回放的主机/板端输出误差与 20 ms 推理时限；再运行
C++ 合成状态测试，覆盖 B、Select、L1+R1、策略超时锁止和力矩投影。
测试只用 loopback IPC，不初始化 DDS，不请求 Stance，也不发送机器人命令。
结果写入 `not_for_commit/r1_deploy/validation/` 下的
`sub3_largebox_003_dual_engine_fp32_26k_20261122_preflight_latest.json`。
该报告表示无动作检查通过，不能视为实机成功。

## 现场执行

现场操作员确认双脚落地、箱子位置及防跌保护就绪后运行：

```bash
cd ~/sxb/HoloMotion
bash holomotion/scripts/deployment/run_r1_003.sh --run
```

1. 脚本先重新做无动作检查。进入 `--run` 后，以 C++ RPC 查询 MotionSwitcher；
   若官方服务已释放（模式名为空），先恢复官方 `ai` 模式，再只读轮询官方 sport
   服务的 FSM，确认响应后请求零力矩（FSM 0），读回确认 FSM 0 后请求一次
   Stance（FSM 4）。模式不为空时直接进入官方站立，不额外切零力矩。
   若检测到残留策略或 bridge，先报告 PID 并退出，不抢占控制；模式请求或状态确认
   失败也退出。零力矩阶段不提供支撑力矩，运行前须保持防跌保护。
2. 官方控制仍保持时，操作员确认落地站稳。松开所有按键，按下并松开 **A**。
   此前只读状态，不创建 LowCmd 发布器、不释放官方控制。
3. 从实时测得的姿态和负载接管，等待控制权稳定，并用左腕约 0.03 rad 的微小探测
   确认电机已响应。探测后重新测量姿态。
4. 接管完成后直接从第 0 帧完整播放，保留站立及过渡段，**不需要第二次 A**。
   操作员等待始终发生在官方 Stance 阶段；不让本模型冻结第 0 帧长期等待。
5. 结束后策略继续使用实时反馈保持末帧。**B、Select 或 L1+R1** 停止并进入阻尼，
   Ctrl+C 也走阻尼清理路径。阻尼停止不等于恢复官方站立；继续运行需重新启动。

C++ 以 500 Hz 从最新 CRC 正确、源 tick 前进的状态重算受限 PD 力矩。
Python 策略等到源时间前进 20 ms 才推进一帧，不追赶缓存旧数据；状态源延迟或
策略失联触发 C++ 锁止阻尼，之后的新动作不能解除锁止。模型虚拟目标可以超出
URDF 角度范围，最终 LowCmd 的 q 被限制在关节范围，通过前馈补偿保留训练时的
限幅 PD 力矩。头部两关节使用本模型的命名顺序，未套用旧 WBT actor 的头部校正。

旧 20k 模型已有用户反馈：实机行走稳定，起步时会向前挪动。该结果由用户现场报告，
不是本次远程检查执行的机器人动作。当前 26k 模型仅完成仿真与板端无动作检查，尚未实机验证。

旧模型和回退入口保留。22k 回退入口为
`holomotion/scripts/deployment/run_r1_003_standing_22k.sh`，也支持 `--check` / `--run`。
20k 回退入口仍为：

```bash
bash holomotion/scripts/deployment/run_r1_003_20k.sh --run
```

回退入口使用原模型目录 `models/r1/sub3_largebox_003_20k_fp32/` 和原回放校验。
新旧入口共用同一个运行锁；切换模型需要先退出当前控制程序，再重新启动。

## 旧 20k 模型第 0 帧持续站立检查（2026-11-22）

003 的训练轨迹仅有 0.5 秒纯站姿，随后为 2 秒动作过渡。额外 Isaac PhysX
检查使用部署的同一个 FP32 ONNX、训练时冻结的物理源码和脚尖附近实物尺寸箱体，
固定参考第 0 帧并持续更新反馈。10 秒内未跌倒，但机器人水平漂移约 **1.37 m**，
箱子也被脚推移；最大躯干倾角约 4.67°，高度变化约 7.8 mm。
60 秒内同样未跌倒，但最大水平漂移达到 **8.58 m**，同样不满足原地稳定站立。
保持后完整轨迹能够抬箱，不会抵消等待期间的漂移。
因此启动流程已改为官方 Stance 中等待一次 A 确认，接管后连续播放，不做模型长期等待。
完整报告保存在工作站 `logs/r1-003-standing-hold-20261122/`，10 秒固定世界相机视频为
`standing_10s_fixed_camera.mp4`。仿真未加扰动或域随机化；这不是稳站鲁棒性验收。
此检查没有证明末帧长期保持能力；末尾保持仍需现场及时停止。

## 重新启动时 Stance 报 3104

板端官方 SDK 的 `3104` 表示 RPC API 调用超时。若上一次运行已经 ReleaseMode，
停止低层控制并不会自动恢复官方运动服务；此时 MotionSwitcher 可正常回复，但模式名
为空，直接调用 sport 服务的 Stance 会超时。这发生在模型接管前，不代表 ONNX 推理失败。

启动代码先排查残留控制进程，再执行“查询模式 → 模式为空时以 C++ SelectMode(ai)
恢复 → 只读查询 sport FSM 直到服务就绪 → 请求零力矩并读回确认 FSM 0 → 请求
Stance（FSM 4）”。零力矩仅用于模式为空的恢复分支；模式已有值时跳过。
仅在 `--run` 中执行恢复；`--check` 不初始化 DDS。状态轮询允许等待启动中的服务，
SelectMode、ZeroTorque 和 Stance 超时后不会盲目重复写请求；未确认 FSM 0 不会请求站立。
退出时仍保持阻尼清理，不自动恢复官方服务或站立；恢复留给下一次现场确认后的启动。
该恢复代码已通过模拟调用顺序、板端编译和无动作自测，实际恢复需由操作员重新运行
实机入口完成。之前只读诊断的结果见 `not_for_commit/r1_deploy/stance_3104_diagnosis.json`。
