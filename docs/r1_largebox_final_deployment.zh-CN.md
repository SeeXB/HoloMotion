# R1 largebox 032 / 087 / 089 最新实验模型部署

2026-11-24：用户要求上传 032 中线进手候选。当前 `032` / `032-midline9`
指向 `models/r1/sub10_largebox_032_midline_entry_left9_bounded_final26k_fp32_20261124/`。
复用原 032 26k ONNX 权重，新增分阶段外张及左右手前后中线补偿，并约束参考关节限位。
板端已补充 offset 运行时支持；032、003、087、089、032-26k 五项无动作回放和
C++ 合成检查通过。新 032 覆盖 377 帧，最大耗时 4.01 ms，目标误差 5.73e-7 rad。
上传没有启动实机控制。此候选仍未通过稳定搬运验收，保留试验授权与失败标记。

本次 032 摆位：从下文原摆位向**机器人自身左侧移动 9 cm**，箱中心位于身体中线
左约 9.8 cm、骨盆垂直投影前约 32.4 cm；箱近面在左脚尖前约 0.5 cm。
箱子左右宽 30.5 cm、前后深 24.5 cm、高 27 cm，正放、平放地面。
图与部署回执位于 `not_for_commit/r1_deploy/032_midline9_20261124/`。
`032-26k` 保留原无补偿版本；`087`、`089` 仍使用下文原摆位。

以下为 2026-11-23 三个原始模型的部署记录；其中 032 主入口现已更新如上。

2026-11-23 用户要求上传三个新模型后，本地和板端主入口已更新为各任务
最新的 `checkpoint_final.pt`，均使用 CPU FP32 ONNX：

- `032` / `032-26k`：自己的 23k 继续微调至 26k，训练箱宽 24.5 cm，
  评测箱宽 30.5 cm。
- `087` / `087-27k`：自己的 26k 继续微调至 27k，采用全夹持段居中参考、
  侧面接近路径及 1.5 cm 脚部避让；评测箱宽 30.5 cm。
- `089` / `089-25p5k`：自己的 23k 先做全程居中微调，再做掌面跟踪精度
  微调，累计 25.5k；允许小幅身体参考调整。

三份新包共 30 个文件已在板端逐一核对 SHA256。无动作检查分别覆盖
377 / 432 / 412 帧，最大推理耗时 4.04 / 4.14 / 4.16 ms，
最大目标误差均低于 2.15e-6 rad；C++ 合成状态的停止、超时与限幅检查通过。
记录位于 `not_for_commit/r1_deploy/latest_three_20261123/`。
本次未初始化 DDS、未启动电机或改变机器人模式。默认 003 和部署控制代码未改动。
后续板端文件同步使用 rsync。

部署只依赖本库、NumPy、ONNX Runtime 与现有官方 C++ SDK 通信程序。
旧模型保留，可使用 `032-23k`、`087-23k`、`087-26k` 和 `089-23k` 回退。
此前从 003 checkpoint 迁移的 032 paired-transfer 包已撤回主入口；
当前 032 新包的 checkpoint 来源是 032 自己的模型。

旧 087 26k 已包含接触点下移：从本任务 087 23k 最终 checkpoint 初始化，增加
2k Isaac + 1k MuJoCo 更新；使用 `center_in10_closure_v5` 参考，每手内收
1 cm、掌心下移 4 cm，完整夹持参考的掌心位于箱体高度中心附近。这不是从
003 迁移的模型，也不是尚未应用下移的版本。该参考求解也调整了抓取段的
根部和腰部姿态，并非只改双臂。参考居中不代表实际接触已居中：已有两引擎
回放均未通过搬运验收，实际箱子未被有效带起，随后掌心随空手轨迹上抬。
本次复核记录位于 `not_for_commit/r1_deploy/087_recheck_20261123/`；
其中 `contact_reference_vs_physics.json` 区分参考掌心与仿真掌心坐标。

这三个新模型没有通过完整双引擎搬运和接触居中验收。2026-11-23 用户已明确要求作为
实机试验版本上传。模型包保留 `simulation_passed=false`、
`exported_simulation_passed=false` 和 `simulation_evaluation_failed.json`。
`experiment_authorization.json` 将本次请求绑定到具体模型、参考、checkpoint 和
manifest 的 SHA256；改变任意包内容后需重新准备对应的试验记录。
统一启动器保留仿真通过要求；这三项任务在配置中显式引用上述试验记录。

## 统一入口与扩展

003、032、087、089 使用同一个入口和控制流程：

```bash
bash holomotion/scripts/deployment/run_r1.sh --list
bash holomotion/scripts/deployment/run_r1.sh 003 --check
bash holomotion/scripts/deployment/run_r1.sh 032 --check
```

不指定任务时默认选择 003；不指定模式时默认只检查。任务配置位于
`holomotion/scripts/deployment/r1_tasks.json`。增加任务只需在 `tasks` 中登记：

```json
"new_motion": {
  "bundle": "models/r1/new_motion_bundle",
  "reference_clip": "new_motion_clip"
}
```

模型默认使用包内 `preflight_replay.npz`；`replay` 可指定其他回放文件。
配置路径均相对于仓库根目录，也支持绝对路径。`--config` 或 `R1_TASK_CONFIG`
可以选择另一份任务表。试验模型需显式配置 `experimental_authorization`，
已绑定的授权校验不变。模型中的 `reference_clip` 必须与登记的任务一致。

原来的 `run_r1_003.sh`、`run_r1_largebox.sh` 和按任务命名的脚本只负责转发，
不再各自维护启动逻辑。003 的 `R1_003_BUNDLE` / `R1_003_REPLAY` 覆盖方式保留；
旧 20k、22k 模型也可通过 `003-20k`、`003-22k` 任务选择。

在板端 `~/sxb/HoloMotion` 下，仅执行无动作检查：

```bash
bash holomotion/scripts/deployment/run_r1.sh 032 --check
bash holomotion/scripts/deployment/run_r1.sh 087 --check
bash holomotion/scripts/deployment/run_r1.sh 089 --check
```

由现场操作员启动相应任务：

```bash
bash holomotion/scripts/deployment/run_r1.sh 032 --run
bash holomotion/scripts/deployment/run_r1.sh 087 --run
bash holomotion/scripts/deployment/run_r1.sh 089 --run
```

每次只运行一个任务。入口先做完整推理回放和 C++ 合成状态检查，再进入官方
Stance；站稳后松开全部按键，按下并松开遥控器 **A**，随后从第 0 帧连续执行。
**B、Select、L1+R1 或 Ctrl+C** 停止并进入阻尼。官方模式为空时的恢复流程、
500 Hz C++ 控制、50 Hz 源 tick 策略时钟、状态超时与力矩/关节限幅沿用 003。
不在模型第 0 帧长期等待操作员确认。

部署轨迹的箱体名义尺寸仍为左右 30.5 cm、前后 24.5 cm、上下 27 cm、质量 0.1 kg，
箱体靠近脚尖。已逐一核对当前 032、087、089 模型对应的初始物理状态，
上述三个原始版本的箱体位置、朝向和脚尖间隙一致。原仿真名义摆位为箱子近侧面离最前脚尖约 0.5 cm，
箱心位于初始骨盆垂直投影前方 32.4 cm、向机器人左侧 0.8 cm；
实机摆放容差尚未验证。逐模型数据及所绑定的 ONNX SHA256 记录位于
`not_for_commit/r1_deploy/latest_three_20261123/nominal_box_placements.json`。
032 的 24.5 cm 指训练碰撞箱宽，实机仍使用左右 30.5 cm 的箱子。
打包上传保持所选最终 checkpoint 的权重、离线参考和 FP32 精度。

模型分别位于：

- `models/r1/sub10_largebox_032_midline_entry_left9_bounded_final26k_fp32_20261124/`（当前 032、032-midline9）
- `models/r1/sub10_largebox_032_train245_final26k_fp32_20261123/`（032-26k 回退）
- `models/r1/sub10_largebox_087_center_side_final27k_fp32_20261123/`（当前 087、087-27k）
- `models/r1/sub10_largebox_089_center_precision_final25p5k_fp32_20261123/`（当前 089、089-25p5k）
- `models/r1/sub10_largebox_032_omni_final23k_fp32_20261123/`（032-23k 回退）
- `models/r1/sub10_largebox_032_paired_transfer_final3k_fp32_20261123/`（已撤回默认入口）
- `models/r1/sub10_largebox_087_grasp_offset_final26k_fp32_20261123/`（087-26k 回退）
- `models/r1/sub10_largebox_087_omni_final23k_fp32_20261123/`（087-23k 回退）
- `models/r1/sub10_largebox_089_omni_final23k_fp32_20261123/`（089-23k 回退）

各包的 `preflight_replay.npz` 覆盖完整参考，目标来自同输入的原生 CPU FP32 策略。
无动作检查核对模型/参考/回放 SHA256、26 关节顺序、官方站姿来源、全帧数值误差、
20 ms 推理时限，以及 C++ 的超时、停止和投影检查。
无动作检查成功表示技术部署检查通过，不表示抓箱或实机验证通过。

003 默认入口和模型保留；本次上传与检查不改变机器人模式、不启动实机控制。
