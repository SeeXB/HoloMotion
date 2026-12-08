# R1 EDU HoloMotion Porting Plan

## Asset source and acceptance contract

The pinned URDF has a `pelvis_link` root, 26 revolute joints, 14 fixed joints, and a summed link mass of 29.138 kg. Its 26 joints comprise 12 leg, 10 arm, two waist, and two head joints. Each wrist roll link contains the terminal collision mesh. The two ankles have explicit pitch and roll joints in the tree and fixed attachments for the A/B rods and constraint links. Isaac Lab merges those fixed links and exposes equivalent serial ankle motion. [Pinned Unitree URDF][urdf]

The lab inventory in the project brief specifies one R1 EDU with fixed palms. Unitree lists the EDU at 26–40 DOF with optional dexterous hands. Its SDK distinguishes serial pitch/roll and parallel A/B ankle modes and maps the 26 logical joint indices to sparse DDS motor slots. The lab unit's palm geometry, joint signs, encoder zeros, and firmware behavior still require physical verification. [Unitree specifications][specs] · [Unitree SDK reference][sdk]

Both `wrist_roll_link` bodies are terminal links without an additional simulated hand assembly. Each collision STL is attached at the wrist link origin with unit scale. The asset validator measures the following axis-aligned bounds in millimeters in those link frames. These are the bounds of the entire terminal link mesh. The contact surface for the carrying task depends on the physical palm geometry and wrist orientation.

| Collision link | Local X | Local Y | Local Z |
| --- | ---: | ---: | ---: |
| `left_wrist_roll_link` | −2.17 to 142.66 | −40.25 to 36.13 | −34.98 to 36.03 |
| `right_wrist_roll_link` | −2.17 to 142.66 | −36.13 to 40.25 | −34.98 to 36.03 |

The A and B linkage branches start on each knee and end at their respective rod links. The corresponding constraint links are fixed children of that side's ankle roll link. The URDF tree has no connection between the rod ends and these constraint links. PhysX therefore exercises ankle pitch/roll as serial joints, and the actual parallel transmission remains a hardware validation item. [Pinned Unitree URDF][urdf]

The [asset manifest](../assets/robots/unitree/R1/26dof/manifest.json) records SHA-256 hashes for the original URDF and 44 meshes. The reference joint order comes from the pinned URDF. HoloMotion maps that order to the articulation order by name.

## Proposed files and modules

- `assets/robots/unitree/R1/26dof/official_r1_description/R1.urdf`, `meshes/`, `manifest.json`
- `holomotion/config/robot/unitree/R1/26dof/26dof_training_isaaclab.yaml`
- `holomotion/config/robot/unitree/R1/26dof/26dof_standing_isaaclab.yaml`
- `holomotion/config/training/motion_tracking/r1_scripted_tracking_v0_1.yaml` and `holomotion/config/evaluation/r1_scripted_tracking_isaaclab.yaml`
- `holomotion/scripts/tools/validate_r1_asset.py`, `smoke_r1_isaaclab.py`, and `make_r1_smoke_reference.py`
- `holomotion/config/motion_retargeting/unitree_R1_retargeting.yaml`
- later: `holomotion/src/env/box_carrying/`, `holomotion/src/algo/mappo/`, and `holomotion/src/algo/cross_scale/`

Prefer configuration and small adapters over edits to G1 code paths. Any shared helper must preserve existing G1 behavior and have a G1 regression smoke test.

## R1 configuration contract

The robot config must define, in one order-preserving source of truth:

- `dof_names`, `actions_dim`, `dof_obs_size`, and default joint angles;
- `body_names`, root/torso/anchor body, key bodies, feet/contact bodies;
- left/right leg, waist, arm, and wrist groups;
- exact actuator type, stiffness/damping, effort and velocity limits, action scale;
- URDF path, USD cache root, root link, and conversion options;
- motion retargeting joint/body mapping and reference FPS.

Startup validation must reject missing names, duplicates, mismatched dimensions, non-finite limits, and selectors that do not exist in the converted articulation. Fixed ankle joints and linkage/constraint links must be represented as bodies where physics requires them but excluded from action/observation DOF vectors.

## Staged implementation

### R1.0: asset and contract

Vendor the pinned asset, parse it without Isaac Lab, generate the manifest, and implement XML/config checks. Review joint limits, inertial values, meshes, ankle closure representation, and palm geometry against the actual EDU. Deliverable: a failing-fast validator and a checked-in report.

### R1.1: Isaac Lab articulation

The R1 robot config and PPO smoke recipe use the existing scene builder and URDF converter. The first host check loaded the official asset, matched 26 actuated joints and 27 rigid bodies by name, checked the actuator effort and velocity limits, and found all four wrist and ankle contact bodies.

The articulation probe checks the ordered URDF joint list and the declared action and observation dimensions. It builds the `dof_pos` action manager from the selected training recipe and passes a distinct input for each of the 26 joints. Each simulated target matched its own input scaled by 0.1 radians per action unit and added to its default angle. Both the neutral and standing probes passed on the host. The standing HDF5 and manifest remained byte-identical to the original export. The logs are in `/tmp/holomotion-r1/review/r1-actions.61Rs0i/`.

The full training environment also matched the URDF and PhysX joint orders in both directions through the reference-motion command. The result is recorded in `/tmp/holomotion-r1/action-probe.log`.

### R1.2: controller and observations

The PPO smoke recipe uses the existing joint-position action term, the R1 implicit PD configuration, and R1-specific observation and reward bodies. The scripted standing check sets its initial pelvis height from the collision mesh geometry and feeds pelvis orientation and angular velocity back into the ankle targets.

The zero pose at 0.800 m starts with 59 mm of foot clearance, measured from the official collision meshes and URDF forward kinematics. On a flat plane it fell to a pelvis height of 0.119 m within five seconds. A 49-case position-target sweep varied knee flexion, hip pitch, arm spread, and PD gains. The geometry-calibrated cases started with 4 mm clearance and made bilateral ground contact. Every case lost upright posture within the five-second rollout. The geometry and contact traces are in `/tmp/holomotion-r1/standing/standing-sweep.json` and `/tmp/holomotion-r1/standing/stance-balance.json`.

In the subsequent matched comparison, 17 of 24 ankle-feedback trials met the five-second standing check. Each of the eight fixed-target controls fell. The reproducible check selects the feedback trial with the lowest maximum pelvis inclination and adds a four-second, 0.20 rad bilateral elbow trajectory within an eight-second rollout. The sweep data are in `/tmp/holomotion-r1/standing/ankle-feedback.json`.

The `--standing` check completed on the host RTX 5090. The pelvis stayed at or above 0.732 m with a maximum inclination of 1.09°. Both feet registered support in every sample after the first second. Both elbows traveled 0.199 rad and had mean absolute tracking error of approximately 0.012 rad. The run log is `/tmp/holomotion-r1/standing/repro.log`.

The same check can export the executed trajectory as a compact HDF5 clip. It samples the PhysX root and joint state at 50 Hz, converts the root rotation to XYZW, and writes the 26 joint positions in URDF order. The resulting `r1_standing_elbow` clip contains 400 frames.

### R1.3: motion tracking

Add R1 retargeting metadata, convert a minimal reference clip, run the existing motion-tracking PPO, save/load a checkpoint, and replay it deterministically. Deliverable: short tracking evaluation with logged tracking and fall metrics.

### R1.4: carrying environments

Build Passive Support Box with common geometry/physics parameters. Implement SoloCarry first, then two independent R1 articulations and Static Cooperative Lifting. Keep ground-truth state and simple phase curriculum. Deliverable: scripted task reset/termination and PPO/MAPPO baseline environments.

### R1.5: research modules

Implement MAPPO/CTDE, object-centric packet schema, transfer filter, advantage-weighted auxiliary updates, and coordinator. Add transfer acceptance, executability, distribution-shift, and negative-transfer metrics before running the full ablations.

### R1.6: optional SuperMimic

Only after baseline parity, add a shared R1 body encoder with single/multi interaction heads and measured imagined-rollout error. Keep this behind a config flag so CBPC can run without it.

## Commands and evidence

From the repository root, run the static validator and the one-articulation Isaac Lab check:

```bash
source train.env
"$Train_CONDA_PREFIX/bin/python" -m holomotion.scripts.tools.validate_r1_asset
CUDA_VISIBLE_DEVICES=0 "$Train_CONDA_PREFIX/bin/python" -m holomotion.scripts.tools.smoke_r1_isaaclab
CUDA_VISIBLE_DEVICES=0 "$Train_CONDA_PREFIX/bin/python" -m holomotion.scripts.tools.smoke_r1_isaaclab --standing
```

Generate a fresh 120-frame, 50 Hz synthetic clip and run PPO with one environment, 32 control steps, and seed 42:

```bash
smoke_dir=$(mktemp -d /tmp/holomotion-r1.XXXXXX)
"$Train_CONDA_PREFIX/bin/python" -m holomotion.scripts.tools.make_r1_smoke_reference "$smoke_dir/reference"
CUDA_VISIBLE_DEVICES=0 "$Train_CONDA_PREFIX/bin/python" -m holomotion.src.training.train \
  --config-name=training/motion_tracking/r1_motion_tracking_v0_1 \
  "train_hdf5_roots=[{root:$smoke_dir/reference,ratio:1.0}]" \
  base_dir="$smoke_dir/runs" robot.asset.usd_cache_root="$smoke_dir/usd"
```

To capture the scripted standing and elbow motion for training, run:

```bash
CUDA_VISIBLE_DEVICES=0 "$Train_CONDA_PREFIX/bin/python" -m holomotion.scripts.tools.smoke_r1_isaaclab \
  --standing --reference-out "$smoke_dir/standing_reference"
```

The fixture stores an identity XYZW root quaternion, constant root height of 0.8 m, and zero joint angles in URDF order. PPO saved actor, critic, and optimizer state. A fresh training process loaded that checkpoint using the `checkpoint` override and completed another update. The zero pose and implicit PD gains are provisional parameters for the training smoke recipe. Tracking a retargeted upper-body clip remains a simulation milestone. Real R1 tests require a separate, immediately preceding human confirmation.

On 2026-12-08, the locked cu128 environment completed the articulation probe and quit normally. With seed 42, the PPO and resumed runs logged value-function losses of 2.6823 and 2.3985, respectively. Their host logs are `articulation-final.log`, `ppo-cu128.log` and `ppo-cu128-resume.log` under `/tmp/holomotion-r1/`.

On the RTX 5090 host used for this port, the commands ran with `taskset -c 16-31` before the Python executable after intermittent import failures. That CPU range is the E-core range on this host. To reproduce checkpoint loading, run the same PPO command with `checkpoint=/absolute/path/to/model_0.pt` and a different `experiment_name`.

Replay the checkpoint through the existing Isaac Lab evaluator with the explicit R1 robot config:

```bash
checkpoint=$(find "$smoke_dir/runs" -name model_0.pt -print -quit)
CUDA_VISIBLE_DEVICES=0 "$Train_CONDA_PREFIX/bin/python" -m holomotion.src.evaluation.eval_motion_tracking_single \
  robot=unitree/R1/26dof/26dof_training_isaaclab \
  checkpoint="$checkpoint" motion_h5_path="$smoke_dir/reference" \
  project_name=HoloMotionR1 experiment_name=r1_replay base_dir="$smoke_dir/eval" \
  num_envs=1 headless=true dump_npzs=true \
  robot.motion.dataloader.num_workers=0 robot.motion.dataloader.timeout=0 \
  robot.asset.usd_cache_root="$smoke_dir/usd" \
  terrain.generator.color_scheme=none terrain.generator.border_width=5.0
```

Two independent replay processes each wrote 115 valid frames from the 120-frame clip. The evaluator reserves the last five frames for future reference observations. All 15 numeric arrays were finite and exactly equal across both runs. The pelvis height fell from 0.800 m to 0.138 m in both PPO replays. The logs and NPZs are in `/tmp/holomotion-r1/continuation/replay-1/` and `/tmp/holomotion-r1/continuation/replay-2/`.

### PPO trial with the scripted reference

The standing probe, training preset, and evaluator share `26dof_standing_isaaclab.yaml` for joint offsets and actuator gains. After exporting `standing_reference` with the command above, reproduce the trial with:

```bash
CUDA_VISIBLE_DEVICES=0 "$Train_CONDA_PREFIX/bin/python" -m holomotion.src.training.train \
  --config-name=training/motion_tracking/r1_scripted_tracking_v0_1 \
  "train_hdf5_roots=[{root:$smoke_dir/standing_reference,ratio:1.0}]" \
  base_dir="$smoke_dir/runs" robot.asset.usd_cache_root="$smoke_dir/usd"

checkpoint=$(find "$smoke_dir/runs" -name model_95.pt -print -quit)
CUDA_VISIBLE_DEVICES=0 "$Train_CONDA_PREFIX/bin/python" -m holomotion.src.evaluation.eval_motion_tracking_single \
  --config-name=evaluation/r1_scripted_tracking_isaaclab \
  checkpoint="$checkpoint" motion_h5_path="$smoke_dir/standing_reference" \
  base_dir="$smoke_dir/eval" robot.asset.usd_cache_root="$smoke_dir/usd"
```

The 400-frame `r1_standing_elbow` clip passed the manifest, quaternion, and joint-order checks and loaded through the normal reference dataset in training. The trial used the R1 PPO recipe with seed 42, 192 environments, 96 updates, 32 steps per update, and two learning epochs. It used a single DataLoader process with timeout zero, initial policy noise of 0.15, and a 400-frame motion window. Joint position targets were centered on the scripted standing posture. The pelvis height was 0.742585 m. Both hip pitch, knee and ankle pitch angles were −0.25, 0.30 and −0.05 rad, and shoulder rolls were +0.15 and −0.15 rad. The implicit PD gains were 100 and 6 and the original URDF limits were applied. Evaluation reused these offsets and gains.

The evaluator returned 395 valid frames per checkpoint and used the single training clip with a fixed evaluation seed. The comparison uses the first time the pelvis inclination exceeds 45°, the mean world-frame body position error, and mean absolute elbow angle error from seconds 2 to 6. All three checkpoints fell. The final checkpoint reached 45° later and had lower mean body position error. Average elbow tracking error stayed above 0.09 rad on both sides.

| Checkpoint | First inclination above 45° | Mean body position error | Left/right elbow error |
| --- | ---: | ---: | ---: |
| `model_0` | 1.82 s | 0.731 m | 0.104 / 0.111 rad |
| `model_72` | 2.66 s | 0.635 m | 0.097 / 0.113 rad |
| `model_95` | 3.14 s | 0.580 m | 0.098 / 0.110 rad |

The exported HDF5, training and evaluation logs, and `replay-comparison.json` are in `/tmp/holomotion-r1/scripted-reference/trial.1PJug5/`.

The repository presets were checked against the recorded trial settings. The host reran the articulation probe, the standing export, and one PPO update through the new training preset. The standing export was byte-identical to the original HDF5 and manifest. Replaying the original `model_95` through the new evaluation preset reproduced all 16 NPZ entries exactly. Verification logs are in `/tmp/holomotion-r1/scripted-reference/presets.L6Dcgi/`.

## Definition of done for the port

The port is complete only when the pinned asset loads, the exact action mapping is validated, fixed ankle links behave correctly, the robot stands in simulation, a simple upper-body reference tracks, PPO saves/loads/replays, and all results are recorded as simulation evidence. Hardware validation is a later, explicitly approved milestone.

[urdf]: https://github.com/unitreerobotics/unitree_ros/blob/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/r1_description/R1.urdf
[specs]: https://www.unitree.com/mobile/R1/
[sdk]: https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/r1/low_level/r1_low_level_example.py
