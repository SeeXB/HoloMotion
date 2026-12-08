# HoloMotion Code Analysis for the R1 Port

## Repository and environment

`train.env` selects `$CONDA_BASE/envs/holomotion_train` as `Train_CONDA_PREFIX`. The checkout has an existing public upstream and a separate fork remote. The repository's target stack is Python 3.11, Isaac Sim 5.0 and Isaac Lab 2.2. The documented CUDA 12.8 override pins Torch 2.9.1, TorchVision 0.24.1 and TorchAudio 2.9.1. See the [environment setup](environment_setup.md) for the known Isaac Sim package metadata conflicts.

The host environment uses Python 3.11.18, Isaac Sim 5.0.0.0, Isaac Lab v2.2.0 (`46dff135f44683f031edf346e544fcfd8456b2bb`), PyTorch 2.9.1+cu128 and Warp 1.12.0. The editable Isaac Lab source is installed under `$Train_CONDA_PREFIX/src/IsaacLab-v2.2.0`. `pip check` still reports Isaac Sim package pins and missing dependencies outside the exercised training path. The recorded PPO run used GPU 0 and CPU affinity `16-31` after intermittent Python import failures without affinity on this host.

## Existing execution path

The existing motion-tracking training configuration composes `env: motion_tracking`, reference-motion commands, observations, rewards, terminations, a robot config, and PPO. `holomotion/src/env/motion_tracking.py:168` defines the Isaac Lab wrapper; its initialization builds a `ManagerBasedRLEnv`, and `step()` combines Isaac Lab `terminated` and `time_outs` into the project `dones` contract (`:506-514`). This wrapper is the reuse point for R1, rather than a second simulator loop.

`holomotion/src/env/isaaclab_components/isaaclab_scene.py:137-338` builds an `ArticulationCfg` from a robot config, resolves URDF variants, converts URDF to USD, installs initial joint state, and creates actuators. It currently assumes the configured asset and names are valid; R1 needs a separate robot config and validation before any G1 names are reused.

The G1 reference config (`holomotion/config/robot/unitree/G1/29dof/29dof_training_isaaclab.yaml`) is a 29-action contract with explicit DOF/body/group lists, motion metadata, default angles, and actuator parameters. Those lists feed motion command construction and evaluation metadata, so the R1 port replaces them as a coherent set in `holomotion/config/robot/unitree/R1/26dof/26dof_training_isaaclab.yaml`. The R1 order is derived from the pinned official URDF and contains 26 revolute joints, including waist roll/yaw and head pitch/yaw.

`holomotion/src/algo/algo_base.py:42-70` owns environment, storage, model, optimizer, and accelerator setup. Its learning loop (`:622-684`) collects an on-policy rollout, calls `update()`, logs, saves a checkpoint, and invokes a post-iteration hook. `holomotion/src/algo/ppo.py:59` supplies PPO; `holomotion/src/algo/algo_utils.py:277` supplies rollout storage. These are appropriate reuse points for single-agent R1 training. They do not provide a centralized multi-agent critic or MAPPO update.

The [SuperMimic implementation](../holomotion/src/algo/supermimic/) maintains a separate replay and world-model learner. `ReplayBuffer.sample_windows()` supplies contiguous windows for `ReferenceLearner.wm_update()`. `policy_update_microbatched()` in `imagination.py` starts from valid replay states and uses the task observation, reward, reference-frame and learned dynamics interfaces during actor updates. Its HoloMotion adaptation records [upstream provenance](../holomotion/src/algo/supermimic/upstream.json). The [reference-tracking backends](../holomotion/src/env/reference_tracking/) contain explicit G1 plant and torso assumptions. Reuse the replay-window and learner interfaces after defining R1 state, reset and observation contracts. Box contacts and two-robot state require new training data, prediction targets and validation against physics.

## Compatibility findings

| Area | Existing contract | R1 implication |
|---|---|---|
| Asset | URDF is converted to USD and cached per rank/env | Add R1 URDF+meshes, stable cache path, source revision, SHA-256, and conversion options. |
| Actuation | The Unitree actuator builder currently takes G1-specific motor curves. The scene also supports implicit PD. | Use implicit PD with R1 URDF effort and velocity limits for the first simulation and fit gains after observing the standing checks. |
| Observation | HoloMotion maps by joint name and the fused actor kernel assumes 29 joints | The R1 recipe selects the existing term-by-term observation path and passes its joint count into the Torch reference-kinematics entry point. R1 references use the URDF order. The G1 recipe keeps its default fused path. |
| Rewards/terminations | Motion-tracking reward/termination terms select named bodies/joints | Replace G1 contact/foot/torso names and validate every selector at startup. |
| Checkpoint | PPO saves actor/critic/optimizer state through its subclass implementation | Include robot asset signature, DOF/body ordering, config hash, seed, and environment version in R1 checkpoints. |
| Distributed training | Accelerate selects one CUDA device per process | Two GPUs are separate devices; do not assume pooled VRAM. Reserve a separate process/device for later world-model work only after profiling. |
| Multi-agent | No MAPPO/CTDE implementation found | Implement a new package with per-agent actor contract, centralized critic input schema, team rollout storage, and explicit parameter-sharing choice. |

## Required validation before training

1. Parse the vendored R1 URDF and assert the expected actuated-joint count, unique names, limits, parent/child graph, and fixed-joint inventory.
2. Convert URDF to USD. Compare the articulation and configuration joint sets, then check the permutation by name between USD and the reference data.
3. Instantiate one environment with one env and zero policy steps; validate tensor shapes, reset state, contact sensor names, and action limits.
4. Run a no-action/standing smoke test in simulation, then a short scripted upper-body pose test.
5. Run a short PPO checkpoint save/load and deterministic replay test.
6. Only after these pass, add reference-motion retargeting and tracking reward validation.

The static asset validator, Hydra composition, and a synthetic R1 clip read through the compact HDF5 loader and URDF FK passed. The host ran Isaac Sim 5.0 and Isaac Lab 2.2 on one of its two RTX 5090 GPUs. PhysX exposed 26 actuated joints and 27 rigid bodies after merging fixed links. The initial articulation check confirmed the joint and body sets, the actuator effort and velocity limits, and contact sensing on both wrist and ankle roll links. The motion-tracking entry point completed a 32-step rollout and PPO update. A new process loaded the checkpoint and completed another update.

The CUDA reference-kinematics and HDF5 wiring tests passed, including the G1 29-DOF numerical comparison and the new R1 26-DOF case. The wider timing suite hit an existing fixture error in `test_mpkpe_metrics_use_immediate_next_reference`. The committed baseline reproduced the missing `_motion_cache` attribute.

The G1 v2.0 training entry point also completed one 32-step rollout, one PPO update, and checkpoint creation on the same host. It exercised 29 joint actions, link observations, rough terrain, and source-adaptive sampling using a synthetic G1 clip and the 35 required meshes from HoloMotion Assets revision `795e5e1c1d3b6b15cc1cea9e7752742715724826`. The published G1 URDF matched the repository URDF byte for byte. The successful run used `robot.motion.dataloader.num_workers=0` with `robot.motion.dataloader.timeout=0` after a worker aborted during source-adaptive initialization. The worker abort also appeared with the same fixture on the unmodified `ecbbf2d` baseline, where the parent process continued through setup. The logs are `/tmp/holomotion-r1/g1-regression/g1-ppo.log` and `/tmp/holomotion-r1/continuation/g1-baseline.log`. [HoloMotion Assets](https://huggingface.co/datasets/HorizonRobotics/HoloMotion_assets/tree/795e5e1c1d3b6b15cc1cea9e7752742715724826/assets/robots/unitree/G1)
