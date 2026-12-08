# Cross-Scale Single–Multi Policy Co-Training

## Scope and current decision

This repository is a fork of HoloMotion (`origin` = `SeeXB/HoloMotion`, `upstream` = `HorizonRobotics/HoloMotion`). The first implementation milestone is a small, verifiable R1 EDU motion-tracking path. SoloCarry/CoCarry and cross-scale co-training come only after that path has passed simulation gates. This keeps the research claim separate from infrastructure that has not yet been implemented.

The research target is two independently optimized policies:

- `π_s`: one R1, trained with PPO and its own actor, critic, optimizer, rollout storage, reward, and checkpoint lineage.
- `π_m`: two R1s, trained with CTDE/MAPPO and its own decentralized actors, centralized critic, optimizer, rollout storage, team reward, and checkpoints.

The policies exchange filtered, object-centric experience after their independent updates. Experience exchange is an auxiliary behavior-cloning/target mechanism; it must never replace either policy's on-policy update.

## Proposed first research slice

1. **Environment:** Isaac Lab ground-truth state; one passive-support box; flat terrain; static cooperative lifting before locomotion.
2. **Single baseline:** PPO, one R1, box pose/contact/task-phase observations.
3. **Multi baseline:** MAPPO, two R1s, decentralized actor observations and a centralized critic input containing both robots plus box state.
4. **Experience packet:** normalized box pose/velocity, contact locations and forces, phase, success/failure labels, advantage/return, and executability metadata. Do not copy the joint action vector between scales.
5. **Transfer:** project each packet into the destination observation/action contract, filter by quality/relevance/transferability/executability, then apply advantage-weighted behavior cloning with a capped coefficient. Keep source and target provenance in every packet.
6. **Coordinator:** run single rollout → multi rollout → PPO update → MAPPO update → extract/filter both buffers → two auxiliary updates → joint evaluation. Log transfer acceptance and negative-transfer events.

The initial experiment matrix is B1 independent PPO+MAPPO, B2 single→multi, B3 multi→single, B4 joint scheduling without exchange, B5 frozen-single adapter, and CBPC bidirectional exchange. Use five seeds and report success, object pose errors, drops, falls, contact stability, synchronization error, samples, and wall-clock time.

## First milestone boundaries

- No real-robot command is part of development or validation.
- No vision or privileged-to-real observation conversion yet.
- No SuperMimic dependency in the first carrying baseline.
- No shared policy gradients between PPO and MAPPO.

## Evidence and open risks

The first R1 simulation uses HoloMotion's manager-based Isaac Lab environment and PPO. One RTX 5090 loaded the 26-joint R1, ran a 32-step rollout and PPO update on a synthetic reference, and reloaded the checkpoint for another update. Two evaluator runs produced identical playback data. A separate scripted simulation check maintained standing and tracked a bilateral elbow trajectory over eight seconds. Retargeted motion tracking and hardware checks remain open. [R1 porting plan and reproduction commands](R1_HOLOMOTION_PORTING_PLAN.md)

The original Unitree URDF and 44 meshes are included under `assets/robots/unitree/R1/26dof/`, with source revision and hashes in [the asset manifest](../assets/robots/unitree/R1/26dof/manifest.json). The model contains 14 fixed joints alongside the 26 actuated joints. The public R1 EDU specification lists 26 to 40 DOF depending on the optional hand configuration. [Unitree R1 specifications](https://www.unitree.com/mobile/R1/)
