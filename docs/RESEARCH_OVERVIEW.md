# Cross-Scale Single–Multi Policy Co-Training

## Scope and current decision

This repository is a fork of HoloMotion (`origin` = `SeeXB/HoloMotion`, `upstream` = `HorizonRobotics/HoloMotion`). The R1 EDU motion-tracking port is the basis for the static SoloCarry and CoCarry tasks on `cross-scale-cotraining`. The first carrying experiments use ground-truth observations and a common passive support box.

The research target is two independently optimized policies:

- `π_s`: one R1, trained with PPO and its own actor, critic, optimizer, rollout storage, reward, and checkpoint lineage.
- `π_m`: two R1s, trained with CTDE/MAPPO and its own decentralized actors, centralized critic, optimizer, rollout storage, team reward, and checkpoints.

The policies exchange filtered, object-centric experience through auxiliary behavior cloning after their independent on-policy updates.

## Static lifting implementation

- SoloCarry uses one R1 and PPO. CoCarry uses two R1s and MAPPO with a shared local actor and a centralized critic. Each task owns its policy parameters, critic, optimizers, rollout storage, and random streams.
- Both tasks use the same box geometry, mass, control frequency, reward criteria, and approach-to-lift goal. Success requires holding near the 6.5 cm target for 0.35 s with the box level and all hands supporting it. The measured wrist loads come from filtered wrist–box collisions. Palm positions are estimates derived from the wrist link poses.
- CBPC stores separate replay buffers for both tasks. A transition describes the box pose and velocity, approximate palm positions, support forces, phase, outcome, and GAE advantage. The transfer projects a source transition onto a nearby **target-task transition** with a comparable observed box response. The destination actor clones the action recorded in its own environment, weighted by source and target advantage. Transfer logs count accepted pairs and accepted pairs with contact in both tasks.
- The optional SuperMimic variant fits one-step rigid-box dynamics from real Isaac Lab transitions. It uses held-out position error to decide whether to reweight accepted target actions. Full-body dynamics, model-generated training rollouts, carrying while walking, and placement remain later work.

## Run the experiments

Load the existing training environment and use a fresh output directory for each run.

```bash
source train.env
carry() {
    "$Train_CONDA_PREFIX/bin/python" -m holomotion.scripts.train_box_carry --headless "$@"
}
carry --smoke --task both --num-envs 16 --seed 7
carry --experiment cbpc --task both --num-envs 32 --seed 0 \
    --updates 200 --eval-every 20 --output runs/carry/cbpc-s0
carry --evaluate --task both --num-envs 16 --eval-episodes 32 \
    --checkpoint runs/carry/cbpc-s0/checkpoint.pt
```

GPU training records the task and learner settings, seed, device, environment steps, elapsed time, losses, and transfer statistics in `metrics.jsonl`. Each run saves a `checkpoint.pt` containing both policy and optimizer states for its configured tasks. Standalone evaluation reloads the saved task settings and uses deterministic actions with dedicated reset seeds. Use `--eval-episodes` to set the number of evaluation episodes per task.

| Experiment | Arguments beyond the common training flags |
| --- | --- |
| B1 independent PPO and MAPPO | `--experiment b1 --task solo` and a separate `--experiment b1 --task co` |
| B2 solo to co | `--experiment b2 --task both` |
| B3 co to solo | `--experiment b3 --task both` |
| B4 joint schedule without exchange | `--experiment b4 --task both` |
| B5 frozen solo actor with coordination adapter | `--experiment b5 --task co --checkpoint <b1-solo>/checkpoint.pt` |
| CBPC | `--experiment cbpc --task both` |
| Omit solo to co | `--experiment no-solo-to-co --task both` |
| Omit co to solo | `--experiment no-co-to-solo --task both` |
| Omit transfer filter | `--experiment no-filter --task both` |
| Use environment-frame features | `--experiment no-object-centric --task both` |
| Exchange short raw box trajectories | `--experiment raw-trajectories --task both` |
| Enable one-step box dynamics | `--experiment cbpc-supermimic --task both` |
| Omit one-step box dynamics | `--experiment no-supermimic --task both`, equivalent to CBPC |

For a matched comparison, repeat with seeds 0–4 and the same per-task environment step budgets, evaluation settings, and hardware. Record one output directory per experiment and seed. Compare both success rates, object pose errors, drop and fall rates, contact fraction, first-bilateral-support delay between robots, and wall-clock time. Interpret support delay alongside contact fraction, since simultaneous lack of support gives zero delay. Aggregate final evaluations with the command below. It reports mean and sample standard deviation, and computes paired success-rate gains for matching seeds and budgets. Use `--baseline b4` to compare with joint training without exchange.

```bash
"$Train_CONDA_PREFIX/bin/python" -m holomotion.scripts.tools.report_box_carry \
    runs/carry/*/metrics.jsonl --baseline b1
```

## Verification

The scripted Isaac Lab lifting check on an RTX 5090 at seed 7 succeeded in 4 of 16 SoloCarry environments and 15 of 16 CoCarry environments. It used the same success criteria as policy evaluation. Short GPU runs exercised both PPO and MAPPO, directed and bidirectional exchange, the frozen adapter, the representation and filter variants, one-step SuperMimic reweighting, and checkpoint reload for evaluation.

In a one-seed matched comparison at 12,288 environment steps per task, CBPC and B4 each completed zero successful lifts out of eight SoloCarry and eight CoCarry evaluation episodes. An earlier 61,440-step development run reached 11 of 16 SoloCarry successes and 0 of 16 CoCarry successes. That run used earlier scene and reward settings. The matched short run establishes the comparison path, and the five-seed effectiveness experiment remains open.

The first R1 simulation uses HoloMotion's manager-based Isaac Lab environment and PPO. One RTX 5090 loaded the 26-joint R1, ran a 32-step rollout and PPO update on a synthetic reference, and reloaded the checkpoint for another update. Two evaluator runs produced identical playback data. A separate scripted simulation check maintained standing and tracked a bilateral elbow trajectory over eight seconds. Retargeted motion tracking and hardware checks remain open. [R1 porting plan and reproduction commands](R1_HOLOMOTION_PORTING_PLAN.md)

The original Unitree URDF and 44 meshes are included under `assets/robots/unitree/R1/26dof/`, with source revision and hashes in [the asset manifest](../assets/robots/unitree/R1/26dof/manifest.json). The model contains 14 fixed joints alongside the 26 actuated joints. The public R1 EDU specification lists 26 to 40 DOF depending on the optional hand configuration. [Unitree R1 specifications](https://www.unitree.com/mobile/R1/)
