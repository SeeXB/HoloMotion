"""Independent rollout/update loops, cross-scale replay and evaluation."""

import json
from dataclasses import asdict
from time import perf_counter

import torch

from holomotion.src.algo.cross_scale.exchange import (
    EXPERIMENTS,
    ExperienceBuffer,
    describe_transition,
    project_experience,
)
from holomotion.src.algo.cross_scale.learner import CarryLearner, LearnerConfig
from holomotion.src.env.box_carrying.env import step_populations


def _report(stream, kind, **data):
    line = json.dumps({"kind": kind, **data}, allow_nan=False)
    if stream:
        print(line, file=stream, flush=True)
    print(line, flush=True)


def _reset_done(task, step):
    outcome = step.outcome
    done = outcome.terminated | outcome.truncated
    ids = done.nonzero(as_tuple=True)[0]
    task.reset(ids)
    return task.observe() if ids.numel() else step.observation


@torch.inference_mode()
def evaluate(sim, tasks, learners, episodes):
    """Evaluate deterministic actors on reproducible, separate reset draws."""
    states = [task.generator.get_state() for task in tasks]
    try:
        for task in tasks:
            task.generator.manual_seed(task.cfg.seed + 100_000)
            task.reset()
        obs = [task.observe() for task in tasks]
        envs = tasks[0].cfg.num_envs
        device = tasks[0].device
        # Count exactly the requested number of episodes across env slots.
        quotas = (
            torch.arange(envs, device=device) < episodes % envs
        ).long() + episodes // envs
        counts = [torch.zeros_like(quotas) for _ in tasks]
        score_fields = (
            "success",
            "drop",
            "fall",
            "reward",
            "box_position_error_m",
            "box_tilt_rad",
            "contact_fraction",
            "support_imbalance",
            "lift_m",
            "coordination_lag_seconds",
        )
        totals = [torch.zeros(len(score_fields), device=device) for _ in tasks]
        lengths = [torch.zeros_like(quotas) for _ in tasks]
        episode_totals = [
            torch.zeros(envs, len(score_fields) - 3, device=device)
            for _ in tasks
        ]
        max_steps = max(
            round(task.cfg.episode_seconds / task.cfg.control_dt)
            for task in tasks
        )
        for _ in range(max_steps * int(quotas.max().item())):
            actions = [
                learner.actor(o.actor).tanh()
                for learner, o in zip(learners, obs, strict=True)
            ]
            for idx, step in enumerate(step_populations(sim, tasks, actions)):
                outcome = step.outcome
                done = outcome.terminated | outcome.truncated
                counted = done & (counts[idx] < quotas)
                counts[idx] += counted
                lengths[idx] += 1
                current = episode_totals[idx]
                current += torch.stack(
                    (
                        outcome.reward,
                        *(step.metrics[k] for k in score_fields[4:]),
                    ),
                    dim=-1,
                )
                terminal = torch.stack(
                    (outcome.success, outcome.drop, outcome.fall), dim=-1
                )
                totals[idx][:3] += (terminal * counted[:, None]).sum(dim=0)
                totals[idx][3:] += (
                    current * counted[:, None] / lengths[idx][:, None]
                ).sum(dim=0)
                current[done] = 0
                lengths[idx][done] = 0
                obs[idx] = _reset_done(tasks[idx], step)
            if all(torch.equal(count, quotas) for count in counts):
                break
        if any(not torch.equal(count, quotas) for count in counts):
            raise RuntimeError("Evaluation did not complete its episode quota")
        return {
            task.label: dict(
                zip(score_fields, (total / episodes).tolist(), strict=True)
            )
            for task, total in zip(tasks, totals, strict=True)
        }
    finally:
        for task, state in zip(tasks, states, strict=True):
            task.generator.set_state(state)
            task.reset()


def _initial_history(observations):
    return [o.raw_context.unsqueeze(1).expand(-1, 3, -1) for o in observations]


def _training_settings(args):
    return {
        "updates": args.updates,
        "transfer_weight": args.transfer_weight,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "source_checkpoint": str(args.checkpoint) if args.checkpoint else None,
    }


def _save(path, tasks, learners, args, cfg, models):
    checkpoint = {
        "experiment": args.experiment,
        "seed": args.seed,
        "updates": args.updates,
        "training_config": _training_settings(args),
        "learner_config": asdict(cfg),
        "world_models": {
            label: {
                "model": model.state_dict(),
                "optimizer": model.optimizer.state_dict(),
            }
            for label, model in models.items()
        },
        "tasks": {
            task.label: {
                "config": asdict(task.cfg),
                "dof_names": task.dof_names,
                **learner.state_dict(),
            }
            for task, learner in zip(tasks, learners, strict=True)
        },
    }
    torch.save(checkpoint, path)


def run(sim, tasks, args, checkpoint):
    experiment = EXPERIMENTS[args.experiment]
    cfg = LearnerConfig(
        horizon=args.horizon, epochs=args.epochs, batches=args.batches
    )
    solo_weights = None
    if experiment.frozen_solo:
        if args.evaluate:
            solo_weights = {
                k.removeprefix("base."): v
                for k, v in checkpoint["tasks"]["CoCarry"]["actor"].items()
                if k.startswith("base.")
            }
        else:
            source = checkpoint["tasks"]["SoloCarry"]
            if tasks[0].dof_names != source["dof_names"]:
                raise ValueError(
                    "The frozen SoloCarry actor uses another joint order"
                )
            solo_weights = source["actor"]
    obs = [task.observe() for task in tasks]
    learners = [
        CarryLearner(task, o, cfg, solo_weights=solo_weights)
        for task, o in zip(tasks, obs, strict=True)
    ]
    if args.evaluate:
        for task, learner in zip(tasks, learners, strict=True):
            saved = checkpoint["tasks"][task.label]
            if task.dof_names != saved["dof_names"]:
                raise ValueError(
                    f"{task.label} joint order differs from the checkpoint"
                )
            learner.actor.load_state_dict(saved["actor"])
        _report(
            None,
            "evaluation",
            episodes=args.eval_episodes,
            tasks=evaluate(sim, tasks, learners, args.eval_episodes),
        )
        print("R1_CARRY_EVAL_OK", flush=True)
        return

    replay = (
        {task.label: ExperienceBuffer() for task in tasks}
        if experiment.directions
        else {}
    )
    models = {}
    if experiment.world_model:
        from holomotion.src.algo.cross_scale.dynamics import BoxDynamics

        models = {
            task.label: BoxDynamics(
                o.actor.shape[-1],
                task.action_dim,
                task.cfg.num_agents,
                task.device,
            )
            for task, o in zip(tasks, obs, strict=True)
        }
    history = (
        _initial_history(obs) if experiment.representation == "raw" else None
    )
    by_label = {
        task.label: learner
        for task, learner in zip(tasks, learners, strict=True)
    }
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        _report(
            stream,
            "config",
            experiment=args.experiment,
            seed=args.seed,
            device=str(tasks[0].device),
            gpu=torch.cuda.get_device_name(tasks[0].device)
            if tasks[0].device.type == "cuda"
            else None,
            learner=asdict(cfg),
            training=_training_settings(args),
            transfer=asdict(experiment),
            tasks={task.label: asdict(task.cfg) for task in tasks},
        )
        start = perf_counter()
        for update in range(1, args.updates + 1):
            chunks = [[] for _ in tasks]
            for _ in range(cfg.horizon):
                samples = [
                    learner.sample(o)
                    for learner, o in zip(learners, obs, strict=True)
                ]
                actions = [sample.actions.tanh() for sample in samples]
                steps = step_populations(sim, tasks, actions)
                for idx, (task, learner) in enumerate(
                    zip(tasks, learners, strict=True)
                ):
                    step = steps[idx]
                    learner.record(obs[idx], samples[idx], step)
                    if replay:
                        chunks[idx].append(
                            describe_transition(
                                obs[idx],
                                step,
                                actions[idx],
                                experiment.representation,
                                raw_history=history[idx]
                                if history is not None
                                else None,
                            )
                        )
                    obs[idx] = _reset_done(task, step)
                    if history is not None:
                        state = obs[idx].raw_context[:, None]
                        continued = torch.cat(
                            (history[idx][:, 1:], state), dim=1
                        )
                        done = step.outcome.terminated | step.outcome.truncated
                        history[idx] = torch.where(
                            done[:, None, None], state, continued
                        )

            results = {}
            for task, learner, o, recent in zip(
                tasks, learners, obs, chunks, strict=True
            ):
                advantage, stats = learner.update(o)
                results[task.label] = {
                    **stats,
                    "environment_steps": update
                    * cfg.horizon
                    * task.cfg.num_envs,
                }
                if replay:
                    replay[task.label].extend(recent, advantage)
            prediction_metrics = {
                label: model.learn(replay[label].data, tasks[0].cfg.num_envs)
                for label, model in models.items()
            }
            transfers = {}
            for source, target in experiment.directions:
                batch, stats = project_experience(
                    replay[source].data,
                    replay[target].data,
                    filtered=experiment.filter_experience,
                )
                if batch is not None:
                    metrics = prediction_metrics.get(target, {})
                    if metrics.get(
                        "position_mae_m", float("inf")
                    ) < metrics.get("persistence_mae_m", 0.0):
                        models[target].reweight(replay[target].data, batch)
                        stats["world_model_reweighted"] = True
                    stats["bc_loss"] = by_label[target].imitate(
                        batch, args.transfer_weight
                    )
                transfers[f"{source}->{target}"] = stats
            _report(
                stream,
                "update",
                iteration=update,
                tasks=results,
                transfer=transfers,
                prediction=prediction_metrics,
                elapsed_seconds=perf_counter() - start,
            )
            if args.eval_every and (
                update % args.eval_every == 0 or update == args.updates
            ):
                scores = evaluate(sim, tasks, learners, args.eval_episodes)
                _report(
                    stream,
                    "evaluation",
                    iteration=update,
                    episodes=args.eval_episodes,
                    tasks=scores,
                    elapsed_seconds=perf_counter() - start,
                )
                obs = [task.observe() for task in tasks]
                if history is not None:
                    history = _initial_history(obs)
        _save(
            args.output / "checkpoint.pt",
            tasks,
            learners,
            args,
            cfg,
            models,
        )
    print("R1_CARRY_TRAIN_OK", flush=True)
