"""WEAVE scene adapter for HoloMotion 1.5 training.py."""

import argparse
import json
import os
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.scripts.weave_hoi.inputs import DATA, DT, HASHES, PIN, PREVIEW
from holomotion.scripts.weave_hoi.lift.recovery import (
    CONTRACT,
    pack_replay,
    validate_resume,
)
from holomotion.scripts.weave_hoi.lift.reference import (
    LENGTH,
    NAME,
    ROBOT,
    WINDOW,
    Clip,
)
from holomotion.scripts.weave_hoi.lift.supermimic import (
    LiftLearner,
    LiftMDP,
    PreviewActor,
)
from holomotion.src.algo.supermimic import training
from holomotion.src.algo.supermimic.baseline_config import BASELINE_RECIPE_ARGS
from holomotion.src.algo.supermimic.buffer import FIELDS, ReplayBuffer
from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
    record_native_transition,
)
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def solo_stop(step, score, *, agents, joint):
    """Rank zero owns the complete-trajectory solo SR in paired runs."""
    if step != 10000 or (agents != 1 and not joint):
        return None
    if joint:
        # Both ranks finish evaluation before either takes another step.
        value = torch.tensor([score], dtype=torch.float64, device="cpu")
        torch.distributed.broadcast(value, src=0)
        score = value.item()
    if score < 0.80:
        return dict(
            reason="solo_sr_below_threshold",
            vector_steps=step,
            solo_sr=score,
            threshold=0.80,
        )
    return None


class LiftConfig(SuperMimicConfig):
    def supports_reference_learner(self):
        return self.physics_backend == "isaac_physx"

    def requires_physics_capture(self):
        # Only fixed-shape learner work is captured. Isaac owns scene resets.
        return False


def config(
    output, device, smoke=False, *, resume=None, max_vector_steps=30000
):
    if max_vector_steps < 10000 or max_vector_steps % 10000:
        raise ValueError("The lift budget must end on a 10k evaluation")
    manifest = DATA / next(
        key for key in HASHES if key.startswith("reference/train/")
    )
    base = build_parser().parse_args(
        [
            *BASELINE_RECIPE_ARGS,
            "--manifest",
            str(manifest),
            "--robot-urdf",
            str(ROBOT),
            "--output",
            str(output),
        ]
    )
    values = vars(base)
    values.update(
        physics_backend="isaac_physx",
        actuator_model="implicit_pd",
        actor_input="supermimic",
        device=device,
        resume=resume,
        seed=1729,
        max_vector_steps=max_vector_steps,
        checkpoint_steps=2000,
        evaluate_steps=10000,
        pi_microbatch=4096,
        eval_continue_after_failure=False,
        compile=True,
        capture_graph=False,
        training_cuda_graph=True,
        deterministic=False,
        policy_snapshot_active_minutes=0,
        release_phase_cache=False,
    )
    if smoke:
        # Keep full batches and horizon for the first actor update.
        values.update(
            warmup_steps=WINDOW,
            world_only_updates=1,
            max_vector_steps=WINDOW + 6,
            log_steps=1,
            evaluate_steps=WINDOW + 6,
        )
    return LiftConfig.from_mapping(values)


class Scene:
    def __init__(self, args, physics, mdp):
        from holomotion.scripts.weave_hoi.lift.physics_rewards import (
            PhysicalRewards,
        )

        self.physics, self.task = physics, mdp
        self.rewards = PhysicalRewards(physics, mdp.rewards)
        self.N, self.f = physics.n, physics.frame
        self.ep_step = self.f.int().clone()
        self.lost = self.f.new_zeros(self.N, mdp.n)
        self.a_prev = torch.zeros(self.N, 41 * mdp.n, device=args.device)
        self.xi = self.a_prev[:, :0]
        self.returns = self.a_prev.new_zeros(self.N)
        # Maintain sampling weights over one-second bins.
        self.bin_start = torch.arange(0, LENGTH - 1, 50, device=args.device)
        self.bin_G = self.returns.new_zeros(len(self.bin_start))
        self.bin_w_avg = torch.full_like(self.bin_G, 1 / len(self.bin_start))
        self.reset_sampler = OfficialReturnSampler(
            ReturnSamplerConfig(gamma=args.gamma),
            len(self.bin_start),
            LENGTH,
            self.N,
            mdp.max_step_reward,
            device=args.device,
            frame_to_bin=torch.arange(LENGTH, device=args.device) // 50,
        )
        self.exchange = None
        self.control_stats = {}
        self.reset(physics.ids)

    def reset(self, ids):
        if not len(ids):
            return
        start = self.bin_start[
            torch.multinomial(
                self.reset_sampler.weights, len(ids), replacement=True
            )
        ]
        span = (LENGTH - 1 - start).clamp_max(50)
        frame = start + (torch.rand(len(ids), device=ids.device) * span).long()
        self.physics.reset(ids, frame)
        self.ep_step[ids] = 0
        self.a_prev[ids] = 0
        self.returns[ids] = 0
        self.lost[ids] = 0
        self.s = self.physics.state()

    def pack(self):
        return torch.cat((self.s, self.lost, self.f[:, None]), -1)

    def state(self):
        return self.task.unpack_state(self.pack())

    def actuate(self, a):
        targets = self.task.drive(a.reshape(self.N, self.task.n, 41))
        return self.physics.step_targets(self.task.c.expand(targets))

    def step(self, action):
        transition = dict(
            s=self.pack(),
            a=action,
            a_prev=self.a_prev.clone(),
            xi=self.xi,
            f=self.f.clone(),
            ep_step=self.ep_step.clone(),
        )
        self.s = self.actuate(action)
        if not torch.isfinite(self.s).all():
            raise FloatingPointError("Nonfinite WEAVE physics state")
        terms = self.rewards(
            self.s,
            self.f,
            action.view(self.N, -1, 41),
            self.a_prev.view(self.N, -1, 41),
        )
        r = (terms * self.task.rewards.weights).sum(-1) * DT
        flags, self.lost = self.task.failed(self.s, self.f, self.lost)
        term = flags.any(-1)
        done = term | (self.f >= LENGTH - 1)
        self.ep_step += 1
        self.returns += r
        self.a_prev.copy_(action)
        raw = action.view(self.N, -1, 41)
        target = self.task.drive(raw)
        c = self.task.c
        self.control_stats = dict(
            raw_rms=raw.square().mean().sqrt(),
            outside_travel=((target < c.lower) | (target > c.upper))
            .float()
            .mean(),
            raw_rate_l2=(action - transition["a_prev"]).square().sum(-1).mean()
            / self.task.n,
        )
        transition.update(
            s1=self.pack(),
            r=r,
            term=term,
            done=done,
            ep_len=self.ep_step[done],
            ep_ret_norm=self.returns[done]
            / (self.task.max_step_reward * self.ep_step[done]),
        )
        record_native_transition(
            self.reset_sampler, transition, self.task, LENGTH
        )
        self.reset(self.physics.ids[done])
        if self.exchange is not None:
            self.exchange.observe(transition)
        return transition

    def status_summary(self, **kwargs):
        return dict(
            backend="isaac_physx",
            motion=NAME,
            control={
                key: float(val) for key, val in self.control_stats.items()
            },
            agents=self.task.n,
            exchange=self.exchange.summary() if self.exchange else None,
        )


def replay(args, mdp):
    d = mdp.width + mdp.n + 1
    fields = {
        **FIELDS,
        **{
            key: (size, torch.float32)
            for key, size in dict(
                s=d, s1=d, a=41 * mdp.n, a_prev=41 * mdp.n, xi=0
            ).items()
        },
    }
    return ReplayBuffer(
        args.buffer_steps,
        args.num_envs,
        args.device,
        fields=fields,
        host_states=args.training_cuda_graph and mdp.n == 2,
    )


def rolling_checkpoint(path, bundle, *, replay_dir=None):
    """Keep every optimizer snapshot and one atomic native recovery file."""
    pending = path.with_suffix(".pt.tmp")
    if path.stem == "checkpoint_initial":
        torch.save(bundle, pending)
        pending.replace(path)
        return
    # Keep the atomic rename on the replay filesystem even when the
    # optimizer snapshots and replay use separate devices.
    folder = replay_dir if replay_dir is not None else path.parent
    recovery = folder / "checkpoint_recovery.pt"
    temp = recovery.with_suffix(".pt.tmp")
    torch.save(dict(bundle, replay=pack_replay(bundle["replay"])), temp)
    temp.replace(recovery)
    if path.stem == "checkpoint_final":
        recovery.replace(folder / path.name)
        if replay_dir is None:
            return
    snapshot = {k: v for k, v in bundle.items() if k != "replay"}
    snapshot.update(
        format="weave_lift_optimizer_snapshot_v1",
        scope="Models, normalizers, optimizers and schedule without replay",
        resume_semantics="Use the latest full checkpoint to restore replay.",
    )
    torch.save(snapshot, pending)
    pending.replace(path)


def storage_options(parser):
    parser.add_argument("--max-vector-steps", type=int, default=30000)
    parser.add_argument(
        "--replay-dir",
        type=Path,
        help="Rolling replay folder. Keep optimizer snapshots in --output.",
    )


def check_storage(opts, parser):
    if opts.smoke and opts.max_vector_steps != 30000:
        parser.error("Smoke mode sets its own training budget")
    if opts.replay_dir is not None:
        if not opts.rolling_replay or opts.replay_staging:
            parser.error("--replay-dir needs --rolling-replay without staging")
        if opts.replay_dir.resolve() == opts.output.resolve():
            parser.error("Choose a separate directory for --replay-dir")
        if not opts.print_config:
            opts.replay_dir.mkdir(parents=True, exist_ok=False)


class Lift:
    learner_type = LiftLearner
    mdp_type = LiftMDP

    def validate_resume(self, bundle, spec):
        result = validate_resume(bundle, spec)
        if self.joint:
            self.exchange.load_state_dict(bundle["contact_transfer"])
        return result

    def __init__(
        self,
        agents,
        joint,
        rolling_replay=False,
        replay_staging=None,
        *,
        replay_dir=None,
    ):
        self.agents, self.joint = agents, joint
        self.checkpoint_writer = rolling_checkpoint if rolling_replay else None
        self.replay_staging = replay_staging
        self.replay_dir = replay_dir
        if replay_dir is not None:
            if not rolling_replay or replay_staging is not None:
                raise ValueError(
                    "Separate replay storage needs unstaged rolling saves"
                )
            self.checkpoint_writer = partial(
                rolling_checkpoint, replay_dir=replay_dir.resolve()
            )
        if replay_staging is not None:
            from holomotion.scripts.weave_hoi.lift.paired.storage import (
                staged_checkpoint,
            )

            if not rolling_replay or not replay_staging.is_dir():
                raise ValueError(
                    "Replay staging needs rolling storage and a directory"
                )
            self.checkpoint_writer = partial(
                staged_checkpoint, staging=replay_staging.resolve()
            )

    @staticmethod
    def sources(repository):
        here = Path(__file__).resolve().parent
        return [
            *here.glob("*.py"),
            CONTRACT,
            here.parent / "inputs.py",
            here.parent / "SHA256SUMS",
            repository / "holomotion/scripts/training/train_holomotion_1_5.py",
            repository / "thirdparties/hoi/Weave/configs/track/train.yaml",
        ]

    def prepare(self, args, reproducibility, hashes):
        import warp

        from holomotion.scripts.weave_hoi.lift.scene import Physics

        clip = Clip(self.agents, args.device)
        scene = Physics(clip, args.device, args.output / "usd")
        default = scene.robots[0].data.default_joint_pos[0, clip.active]
        mdp = self.mdp_type(clip, default)
        env = Scene(args, scene, mdp)
        buffer = replay(args, mdp)
        if self.joint:
            from holomotion.scripts.weave_hoi.lift.transfer import (
                RECIPE,
                Transfer,
            )

            self.exchange = env.exchange = mdp.exchange = Transfer(clip)
            writer = self.checkpoint_writer

            def with_exchange(path, bundle):
                bundle = dict(
                    bundle, contact_transfer=self.exchange.state_dict()
                )
                if writer is not None:
                    writer(path, bundle)
                else:
                    tmp = path.with_suffix(".pt.tmp")
                    torch.save(bundle, tmp)
                    tmp.replace(path)

            self.checkpoint_writer = with_exchange
        spec = dict(
            task="weave_lift",
            execution=dict(
                compiled="critic training",
                cuda_graphs=[
                    "world loss",
                    "imagination",
                    "reward",
                    "imagination backward",
                    "reward backward",
                ],
                replay_state_storage=str(buffer.data["s1"].device),
                physical_capture=False,
            ),
            rolling_replay=writer is not None
            if self.joint
            else self.checkpoint_writer is not None,
            backend="torch",
            arguments=json.loads(json.dumps(asdict(args), default=str)),
            input_sha256={
                str(args.robot_urdf): fingerprint(args.robot_urdf),
                str(args.manifest): HASHES[
                    str(args.manifest.relative_to(DATA.resolve()))
                ],
            },
            actor_observation_dim=mdp.obs_dim,
            actor_preview=dict(
                frames=PREVIEW[0],
                gain=PreviewActor.gain,
                excluded=list(PreviewActor.excluded),
            ),
            goal_dim=mdp.goal_dim,
            physics=dict(
                backend=args.physics_backend,
                control_dt=DT,
                substeps=4,
                agents=mdp.n,
                joint=self.joint,
            ),
            generated_model_sha256={
                p.name: fingerprint(p)
                for p in sorted((args.output / "usd").rglob("*.usd"))
            },
            runtime=dict(
                torch=str(torch.__version__),
                torch_cuda=torch.version.cuda,
                mujoco=None,
                mujoco_warp=None,
                warp=warp.__version__,
            ),
            source_sha256=hashes,
            reproducibility=reproducibility,
            reference=clip.diagnostics,
            weave_sha=PIN,
            joint=self.joint,
            reset_sampling=env.reset_sampler.summary(),
            control_scale=mdp.drive.scale.tolist(),
            control_offset=default.tolist(),
        )
        if self.joint:
            spec["contact_transfer"] = dict(RECIPE)
        if self.replay_staging is not None:
            spec["replay_staging"] = str(self.replay_staging.resolve())
        if self.replay_dir is not None:
            spec["replay_dir"] = str(self.replay_dir.resolve())
        return dict(
            motion=mdp, mdp=mdp, env=env, buffer=buffer, specification=spec
        )

    @staticmethod
    @torch.no_grad()
    def diagnostics(learner, *, seed, horizon):
        buf = learner.buffer
        if buf.size < horizon:
            return dict(available=False)
        gen = torch.Generator(device=buf.device).manual_seed(seed)
        w = buf.sample_windows(256, horizon, generator=gen)
        pred = learner._wm_rollout(w["s"], w["a"], w["xi"])[0]
        err = (pred[..., :3] - w["s1"][..., :3]).norm(dim=-1) * 100
        mask = w["mask"]
        return dict(
            available=True,
            valid=mask.sum(0).int().tolist(),
            box_cm=((err * mask).sum(0) / mask.sum(0).clamp_min(1)).tolist(),
        )

    @staticmethod
    @torch.no_grad()
    def evaluate(env, learner, step):
        from holomotion.scripts.weave_hoi.lift.evaluation import evaluate

        learner.pi.begin_rollout()
        env.a_prev.zero_()

        def act(s):
            env.s = s
            obs = env.task.obs(env.state(), env.a_prev, env.xi, env.f)
            action = learner.pi.rollout_action(
                obs, env.task.goal(env.f, learner.K)
            )
            env.a_prev.copy_(action)
            return env.actuate(action)

        result = evaluate(
            env.physics,
            env,
            learner.args.output / "evaluation",
            step,
            policy_step=act,
        )
        decision = solo_stop(
            step,
            result["sr"],
            agents=env.task.n,
            joint=env.exchange is not None,
        )
        if decision is not None:
            result["early_stop"] = decision
            atomic_json(learner.args.output / "stop.json", decision)
        learner.pi.begin_rollout()
        env.reset_sampler.mark_physical_restart()
        learner.buffer.break_after[
            (learner.buffer.ptr - 1) % learner.buffer.T
        ].fill_(True)
        if env.exchange is not None:
            env.exchange.reset()
        env.reset(env.physics.ids)
        return result


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["solo", "co"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--resume", type=Path, help="Full task checkpoint with replay"
    )
    parser.add_argument(
        "--joint",
        type=Path,
        help="Shared Gloo rendezvous file, only for the two joint workers",
    )
    parser.add_argument(
        "--rolling-replay",
        action="store_true",
        help="Keep the newest full replay and all model/optimizer checkpoints",
    )
    parser.add_argument(
        "--replay-staging",
        type=Path,
        help="Temporary volume for the second copy during rolling saves",
    )
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    storage_options(parser)
    opts = parser.parse_args(argv)
    if opts.smoke and opts.resume:
        parser.error("Smoke runs use a fresh abbreviated schedule")
    cfg = config(
        opts.output,
        opts.device,
        opts.smoke,
        resume=opts.resume,
        max_vector_steps=opts.max_vector_steps,
    )
    check_storage(opts, parser)
    agents = 1 if opts.task == "solo" else 2
    if opts.replay_staging and (
        not opts.rolling_replay or not opts.replay_staging.is_dir()
    ):
        parser.error("--replay-staging needs --rolling-replay and a directory")
    if opts.print_config:
        print(
            json.dumps(
                dict(
                    motion=NAME,
                    agents=agents,
                    joint=bool(opts.joint),
                    rolling_replay=opts.rolling_replay,
                    replay_staging=opts.replay_staging,
                    replay_dir=opts.replay_dir,
                    config=asdict(cfg),
                ),
                default=str,
                indent=2,
            )
        )
        return
    if os.environ.get("HOLOMOTION_XMIMIC_JAX") == "1":
        raise ValueError(
            "For WEAVE ReferenceLearner, unset HOLOMOTION_XMIMIC_JAX."
        )
    from holomotion.scripts.weave_hoi.lift.proxy import connect
    from holomotion.scripts.weave_hoi.lift.scene import launch

    cfg.output.mkdir(exist_ok=True, parents=True)
    app = launch(cfg.device)
    try:
        if opts.joint:
            opts.joint.parent.mkdir(exist_ok=True, parents=True)
            connect(opts.joint, agents)
        task = Lift(
            agents,
            bool(opts.joint),
            opts.rolling_replay,
            opts.replay_staging,
            replay_dir=opts.replay_dir,
        )
        report = training.run(cfg, task=task)
        atomic_json(cfg.output / "summary.json", report)
        print("Completed", report["clock"], flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        from isaaclab.sim import SimulationContext

        # Unsubscribe Isaac Lab's STOP handler before closing the USD stage.
        # Its render-until-play loop cannot resume in a headless worker.
        sim = SimulationContext.instance()
        if sim is not None:
            sim.clear_all_callbacks()
            SimulationContext.clear_instance()
        app.close(wait_for_replicator=False)
