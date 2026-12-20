"""WEAVE co-lift adapter for the native HoloMotion training loop."""

from pathlib import Path

import torch
from torch.nn import functional as F

from holomotion.scripts.weave_hoi.lift.dynamics import rows
from holomotion.scripts.weave_hoi.lift.native import Lift
from holomotion.scripts.weave_hoi.lift.paired.grounded import (
    RECIPE as SUPPORT_RECIPE,
    ApproachSampler,
    SupportTracking,
)
from holomotion.scripts.weave_hoi.lift.paired.world import (
    PairedWorld,
    load_signal,
)
from holomotion.scripts.weave_hoi.lift.supermimic import (
    LiftLearner,
    LiftMDP,
    PreviewActor,
)
from holomotion.scripts.weave_hoi.lift.task import matrix
from holomotion.src.algo.supermimic.learner import ReferenceLearner
from holomotion.src.algo.supermimic.reproducibility import isolated_rng
from holomotion.src.env.reference_tracking.rotations import so3_log

ARCHITECTURE = "two_g1_one_box_v1"
SHARED_ARCHITECTURE = "shared_g1_symmetric_box_v1"
GRASP_ARCHITECTURE = "shared_g1_grasp_v2"
ACTOR_FRAME = "facing_yaw_v1"


class FacingMDP(LiftMDP):
    """Express opposite G1s in the same axes before shared normalization."""

    shared_world = False
    grasp_dynamics = False
    grounded_grasp = False
    wrist_pitch_preview = False
    wrist_yaw_preview = False

    def preview_exclusions(self):
        return tuple(
            name
            for name in PreviewActor.exclusions(self)
            if not (self.wrist_yaw_preview and name == "_wrist_yaw_")
        )

    def configure_preview(self, actor):
        """Set both yaw gains before any actor call or graph capture."""
        if not self.wrist_yaw_preview:
            return
        indices = [
            i
            for i, j in enumerate(self.c.active)
            if self.c.joints[j].endswith("_wrist_yaw_joint")
        ]
        if len(indices) != 2:
            raise ValueError("Expected two G1 wrist yaw actuators")
        actor.excluded = self.preview_exclusions()
        actor.gain_per_rad[indices] = actor.gain / self.drive.scale[indices]

    def __init__(self, clip, default):
        super().__init__(clip, default)
        if self.n != 2:
            raise ValueError("Facing observations require two G1s")
        # D = diag(1, 1, 1) for A and diag(-1, -1, 1) for B. Transform
        # world vectors by D. The body basis follows the robot (D R);
        # relabel both ends of the symmetric box as well (D R D).
        d = torch.stack((clip.sign, clip.sign, torch.ones_like(clip.sign)), -1)
        body = d[:, :, None].expand(-1, -1, 3)
        box = body * d[:, None, :]

        def ones(n):
            return d.new_ones(self.n, n)

        def pose(rotation):
            return torch.cat((d, rotation.flatten(1), d, d), -1)

        # Task.observe(raw_action=True) packs box pose, phase, root pose,
        # q/qd, points, feet, finger forces, previous action and role.
        self.axes = torch.cat(
            (
                pose(box),
                ones(1),
                pose(body),
                ones(2 * 53),
                d.repeat(1, 16),
                ones(8 + 12 + 41 + 1),
            ),
            -1,
        ).flatten()
        if self.axes.numel() != self.obs_dim:
            raise ValueError("Unexpected raw lift observation layout")
        # Future box orientation is wxyz. Conjugating by D only rotates
        # its vector part. Joint commands and contact labels stay local.
        goal_axes = torch.cat((ones(41), d, ones(1), d, ones(2)), -1)
        self.goals = self.goals * goal_axes.repeat(1, 4).flatten()

    def obs(self, state, previous, xi, f):
        result = super().obs(state, previous, xi, f) * self.axes
        if not self.grasp_dynamics:
            return result
        # Each G1's final 54 channels are 12 contact forces, the last 41
        # actions and the role. WEAVE scoring keeps its own saturation.
        obs = result.unflatten(-1, (self.n, -1))
        force = load_signal(rows(state[0])[..., -12:])
        return torch.cat((obs[..., :-54], force, obs[..., -42:]), -1).flatten(
            -2
        )


class PairedLearner(LiftLearner):
    def _build_models(self, args, mdp):
        if (
            args.wm_prediction != "velocity_integrator"
            or args.wm_normalization != "online"
        ):
            raise ValueError(
                "Paired lift requires online velocity integration"
            )
        # Keep the actor, critic, exchange and subsequent RNG draws identical
        # to the baseline. Replace dynamics before optimizer setup.
        with isolated_rng(self.dev):
            world = PairedWorld(
                mdp,
                mdp.pelvis_com,
                shared=mdp.shared_world,
                grasp=mdp.grasp_dynamics,
            )
        super()._build_models(args, mdp)
        mdp.configure_preview(self.pi)
        self.wm = world.to(self.dev)
        if mdp.grounded_grasp:
            self.actor_regularizer = SupportTracking(
                mdp.c, self.actor_regularizer
            )

    def _configure_training(self, args, mdp):
        ReferenceLearner._configure_training(self, args, mdp)
        floor = self.ERR_FLOOR
        body = torch.cat(
            (floor[:12], floor[12].expand(53), floor[-1].expand(53))
        )
        self.ERR_FLOOR = torch.cat((body, body, floor[:12]))

    def _wm_err(self, prediction, s1, mask):
        # Both pelvis rotations already have an SO(3) error in the core
        # loss. The remaining auxiliary labels are feet and finger forces.
        loss, last = ReferenceLearner._wm_err(self, prediction, s1, mask)
        r = rows(prediction[0])
        t = rows(s1[..., : self.mdp.width])
        labels = torch.cat(
            (
                (t[..., -12:] > 1).float(),
                t[..., 169:171],
                (t[..., 171:173] == 0).float(),
            ),
            -1,
        )
        aux = F.binary_cross_entropy_with_logits(
            prediction[3], labels, reduction="none"
        ).mean(-1)
        aux += (r[..., 167:169] - t[..., 167:169]).square().mean(-1)
        if self.wm.grasp:
            error = load_signal(r[..., -12:]) - load_signal(t[..., -12:])
        else:
            error = (r[..., -12:] - t[..., -12:].clamp(0, 5)) / 5
        aux += error.square().mean(-1)
        return loss + (aux.mean(-1) * mask).mean(), last


class PairedLift(Lift):
    learner_type = PairedLearner
    mdp_type = FacingMDP

    def __init__(
        self,
        *,
        joint=False,
        rolling_replay=False,
        replay_staging=None,
        replay_dir=None,
        shared_world=False,
        wrist_pitch_preview=False,
        wrist_yaw_preview=False,
        grasp_dynamics=False,
        grounded_grasp=False,
    ):
        super().__init__(
            2, joint, rolling_replay, replay_staging, replay_dir=replay_dir
        )
        self.shared_world = shared_world
        self.grounded_grasp = grounded_grasp
        self.grasp_dynamics = grasp_dynamics
        if grasp_dynamics and not shared_world:
            raise ValueError("Grasp dynamics require --shared-world")
        self.wrist_pitch_preview = wrist_pitch_preview
        self.wrist_yaw_preview = wrist_yaw_preview
        self.architecture = (
            SHARED_ARCHITECTURE if shared_world else ARCHITECTURE
        )
        if grasp_dynamics:
            self.architecture = GRASP_ARCHITECTURE

    @staticmethod
    def sources(repository):
        return [
            *Lift.sources(repository),
            *sorted(Path(__file__).parent.glob("*.py")),
        ]

    def prepare(self, args, reproducibility, hashes):
        objects = super().prepare(args, reproducibility, hashes)
        robots = objects["env"].physics.robots
        offsets = torch.stack([r.data.body_com_pos_b[:, 0] for r in robots], 1)
        if not torch.allclose(
            offsets, offsets[:1].expand_as(offsets), atol=1e-6, rtol=0
        ):
            raise ValueError(
                "Expected one fixed root COM per G1 across environments"
            )
        mdp = objects["mdp"]
        if self.grounded_grasp:
            env = objects["env"]
            env.reset_sampler = ApproachSampler(
                env.reset_sampler, mdp.c, mdp.max_step_reward
            )
            objects["specification"]["reset_sampling"] = (
                env.reset_sampler.summary()
            )
            mdp.grounded_grasp = True
        mdp.shared_world = self.shared_world
        mdp.grasp_dynamics = self.grasp_dynamics
        mdp.wrist_pitch_preview = self.wrist_pitch_preview
        mdp.wrist_yaw_preview = self.wrist_yaw_preview
        objects["specification"]["actor_preview"]["excluded"] = list(
            mdp.preview_exclusions()
        )
        mdp.pelvis_com = offsets[0].clone()
        objects["specification"]["actor_frame"] = ACTOR_FRAME
        objects["specification"]["paired_world"] = {
            "architecture": self.architecture,
            "pelvis_com_m": mdp.pelvis_com.tolist(),
            "proximity_m": [PairedWorld.FULL, PairedWorld.OUTER],
        }
        if self.grounded_grasp:
            objects["specification"]["paired_world"]["grounded_grasp"] = dict(
                SUPPORT_RECIPE
            )
        return objects

    def validate_resume(self, bundle, spec):
        saved = bundle["specification"]
        if (
            not saved.get("paired_world")
            or saved["paired_world"] != spec["paired_world"]
            or saved.get("actor_frame") != ACTOR_FRAME
            or saved.get("actor_preview") != spec.get("actor_preview")
        ):
            raise ValueError("Incompatible co-lift dynamics or actor settings")
        return super().validate_resume(bundle, spec)

    @staticmethod
    @torch.no_grad()
    def diagnostics(learner, *, seed, horizon):
        """Report per-robot errors on the same valid prefixes as box error."""
        buf = learner.buffer
        if buf.size < horizon:
            return dict(available=False)
        generator = torch.Generator(device=buf.device).manual_seed(seed)
        w = buf.sample_windows(256, horizon, generator=generator)
        pred = learner._wm_rollout(w["s"], w["a"], w["xi"])[0]
        truth = w["s1"][..., : learner.mdp.width]
        mask = w["mask"]
        counts = mask.sum(0)

        def mean(errors):
            return (
                (errors * mask[..., None]).sum(0)
                / counts.clamp_min(1)[:, None]
            ).tolist()

        p, t = rows(pred), rows(truth)
        angles = so3_log(matrix(p).transpose(-1, -2) @ matrix(t)).norm(dim=-1)
        return dict(
            available=True,
            valid=counts.int().tolist(),
            box_cm=[
                v[0]
                for v in mean(
                    (pred[..., :3] - truth[..., :3]).norm(dim=-1, keepdim=True)
                    * 100
                )
            ],
            pelvis_cm=mean((p[..., :3] - t[..., :3]).norm(dim=-1) * 100),
            pelvis_deg=mean(torch.rad2deg(angles)),
        )
