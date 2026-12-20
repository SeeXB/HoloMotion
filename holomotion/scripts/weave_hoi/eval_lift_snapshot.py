"""Evaluate one native 10k WEAVE actor in a fresh PhysX process."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from holomotion.scripts.weave_hoi.check_joint_goal import (
    STEP,
    N,
    check_score,
    protocol,
    read,
    require,
    snapshot,
)
from holomotion.scripts.weave_hoi.check_lift_control import initial_state_audit
from holomotion.scripts.weave_hoi.lift.evaluation import evaluate
from holomotion.scripts.weave_hoi.lift.native import Clip, config
from holomotion.scripts.weave_hoi.lift.paired.task import (
    ACTOR_FRAME,
    GRASP_ARCHITECTURE,
    FacingMDP,
)
from holomotion.scripts.weave_hoi.lift.scene import Physics, launch
from holomotion.scripts.weave_hoi.lift.supermimic import LiftMDP, PreviewActor
from holomotion.src.algo.supermimic import networks
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def build_mdp(clip, spec):
    paired = clip.agents == 2
    if paired:
        require(spec["actor_frame"] == ACTOR_FRAME, "Unknown actor frame")
    default = clip.q.new_tensor(spec["control_offset"])
    mdp = (FacingMDP if paired else LiftMDP)(clip, default)
    preview = spec["actor_preview"]
    if paired:
        mdp.wrist_pitch_preview = "_wrist_pitch_" not in preview["excluded"]
        mdp.wrist_yaw_preview = "_wrist_yaw_" not in preview["excluded"]
        mdp.grasp_dynamics = (
            spec["paired_world"]["architecture"] == GRASP_ARCHITECTURE
        )
    require(
        preview["frames"] == 5
        and preview["gain"] == PreviewActor.gain
        and tuple(preview["excluded"])
        == (
            mdp.preview_exclusions()
            if paired
            else PreviewActor.exclusions(mdp)
        )
        and mdp.drive.scale.tolist() == spec["control_scale"],
        "Incompatible actor or control settings",
    )
    return mdp


@torch.no_grad()
def run(folder, output, spec, saved):
    role = folder.name
    device = spec["arguments"]["device"]
    cfg = config(output, device, max_vector_steps=STEP)
    torch.set_num_threads(8)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    networks.AMP_DTYPE = torch.bfloat16
    c = Clip(spec["physics"]["agents"], device)
    mdp = build_mdp(c, spec)
    pi = PreviewActor(cfg, mdp).to(device)
    if mdp.n == 2:
        mdp.configure_preview(pi)
    pi.load_state_dict(saved["pi"], strict=True)
    pi.eval()
    pi.begin_rollout()
    physics = Physics(c, device, folder / "usd")
    prev = c.q.new_zeros(N, 41 * mdp.n)
    initial = None

    def act(s):
        nonlocal initial
        if initial is None:
            initial = s.clone()
        f = physics.frame
        obs = mdp.obs((s,), prev, prev[:, :0], f)
        action = pi.rollout_action(obs, mdp.goal(f, cfg.goal_frames))
        prev.copy_(action)
        targets = mdp.drive(action.view(N, mdp.n, 41))
        return physics.step_targets(c.expand(targets))

    # One scene per process. No collection, policy update, warm rollouts
    # or sensor overrides. Use the native reset, perturbations and scorer.
    evaluate(physics, SimpleNamespace(task=mdp), output, STEP, policy_step=act)
    first = initial.cpu().contiguous()
    torch.save(first, output / "initial.pt")
    audit = dict(
        **check_score(output, role),
        role=role,
        n=N,
        seed=cfg.seed,
        device=device,
        checkpoint=str(folder),
        checkpoint_sha256=fingerprint(folder / "checkpoint_step_0010000.pt"),
        **initial_state_audit(first, role),
        actor_preview=spec["actor_preview"],
    )
    atomic_json(output / "audit.json", audit)
    print("COLD_EVAL", audit, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    folder = opts.worker.resolve()
    spec = read(folder / "specification.json")
    protocol(spec, folder.name)
    require(spec["arguments"]["amp"] == "bf16", "Unknown policy precision")
    for name, sha in spec["input_sha256"].items():
        require(fingerprint(Path(name)) == sha, f"Input changed: {name}")
    for name, sha in spec["source_sha256"].items():
        if (
            name.startswith("holomotion/")
            and name.endswith(".py")
            and not name.endswith("/lift/transfer.py")
        ):
            require(fingerprint(Path(name)) == sha, f"Source changed: {name}")
    for name, sha in spec["generated_model_sha256"].items():
        files = list((folder / "usd").rglob(name))
        require(
            len(files) == 1 and fingerprint(files[0]) == sha,
            f"Model changed: {name}",
        )
    saved = snapshot(folder / "checkpoint_step_0010000.pt", spec, STEP)
    opts.output.mkdir(parents=True, exist_ok=False)
    app = launch(spec["arguments"]["device"])
    try:
        run(folder, opts.output, spec, saved)
    finally:
        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
        if sim is not None:
            sim.clear_all_callbacks()
            SimulationContext.clear_instance()
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
