import argparse
import sys
import traceback
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(
        description="Single-motion G1 Inspire lift"
    )
    parser.add_argument(
        "mode",
        choices=[
            "reference",
            "probe",
            "collect",
            "augment",
            "extend",
            "qualify",
            "fit",
            "train",
            "smoke",
            "eval",
            "report",
            "status",
            "preview",
        ],
    )
    parser.add_argument("--task", choices=["solo", "co"], default="solo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument(
        "--group", choices=["joint", "independent"], default="independent"
    )
    parser.add_argument("--resume", type=int)
    parser.add_argument("--rendezvous", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    from holomotion.scripts.weave_hoi.lift.reference import Clip

    args.run.mkdir(parents=True, exist_ok=True)
    agents = 1 if args.task == "solo" else 2
    if args.mode == "status":
        from holomotion.scripts.weave_hoi.lift.status import status

        return status(args.run)
    if args.mode == "preview":
        from holomotion.scripts.weave_hoi.lift.video import render

        return render(args.run, preview=True)
    if args.mode == "report":
        from holomotion.scripts.weave_hoi.lift.report import report

        return report(args.run)
    if args.mode == "reference":
        print(Clip(agents).diagnostics)
        return
    if args.mode == "qualify":
        from holomotion.scripts.weave_hoi.lift.gate import qualify

        qualify(args.run / args.task, Clip(agents, args.device))
        print("FINISHED", args.mode, args.group, args.task, flush=True)
        return
    if args.mode == "fit":
        from holomotion.scripts.weave_hoi.lift.dynamics import fit

        fit(args, agents)
        print("FINISHED", args.mode, args.group, args.task, flush=True)
        return
    from holomotion.scripts.weave_hoi.lift.scene import Physics, launch

    app = launch(args.device)
    try:
        torch.cuda.set_device(args.device)
        c = Clip(agents, args.device)
        print(c.diagnostics, flush=True)
        env = Physics(c, args.device, args.run / "cache" / args.task)
        if args.mode in ("train", "smoke", "eval"):
            from holomotion.scripts.weave_hoi.lift.runner import train

            train(env, args)
            print("FINISHED", args.mode, args.group, args.task, flush=True)
            return
        if args.mode in ("collect", "augment", "extend"):
            from holomotion.scripts.weave_hoi.lift.collect import collect

            if args.mode == "extend":
                collect(
                    env,
                    args.run / args.task / "extend.pt",
                    rounds=64,
                    seed=9105,
                )
            elif args.mode == "augment":
                collect(
                    env,
                    args.run / args.task / "extra.pt",
                    rounds=48,
                    seed=9104,
                )
            else:
                collect(env, args.run / args.task / "phys.pt")
            print("FINISHED", args.mode, args.group, args.task, flush=True)
            return
        env.reset(env.ids, env.frame.clone().fill_(168))
        for j in range(10):
            s = env.step(c.command[env.frame])
            print(
                j,
                s.isfinite().all().item(),
                s[0, :3].tolist(),
                s[0, -12:].tolist(),
                flush=True,
            )
        print("PROBE_COMPLETE", flush=True)
    except BaseException:
        traceback.print_exc()
        print(
            "WORKER_FAILED", args.mode, args.task, file=sys.stderr, flush=True
        )
        raise
    finally:
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
