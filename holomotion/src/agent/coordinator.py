"""Exchange role-preserving experience and commit versions over Gloo."""

import time

import torch

from holomotion.scripts.weave_hoi.lift.proxy import exchange
from holomotion.src.agent.executor import Executor
from holomotion.src.agent.experience import (
    SHAPE,
    ExperienceBank,
    catalogue,
    transition,
)
from holomotion.src.agent.io import append, digest, millis, read, write
from holomotion.src.agent.observer import Observer, reliability
from holomotion.src.agent.policy import Decision, validate


class Transfer:
    def __init__(self, c, root):
        self.root = root
        self.run = read(root / "run.json")
        self.cfg = self.run["config"]
        self.bank = ExperienceBank(c, self.cfg["rolling_exchanges"])
        self.name = self.bank.name
        self.c = c
        self.executor = Executor(self.name, c.device, 1729)
        self.observer = Observer(c)
        self.peer = torch.zeros_like(self.bank.local)
        self.step = self.version = self.applied = self.expires = (
            self.updates
        ) = self.decisions = 0
        self.start_clock = time.monotonic()
        self.total_seconds = 0.0
        self.event_stop = False
        self.current = None
        self.agent_s = 0.0
        self.sync_s = 0.0
        self.restored_at = 0
        self.previous = 0
        self.history = []
        self.last_packet = None
        self.first_actor = None

    def reset(self):
        self.bank.history = None

    def state_dict(self):
        x = {
            k: getattr(self, k)
            for k in (
                "step",
                "version",
                "applied",
                "expires",
                "current",
                "updates",
                "decisions",
                "first_actor",
                "agent_s",
                "sync_s",
                "previous",
            )
        }
        return dict(
            **x,
            bank=self.bank.state(),
            peer=self.peer.cpu(),
            statistics=self.executor.stats.cpu(),
            random=self.executor.rng.get_state().cpu(),
            physx=self.observer.data.cpu(),
            ends=self.observer.ends.cpu(),
            elapsed=self.elapsed(),
            memory="agent_memory.jsonl",
            memory_ref=digest(self.current),
            experiment=self.run["experiment_id"],
            feedback_window=self.history,
            recipe="v11_grip_radius",
        )

    def load_state_dict(self, x):
        if (
            x["recipe"] != "v11_grip_radius"
            or x["experiment"] != self.run["experiment_id"]
            or x["memory_ref"] != digest(x["current"])
        ):
            raise ValueError("Incompatible V11 transfer state")
        for k in (
            "step",
            "version",
            "applied",
            "expires",
            "current",
            "updates",
            "decisions",
            "first_actor",
            "agent_s",
            "previous",
        ):
            setattr(self, k, x[k])
        self.history = x["feedback_window"]
        self.sync_s = x["sync_s"]
        self.restored_at = self.step
        self.total_seconds = x["elapsed"]
        self.start_clock = time.monotonic()
        self.bank.restore(x["bank"])
        self.peer.copy_(x["peer"])
        self.observer.data.copy_(x["physx"])
        self.observer.ends.copy_(x["ends"])
        self.executor.rng.set_state(x["random"].cpu())
        self.executor.compile(self.rules(), self.peer)
        self.executor.stats.copy_(x["statistics"])
        self.last_packet = self.bank.ring.sum(0)

    def elapsed(self):
        return self.total_seconds + time.monotonic() - self.start_clock

    def rules(self):
        if self.current is None or self.step >= self.expires:
            return []
        return Decision.model_validate(self.current).rules

    def record(self):
        for item in self.executor.flush():
            self.history.append(
                dict(
                    version=self.current["base_version"] + 1,
                    applied=self.applied,
                    end=self.step,
                    recipient=self.name,
                    **item,
                )
            )

    @torch.no_grad()
    def observe(self, tr):
        tic = time.monotonic()
        self.step += 1
        t = tr["f"].long()[None] + 1
        w = self.c.states.shape[-1]
        trn = transition(self.bank.p, tr["s"][:, :w], tr["s1"][None, :, :w], t)
        self.bank.add(
            0,
            tr["f"],
            tr["ep_step"],
            t,
            trn,
            self.c.q.new_ones(t.shape),
            tr["term"][None],
            tr["done"],
        )
        self.observer.observe(tr, trn)
        if self.step % 17 == 0:
            self.synchronize()
        self.agent_s += time.monotonic() - tic

    def synchronize(self):
        self.record()
        self.last_packet = self.bank.rotate()
        proposal = self.root / "proposals" / f"{self.version + 1}.json"
        is_leader = self.name == "solo"
        issue = is_leader and proposal.is_file()
        offline = (self.root / "offline.request").exists()
        if (
            self.first_actor is not None
            and self.step
            > max(self.first_actor, self.expires, self.restored_at)
            + self.cfg["max_offline_steps"]
        ):
            offline = True
        header = self.last_packet.new_tensor(
            [self.step, self.version, int(issue), int(offline)]
        )
        tic = time.monotonic()
        recv = exchange(torch.cat([header, self.last_packet.flatten()]))
        clock, version, commit, halt = recv[:4].tolist()
        self.sync_s += time.monotonic() - tic
        if clock != self.step or version != self.version:
            raise RuntimeError("Gloo clock/policy mismatch")
        self.event_stop = offline or bool(halt)
        self.peer.copy_(recv[4:].view(SHAPE))
        if (issue if is_leader else commit) and not self.event_stop:
            proposed = read(proposal)
            if (
                proposed["experiment_id"] != self.run["experiment_id"]
                or proposed["mode"] != self.run["mode"]
            ):
                raise ValueError("Foreign proposal")
            d = Decision.model_validate(proposed["decision"])
            validate(d, self.version, proposed["step"], self.cfg)
            self.version += 1
            valid = (
                0
                <= self.step - d.issued_at_step
                <= self.cfg["max_response_age"]
            )
            if valid:
                self.current = d.model_dump()
                self.applied = self.step
                self.expires = self.step + 17 * (
                    (d.valid_for_steps + 16) // 17
                )
                self.decisions += 1
            ack = dict(
                version=self.version,
                step=self.step,
                accepted=valid,
                decision_id=d.decision_id,
                active_digest=digest(self.current),
                expires=self.expires,
                proposal_digest=digest(proposed),
            )
            write(self.root / "acks" / f"{self.version}_{self.name}.json", ack)
        self.executor.compile(self.rules(), self.peer)

    def __call__(self, start, states, frame, survival, done, *, ep_step):
        tic = time.monotonic()
        self.updates += 1
        if self.first_actor is None:
            self.first_actor = self.step
        after = states[0].unflatten(0, survival.shape)
        t = (
            frame.long()[None]
            + torch.arange(1, len(after) + 1, device=frame.device)[:, None]
        )
        x = transition(self.bank.p, start[0], after, t)
        self.bank.add(1, frame, ep_step, t, x, survival, done)
        val = self.executor.loss(x, t, survival, self.executor.draw(t.shape))
        self.agent_s += time.monotonic() - tic
        return val

    def summary(self):
        return dict(
            version=self.version,
            active_version=self.current["base_version"] + 1
            if self.current
            else 0,
            effective_at=self.applied,
            agent_decisions=self.decisions,
            expires=self.expires,
            exchanges=self.step // 17,
            agent_actor_updates=self.updates,
        )

    def finish_step(self, schedule, learner, event):
        if schedule.vector_steps != self.step:
            raise RuntimeError("physical step mismatch")
        if (
            self.step % self.cfg["statistics_interval"]
            and self.step != self.run["steps"]
            and not self.event_stop
        ):
            return False
        tic = time.monotonic()
        self.record()
        wm = (
            reliability(learner, self.step)
            if schedule.world_updates
            else dict(available=False, reason="warmup")
        )
        cat = (
            catalogue(self.last_packet.cpu().numpy(), self.name)
            if self.last_packet is not None
            else {}
        )
        now = self.elapsed()
        d = dict(
            step=self.step,
            task=self.name,
            mode=self.run["mode"],
            experiment_id=self.run["experiment_id"],
            elapsed_s=now,
            remaining=self.run["steps"] - self.step,
            actor_updates=schedule.actor_updates,
            world_updates=schedule.world_updates,
            gpu_peak_allocated_mib=round(
                torch.cuda.max_memory_allocated() / 2**20, 2
            ),
            gpu_reserved_mib=round(torch.cuda.memory_reserved() / 2**20, 2),
            env_fps=4096 * self.step / max(now, 0.001),
            agent_host_s=self.agent_s,
            sync_s=self.sync_s,
            clock_ms=millis(),
            previous_report=self.previous,
            control=self.summary(),
            physical=self.observer.snapshot(),
            world=wm,
            transfer=self.history,
            experience_through=(self.step // 17) * 17,
            groups=cat,
            actor_grad_norm=event.get("actor_gradient_norm"),
            stats_host_s=time.monotonic() - tic,
        )
        write(
            self.root / "observations" / f"{self.step:07d}_{self.name}.json", d
        )
        brief = {
            k: v
            for k, v in d.items()
            if k not in ("groups", "world", "transfer")
        }
        write(self.root / (self.name + "_status.json"), brief)
        append(
            self.root / (self.name + "_metrics.jsonl"),
            {k: v for k, v in d.items() if k != "groups"},
        )
        self.history = []
        self.previous = self.step
        self.agent_s += time.monotonic() - tic
        return self.event_stop

    def note_offline(self):
        write(
            self.root / (self.name + "_offline.json"),
            self.summary() | dict(step=self.step),
        )
