from types import SimpleNamespace

import torch

from holomotion.src.algo.cross_scale.exchange import (
    Experience,
    project_experience,
)
from holomotion.src.algo.cross_scale.learner import (
    CarryActor,
    CarryLearner,
    CoordinationActor,
    LearnerConfig,
)
from holomotion.src.algo.supermimic.networks import WorldModel
from holomotion.src.env.box_carrying.config import CarryConfig
from holomotion.src.env.box_carrying.task import score_lift


def test_lift_only_succeeds_after_all_four_hands_hold_and_handles_timeouts():
    cfg = CarryConfig(num_envs=3, num_agents=2, seed=0)
    steps = round(cfg.hold_seconds / cfg.control_dt)
    forces = torch.ones(3, 2, 2) * 4.0
    forces[1, 1, 1] = 0.0
    outcome = score_lift(
        cfg,
        progress=torch.tensor([steps, 250, 250]),
        held_steps=torch.full((3,), steps - 1),
        lift=torch.tensor([cfg.lift_height, cfg.lift_height, -0.06]),
        xy_error=torch.zeros(3),
        box_tilt=torch.zeros(3),
        box_speed=torch.zeros(3),
        palm_error=torch.zeros(3, 2, 2),
        support_force=forces,
        robot_height=torch.full((3, 2), 0.75),
        robot_tilt=torch.zeros(3, 2),
        action_rate=torch.zeros(3),
        invalid=torch.zeros(3, dtype=torch.bool),
    )
    assert outcome.success.tolist() == [True, False, False]
    assert outcome.truncated.tolist() == [False, True, False]
    assert outcome.drop.tolist() == [False, False, True]


def _experience(num_agents, *, failure=False):
    return Experience(
        context=torch.zeros(1, 4),
        effect=torch.zeros(1, 3),
        phase=torch.ones(1, dtype=torch.long),
        contact=torch.ones(1),
        success=torch.zeros(1, dtype=torch.bool),
        failure=torch.tensor([failure]),
        drop=torch.tensor([failure]),
        fall=torch.zeros(1, dtype=torch.bool),
        valid=torch.ones(1, dtype=torch.bool),
        observation=torch.ones(1, num_agents, 8),
        action=torch.full((1, num_agents, 4), num_agents / 10),
        advantage=torch.ones(1),
        box_before=torch.zeros(1, 15),
        box_after=torch.zeros(1, 15),
        env_slot=torch.zeros(1, dtype=torch.long),
    )


def test_filter_rejects_failures_and_projection_uses_destination_actions():
    source = _experience(2, failure=True)
    target = _experience(1)
    batch, stats = project_experience(source, target, filtered=True)
    assert batch is None
    assert stats["accepted"] == 0

    batch, stats = project_experience(source, target, filtered=False)
    assert stats["accepted_with_contacts"] == 1
    torch.testing.assert_close(batch.actions, target.action)
    torch.testing.assert_close(batch.observations, target.observation)

    source.failure.fill_(False)
    source.phase.fill_(2)
    batch, _ = project_experience(target, source, filtered=True)
    assert batch is None
    source.phase.fill_(1)
    batch, _ = project_experience(target, source, filtered=True)
    torch.testing.assert_close(batch.actions, source.action)


def test_coordination_adapter_keeps_base_frozen_and_acts_locally():
    solo = CarryActor(8, 4)
    co = CoordinationActor(8, 4, solo.state_dict())
    obs = torch.randn(1, 2, 8)
    initial = co(obs)
    torch.testing.assert_close(initial, solo(obs))
    obs[:, 1] = 3.0
    changed = co(obs)
    torch.testing.assert_close(initial[:, 0], changed[:, 0])
    changed.sum().backward()
    assert all(p.grad is None for p in co.base.parameters())
    assert co.policy[-1].bias.grad.abs().sum().item() > 0


def test_supermimic_world_model_supports_a_rigid_box_without_joints():
    model = WorldModel(hidden=(16,), num_joints=0, action_dim=4, context_dim=2)
    root = torch.randn(3, 3)
    orientation = torch.eye(3).expand(3, 3, 3)
    velocity = torch.zeros(3, 3)
    empty = torch.empty(3, 0)
    state = root, orientation, velocity, velocity, empty, empty
    action = torch.randn(3, 4)
    context = torch.randn(3, 2)
    prediction = model.step(state, action, context)
    torch.testing.assert_close(prediction[0], root)
    torch.testing.assert_close(prediction[1], orientation)
    assert model.targets(state, prediction).shape == (3, 12)
    assert model.state_error(prediction, state).shape == (3, 12)


def test_transfer_step_only_updates_the_target_actor():
    task = SimpleNamespace(
        cfg=CarryConfig(1, 1, 0), device=torch.device("cpu"), action_dim=4
    )
    obs = SimpleNamespace(
        actor=torch.zeros(1, 1, 8), critic=torch.zeros(1, 16)
    )
    learner = CarryLearner(
        task, obs, LearnerConfig(horizon=2, epochs=1, batches=1)
    )
    source = _experience(2)
    target = _experience(1)
    batch, _ = project_experience(source, target, filtered=True)
    before_actor = learner.actor(batch.observations).detach()
    before_critic = learner.critic(obs.critic).detach()
    learner.imitate(batch, 0.05)
    assert not torch.equal(before_actor, learner.actor(batch.observations))
    torch.testing.assert_close(before_critic, learner.critic(obs.critic))
    assert (
        learner.transfer_optimizer.param_groups[0]["lr"]
        == 0.05 * learner.cfg.learning_rate
    )
