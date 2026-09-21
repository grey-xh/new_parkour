from collections import OrderedDict
from types import SimpleNamespace

import torch

from rsl_rl.algorithms.critical_estimator import CriticalEstimatorTPPO
from rsl_rl.algorithms.multi_gap_distillation import MultiGapDistillationTPPO
from rsl_rl.modules.all_mixer import EncoderStateAcRecurrent
from rsl_rl.modules.multi_gap_student import (
    MultiGapStudentPolicy,
    TemporalBeliefLeapPolicy,
)
from rsl_rl.modules.temporal_gap_observer import TemporalGapGeometryObserver


def _policy(**policy_kwargs):
    max_gap_slots = policy_kwargs.pop("max_gap_slots", 3)
    obs_segments = OrderedDict([
        ("lin_vel", (3,)),
        ("ang_vel", (3,)),
        ("projected_gravity", (3,)),
        ("commands", (3,)),
        ("dof_pos", (12,)),
        ("dof_vel", (12,)),
        ("last_actions", (12,)),
        ("forward_depth", (1, 48, 64)),
    ])
    privileged_segments = OrderedDict([
        ("lin_vel", (3,)),
        ("ang_vel", (3,)),
        ("projected_gravity", (3,)),
        ("commands", (3,)),
        ("dof_pos", (12,)),
        ("dof_vel", (12,)),
        ("last_actions", (12,)),
        ("height_measurements", (1, 21, 11)),
    ])
    return MultiGapStudentPolicy(
        num_actor_obs=48 + 48 * 64,
        num_critic_obs=48 + 21 * 11,
        num_actions=12,
        obs_segments=obs_segments,
        privileged_obs_segments=privileged_segments,
        estimator_obs_components=[
            "ang_vel", "projected_gravity", "commands", "dof_pos",
            "dof_vel", "last_actions",
        ],
        estimator_target_components=["lin_vel"],
        estimator_kwargs={"hidden_sizes": [32], "nonlinearity": "ELU"},
        replace_state_prob=1.0,
        encoder_component_names=["forward_depth"],
        encoder_class_name="Conv2dHeadModel",
        encoder_kwargs={
            "channels": [4, 8],
            "kernel_sizes": [5, 3],
            "strides": [2, 2],
            "hidden_sizes": [32],
            "use_maxpool": True,
            "nonlinearity": "LeakyReLU",
        },
        critic_encoder_component_names=["height_measurements"],
        critic_encoder_class_name="MlpModel",
        critic_encoder_kwargs={
            "hidden_sizes": [32], "nonlinearity": "ELU"
        },
        encoder_output_size=16,
        rnn_type="gru",
        rnn_hidden_size=32,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
        max_gap_slots=max_gap_slots,
        multi_gap_head_hidden_sizes=[32],
        gate_hidden_sizes=[32],
        **policy_kwargs,
    )


def _lossless_policy_pair():
    """Build checkpoint-compatible tiny base/TTBE policies for exact tests."""
    obs_segments = OrderedDict([
        ("lin_vel", (3,)),
        ("ang_vel", (3,)),
        ("projected_gravity", (3,)),
        ("commands", (3,)),
        ("dof_pos", (12,)),
        ("dof_vel", (12,)),
        ("last_actions", (12,)),
        ("forward_depth", (1, 48, 64)),
    ])
    privileged_segments = OrderedDict([
        ("lin_vel", (3,)),
        ("ang_vel", (3,)),
        ("projected_gravity", (3,)),
        ("commands", (3,)),
        ("dof_pos", (12,)),
        ("dof_vel", (12,)),
        ("last_actions", (12,)),
        ("height_measurements", (1, 21, 11)),
    ])
    base_kwargs = dict(
        num_actor_obs=48 + 48 * 64,
        num_critic_obs=48 + 21 * 11,
        num_actions=12,
        obs_segments=obs_segments,
        privileged_obs_segments=privileged_segments,
        estimator_obs_components=[
            "ang_vel", "projected_gravity", "commands", "dof_pos",
            "dof_vel", "last_actions",
        ],
        estimator_target_components=["lin_vel"],
        estimator_kwargs={"hidden_sizes": [32], "nonlinearity": "ELU"},
        replace_state_prob=1.0,
        encoder_component_names=["forward_depth"],
        encoder_class_name="Conv2dHeadModel",
        encoder_kwargs={
            "channels": [4, 8],
            "kernel_sizes": [5, 3],
            "strides": [2, 2],
            "hidden_sizes": [32],
            "use_maxpool": True,
            "nonlinearity": "LeakyReLU",
        },
        critic_encoder_component_names=["height_measurements"],
        critic_encoder_class_name="MlpModel",
        critic_encoder_kwargs={
            "hidden_sizes": [32], "nonlinearity": "ELU"
        },
        encoder_output_size=16,
        rnn_type="gru",
        rnn_hidden_size=32,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
    )
    base = EncoderStateAcRecurrent(**base_kwargs)
    augmented = TemporalBeliefLeapPolicy(
        **base_kwargs,
        max_gap_slots=2,
        max_course_gaps=2,
        multi_gap_head_hidden_sizes=[32],
        gate_hidden_sizes=[32],
        use_regular_gap_prior=False,
        belief_fusion_alpha=0.0,
        use_dynamics_belief_adapter=True,
        dynamics_fusion_alpha=0.0,
    )
    base_state = base.state_dict()
    result = augmented.load_state_dict(base_state, strict=False)
    assert not result.unexpected_keys
    for name, value in base_state.items():
        assert torch.equal(augmented.state_dict()[name], value)
    return base, augmented


@torch.no_grad()
def test_temporal_belief_alpha_zero_is_bitwise_lossless():
    base, augmented = _lossless_policy_pair()
    base.eval()
    augmented.eval()
    generator = torch.Generator().manual_seed(820)
    held_depth = None
    for step in range(12):
        observation = torch.randn(
            3, 48 + 48 * 64, generator=generator
        )
        if held_depth is None or step % 5 == 0:
            held_depth = torch.rand(
                3, 48 * 64, generator=generator
            ) * 3.0
        observation[:, -48 * 64:] = held_depth
        base_action = base.act_inference(observation.clone())
        augmented_action = augmented.act_inference(observation.clone())
        assert torch.equal(base_action, augmented_action)
        assert torch.equal(
            base.memory_s.hidden_states,
            augmented.memory_s.hidden_states,
        )
        assert torch.equal(
            base.memory_a.hidden_states,
            augmented.memory_a.hidden_states,
        )

    predictions = augmented.get_auxiliary_predictions()
    assert "fused_gap" in predictions
    assert "belief_residual" in predictions
    assert torch.count_nonzero(predictions["belief_residual"]) == 0
    assert augmented.belief_fusion_alpha.item() == 0.0
    assert "dynamics_belief" in predictions
    assert augmented.dynamics_fusion_alpha.item() == 0.0


def test_legacy_checkpoint_initializes_independent_dynamics_memory_losslessly():
    _, source = _lossless_policy_pair()
    legacy_state = source.state_dict()
    for name in tuple(legacy_state):
        if name.startswith((
            "dynamics_memory.",
            "dynamics_belief_head.",
            "dynamics_belief_adapter.",
        )) or name in (
            "dynamics_fusion_alpha",
            "dynamics_residual_scale",
        ):
            del legacy_state[name]

    _, restored = _lossless_policy_pair()
    restored.load_state_dict(legacy_state)
    assert restored.dynamics_fusion_alpha.item() == 0.0
    assert torch.count_nonzero(
        restored.dynamics_belief_adapter.model[-1].weight
    ) == 0
    estimator_state = restored.memory_s.state_dict()
    dynamics_state = restored.dynamics_memory.state_dict()
    assert estimator_state.keys() == dynamics_state.keys()
    for name in estimator_state:
        assert torch.equal(estimator_state[name], dynamics_state[name])


@torch.no_grad()
def test_dynamics_belief_alpha_is_causal_and_shuffle_is_environment_only():
    _, policy = _lossless_policy_pair()
    policy.eval()
    torch.nn.init.normal_(
        policy.dynamics_belief_adapter.model[-1].weight,
        std=0.1,
    )
    torch.nn.init.normal_(
        policy.dynamics_belief_adapter.model[-1].bias,
        std=0.1,
    )
    observation = torch.randn(3, 48 + 48 * 64)

    policy.set_dynamics_fusion_alpha(0.0)
    base_action = policy.act_inference(observation.clone())
    correct_belief = policy.get_auxiliary_predictions()[
        "dynamics_belief"
    ].clone()

    policy.reset()
    policy.set_dynamics_fusion_alpha(1.0)
    fused_action = policy.act_inference(observation.clone())
    assert not torch.equal(base_action, fused_action)

    policy.reset()
    policy.configure_module_audit(dynamics_shuffle=True)
    policy.act_inference(observation.clone())
    prediction = policy.get_auxiliary_predictions()
    torch.testing.assert_close(
        prediction["dynamics_belief"], correct_belief
    )
    torch.testing.assert_close(
        prediction["actor_dynamics_belief"],
        torch.roll(correct_belief, shifts=1, dims=0),
    )


@torch.no_grad()
def test_gap1_phase_adapter_obeys_global_alpha_zero_lossless_contract():
    base, augmented = _lossless_policy_pair()
    augmented.set_gap1_phase_adapter_alpha(1.0)
    torch.nn.init.normal_(augmented.gap1_phase_adapter.model[-1].weight)
    torch.nn.init.normal_(augmented.gap1_phase_adapter.model[-1].bias)
    observation = torch.randn(3, 48 + 48 * 64)
    base_action = base.act_inference(observation.clone())
    augmented_action = augmented.act_inference(observation.clone())
    assert torch.equal(base_action, augmented_action)


def test_gap1_phase_window_is_local_and_smooth():
    near = torch.tensor([[2.0], [0.6], [0.0], [-0.5]])
    far = torch.tensor([[2.4], [1.0], [0.4], [-0.8]])
    gate = MultiGapStudentPolicy.gap1_phase_window_gate(
        near,
        far,
        near_x_start=1.10,
        far_x_end=-0.15,
        temperature=0.10,
    )
    assert gate[0].item() < 1.0e-3
    assert gate[1].item() > 0.99
    assert gate[2].item() > 0.99
    assert gate[3].item() < 1.0e-2
    assert ((gate >= 0.0) & (gate <= 1.0)).all()


def test_legacy_temporal_checkpoint_initializes_disabled_gap1_adapter():
    _, source = _lossless_policy_pair()
    legacy_state = source.state_dict()
    for name in tuple(legacy_state):
        if name.startswith("gap1_phase_adapter.") or name in (
            "gap1_phase_adapter_alpha",
            "gap1_phase_residual_scale",
        ):
            del legacy_state[name]

    _, restored = _lossless_policy_pair()
    restored.load_state_dict(legacy_state)
    assert restored.gap1_phase_adapter_alpha.item() == 0.0
    assert abs(restored.gap1_phase_residual_scale.item() - 0.05) < 1.0e-7
    assert torch.count_nonzero(
        restored.gap1_phase_adapter.model[-1].weight
    ) == 0


def test_terrain_only_gap1_adapter_checkpoint_zero_pads_proprio_columns():
    _, source = _lossless_policy_pair()
    legacy_state = source.state_dict()
    name = "gap1_phase_adapter.model.0.weight"
    depth_latent_size = source.encoder_output_size
    legacy_weight = legacy_state[name][:, :depth_latent_size].clone()
    legacy_state[name] = legacy_weight

    _, restored = _lossless_policy_pair()
    restored.load_state_dict(legacy_state)
    restored_weight = restored.state_dict()[name]
    assert torch.equal(
        restored_weight[:, :depth_latent_size], legacy_weight
    )
    assert torch.count_nonzero(
        restored_weight[:, depth_latent_size:]
    ) == 0


@torch.no_grad()
def test_temporal_belief_reset_does_not_change_base_hidden_state():
    base, augmented = _lossless_policy_pair()
    observation = torch.randn(3, 48 + 48 * 64)
    base.act_inference(observation.clone())
    augmented.act_inference(observation.clone())
    dones = torch.tensor([False, True, True])
    base.reset(dones)
    augmented.reset(dones)
    assert torch.equal(
        base.memory_s.hidden_states,
        augmented.memory_s.hidden_states,
    )
    assert torch.equal(
        base.memory_a.hidden_states,
        augmented.memory_a.hidden_states,
    )
    assert torch.count_nonzero(
        augmented._gap_geometry_state[:, dones]
    ) == 0
    assert torch.count_nonzero(
        augmented._gap_confidence_state[:, dones]
    ) == 0


@torch.no_grad()
def test_belief_shuffle_deterministically_mismatches_parallel_envs():
    _, policy = _lossless_policy_pair()
    policy.eval()
    policy.set_belief_fusion_alpha(0.05)
    torch.nn.init.normal_(policy.belief_adapter.model[-1].weight)
    observation = torch.randn(3, 48 + 48 * 64)

    policy.act_inference(observation.clone())
    residual = policy.get_auxiliary_predictions()["belief_residual"].clone()

    policy.reset()
    policy.configure_module_audit(belief_shuffle=True)
    policy.act_inference(observation.clone())
    shuffled = policy.get_auxiliary_predictions()["belief_residual"]

    torch.testing.assert_close(shuffled, torch.roll(residual, 1, 0))


def test_temporal_gap_geometry_observer_has_bounded_geometry_and_gradients():
    observer = TemporalGapGeometryObserver(
        depth_feature_size=16, proprio_size=12,
        proprio_feature_size=8, hidden_size=16,
    )
    depth = torch.randn(5, 7, 16)
    proprio = torch.randn(5, 7, 12)
    valid = torch.ones(5, 7, 1)
    geometry, confidence, raw = observer(depth, proprio, valid)
    assert geometry.shape == (5, 7)
    assert confidence.shape == (5,)
    assert raw.shape == (5, 6)
    # Edges are yaw-frame 2-D points; positive width need not mean +x.
    torch.testing.assert_close(
        torch.linalg.vector_norm(geometry[:, 2:4] - geometry[:, :2], dim=-1),
        geometry[:, 4], atol=1e-5, rtol=1e-5,
    )
    assert (geometry[:, 4] >= 0.20).all()
    assert (geometry[:, 4] <= 0.90).all()
    (geometry[:, [0, 2]].sum() + confidence.sum()).backward()
    assert any(parameter.grad is not None for parameter in observer.parameters())


def test_temporal_gap_geometry_observer_supports_two_course_slots():
    observer = TemporalGapGeometryObserver(
        depth_feature_size=16, proprio_size=12,
        proprio_feature_size=8, hidden_size=16, num_gap_slots=2,
    )
    depth = torch.randn(5, 7, 16)
    proprio = torch.randn(5, 7, 12)
    valid = torch.ones(5, 7, 1)
    geometry, confidence, raw = observer(depth, proprio, valid)
    assert geometry.shape == (5, 2, 7)
    assert confidence.shape == (5, 2)
    assert raw.shape == (5, 2, 6)
    torch.testing.assert_close(
        torch.linalg.vector_norm(
            geometry[..., 2:4] - geometry[..., :2], dim=-1,
        ),
        geometry[..., 4], atol=1e-5, rtol=1e-5,
    )
    assert (geometry[..., 4] >= 0.20).all()
    assert (geometry[..., 4] <= 0.90).all()
    (geometry[..., [0, 2]].sum() + confidence.sum()).backward()
    assert any(parameter.grad is not None for parameter in observer.parameters())


def test_temporal_course_residual_heads_are_zero_and_slot_independent():
    observer = TemporalGapGeometryObserver(
        depth_feature_size=8,
        proprio_size=6,
        proprio_feature_size=4,
        hidden_size=12,
        num_gap_slots=2,
    )
    depth = torch.randn(3, 5, 8)
    proprio = torch.randn(3, 5, 6)
    with torch.no_grad():
        baseline, baseline_confidence, _ = observer(depth, proprio)
        observer.course_residual_heads[0].bias[1] = 0.25
        corrected, corrected_confidence, _ = observer(depth, proprio)
    torch.testing.assert_close(
        corrected[..., 0, 0], baseline[..., 0, 0] + 0.25
    )
    torch.testing.assert_close(corrected[..., 1, :], baseline[..., 1, :])
    torch.testing.assert_close(corrected_confidence, baseline_confidence)


def test_legacy_checkpoint_zero_initializes_temporal_course_residuals():
    kwargs = dict(
        max_gap_slots=2,
        use_dedicated_visual_gap_observer=True,
        use_temporal_gap_geometry_observer=True,
        temporal_gap_course_slots=2,
        temporal_gap_history_steps=4,
    )
    source = _policy(**kwargs)
    legacy_state = source.state_dict()
    prefix = "temporal_gap_geometry_observer.course_residual_heads."
    for name in tuple(legacy_state):
        if name.startswith(prefix):
            del legacy_state[name]
    restored = _policy(**kwargs)
    restored.load_state_dict(legacy_state)
    residual_state = {
        name: value
        for name, value in restored.state_dict().items()
        if name.startswith(prefix)
    }
    assert residual_state
    assert all(
        torch.count_nonzero(value) == 0
        for value in residual_state.values()
    )


def test_temporal_gap_longitudinal_calibration_preserves_width_and_slots():
    torch.manual_seed(825)
    base = TemporalGapGeometryObserver(
        depth_feature_size=8, proprio_size=6, hidden_size=16,
        num_gap_slots=2, longitudinal_offset=0.0,
    )
    calibrated = TemporalGapGeometryObserver(
        depth_feature_size=8, proprio_size=6, hidden_size=16,
        num_gap_slots=2, longitudinal_offset=-0.017,
    )
    calibrated.load_state_dict(base.state_dict())
    depth = torch.randn(3, 5, 8)
    proprio = torch.randn(3, 5, 6)
    base_geometry, base_confidence, _ = base(depth, proprio)
    calibrated_geometry, calibrated_confidence, _ = calibrated(
        depth, proprio
    )
    torch.testing.assert_close(
        calibrated_geometry[..., (0, 2)],
        base_geometry[..., (0, 2)] - 0.017,
    )
    torch.testing.assert_close(
        calibrated_geometry[..., 4], base_geometry[..., 4]
    )
    torch.testing.assert_close(calibrated_confidence, base_confidence)


@torch.no_grad()
def test_temporal_gap_observer_alpha_zero_remains_action_lossless_and_resets():
    base, _ = _lossless_policy_pair()
    # The optional modules are constructed only from the corresponding config,
    # so build a second policy with the temporal path active for this check.
    kwargs = dict(
        max_gap_slots=2,
        use_dedicated_visual_gap_observer=True,
        use_temporal_gap_geometry_observer=True,
        temporal_gap_course_slots=2,
        temporal_gap_history_steps=4,
        belief_fusion_alpha=0.0,
    )
    temporal = _policy(**kwargs)
    temporal.use_belief_residual_adapter = True
    base.eval(); temporal.eval()
    generator = torch.Generator().manual_seed(821)
    # Copy the common model_25000-compatible backbone into the temporal model.
    shared = {
        name: value for name, value in base.state_dict().items()
        if name in temporal.state_dict()
        and temporal.state_dict()[name].shape == value.shape
    }
    temporal.load_state_dict(shared, strict=False)
    for _ in range(3):
        observation = torch.randn(2, 48 + 48 * 64, generator=generator)
        base_action = base.act_inference(observation.clone())
        temporal_action = temporal.act_inference(observation.clone())
        assert torch.equal(base_action, temporal_action)
    assert temporal._temporal_history_valid_state.sum() > 0
    dones = torch.tensor([False, True])
    temporal.reset(dones)
    assert torch.count_nonzero(
        temporal._temporal_history_valid_state[dones]
    ) == 0


def test_capture_targets_ignore_unavailable_rollout_history():
    algorithm = MultiGapDistillationTPPO.__new__(MultiGapDistillationTPPO)
    algorithm.control_dt = 0.02
    algorithm.teacher_height_scan_min_x = -0.5
    algorithm.teacher_height_scan_max_x = 1.5
    algorithm.visual_gap_label_min_x = 0.15
    algorithm.visual_gap_label_max_x = 1.5
    # At each current step the delivered image is two control steps old.
    # The first two sequence entries therefore have pixels but no matching
    # geometry stored in this minibatch and must not receive invented labels.
    geometry = torch.zeros(4, 1, 3, 7)
    geometry[..., 0, 0] = -0.2
    geometry[..., 0, 2] = 0.3
    geometry[..., 1, 0] = 0.9
    geometry[..., 1, 2] = 1.4
    geometry[..., 2, 0] = 1.8
    geometry[..., 2, 2] = 2.3
    targets = SimpleNamespace(
        gap_geometry_gt=geometry,
        gap_valid_gt=torch.ones(4, 1, 3, dtype=torch.bool),
        gap_future_gt=torch.ones(4, 1, 3, dtype=torch.bool),
        depth_frame_age=torch.full((4, 1, 1), 0.04),
        episode_step=torch.arange(4).reshape(4, 1, 1),
    )
    capture_geometry, active, label_available = (
        algorithm._camera_capture_targets(targets)
    )
    assert not label_available[:2].any()
    assert label_available[2:].all()
    # Gap 0's near edge is behind the camera and is now a memory target, not
    # an impossible current-image target. Gap 1 is the sole visual object.
    assert active[2, 0].tolist() == [False, True, False]
    torch.testing.assert_close(capture_geometry[2], geometry[0])


def test_course_supervision_follows_gap2_after_gap1_retirement():
    geometry = torch.tensor([[[
        [-0.8, 0.0, -0.4, 0.0, 0.4, 0.6, 0.0],
        [0.1, 0.0, 0.5, 0.0, 0.4, 0.6, 0.0],
    ]]])
    valid = torch.ones(1, 1, 2, dtype=torch.bool)
    future = torch.tensor([[[False, True]]])
    # Local slot zero is now physical Gap2; slot one is a tombstone.
    course_index = torch.tensor([[[1, -1]]])
    aligned, known, active, visible = (
        MultiGapDistillationTPPO._course_targets_for_slots(
            geometry, valid, future, future, course_index,
        )
    )
    torch.testing.assert_close(aligned[..., 0, :], geometry[..., 1, :])
    assert active.tolist() == [[[True, False]]]
    assert torch.equal(known, active) and torch.equal(visible, active)
    assert torch.count_nonzero(aligned[..., 1, :]) == 0
    prediction = aligned.clone().requires_grad_(True)
    with torch.no_grad():
        prediction[..., 0, 0] += 0.1
        prediction[..., 1, 0] = 10.0
    error = (prediction[..., (0, 2)] - aligned[..., (0, 2)]).square().mean(-1)
    loss = MultiGapDistillationTPPO._valid_mean(error, active)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(0.005))
    assert prediction.grad[..., 0, 0].item() > 0.0
    assert torch.count_nonzero(prediction.grad[..., 1, :]) == 0


def test_course_supervision_masks_unknown_ids_and_preserves_unshifted_slots():
    geometry = torch.arange(28, dtype=torch.float32).reshape(2, 2, 7)
    valid = torch.ones(2, 2, dtype=torch.bool)
    indices = torch.tensor([[0, 1], [-1, 2]])
    aligned, known, active, visible = (
        MultiGapDistillationTPPO._course_targets_for_slots(
            geometry, valid, valid, valid, indices,
        )
    )
    torch.testing.assert_close(aligned[0], geometry[0])
    assert known.tolist() == [[True, True], [False, False]]
    assert torch.equal(known, active) and torch.equal(known, visible)
    assert torch.count_nonzero(aligned[1]) == 0


def test_visibility_loss_balances_classes_independently_per_slot():
    values = torch.tensor([
        [1.0, 5.0],
        [3.0, 7.0],
        [9.0, 9.0],
    ])
    targets = torch.tensor([
        [True, False],
        [False, False],
        [False, False],
    ])
    valid = torch.tensor([
        [True, True],
        [True, True],
        [False, False],
    ])
    # Slot 0: mean(mean positive=1, mean negative=3)=2.
    # Slot 1: no positives, mean negative=6. Overall mean is 4.
    loss = MultiGapDistillationTPPO._balanced_binary_mean(
        values, targets, valid
    )
    torch.testing.assert_close(loss, torch.tensor(4.0))


def test_takeoff_tail_loss_balances_each_course_gap_and_edge():
    values = torch.tensor([
        [[1.0, 10.0], [4.0, 40.0]],
        [[2.0, 20.0], [5.0, 50.0]],
        [[100.0, 30.0], [6.0, 60.0]],
    ], requires_grad=True)
    valid = torch.ones(3, 2, dtype=torch.bool)
    course_index = torch.tensor([[0, 1], [0, 1], [0, 1]])

    loss = MultiGapDistillationTPPO._grouped_tail_mean(
        values, valid, course_index, num_course_gaps=2,
        tail_fraction=0.2,
    )

    # One upper-tail value from each of Gap1-near, Gap1-far, Gap2-near and
    # Gap2-far: (100 + 30 + 6 + 60) / 4.
    torch.testing.assert_close(loss, torch.tensor(49.0))
    loss.backward()
    assert values.grad[2, 0, 0] > 0.0
    assert values.grad[2, 0, 1] > 0.0
    assert values.grad[2, 1, 0] > 0.0
    assert values.grad[2, 1, 1] > 0.0
    assert torch.count_nonzero(values.grad[:2]) == 0


def test_takeoff_tail_loss_can_emphasize_physical_gap1():
    values = torch.tensor([
        [[100.0, 30.0], [6.0, 60.0]],
    ])
    valid = torch.ones(1, 2, dtype=torch.bool)
    course_index = torch.tensor([[0, 1]])
    loss = MultiGapDistillationTPPO._grouped_tail_mean(
        values, valid, course_index, num_course_gaps=2,
        tail_fraction=1.0, gap1_weight=3.0,
    )
    # Gap1's two edge groups each carry weight three; Gap2 groups weight one.
    torch.testing.assert_close(loss, torch.tensor(57.0))


def test_takeoff_event_mask_respects_transitions_and_padding():
    airborne = torch.tensor([
        [[False], [False]],
        [[True], [True]],
        [[True], [False]],
        [[False], [True]],
    ])
    masks = torch.tensor([
        [True, True],
        [True, True],
        [True, False],
        [False, False],
    ])
    rising = MultiGapDistillationTPPO._airborne_rising_mask(
        airborne, masks
    )
    assert rising.tolist() == [
        [False, False],
        [True, True],
        [False, False],
        [False, False],
    ]


def test_course_order_hinge_penalizes_swapped_geometry_only():
    valid = torch.ones(1, 2, dtype=torch.bool)
    course_index = torch.tensor([[0, 1]])
    ordered = torch.tensor([
        [[0.2, 0.0, 0.6, 0.0, 0.4, 0.0, 0.0],
         [0.9, 0.0, 1.3, 0.0, 0.4, 0.0, 0.0]],
    ])
    swapped = ordered.flip(-2).clone().requires_grad_(True)

    zero_loss = MultiGapDistillationTPPO._course_order_hinge(
        ordered, valid, course_index, platform_margin=0.25,
    )
    swap_loss = MultiGapDistillationTPPO._course_order_hinge(
        swapped, valid, course_index, platform_margin=0.25,
    )

    torch.testing.assert_close(zero_loss, torch.tensor(0.0))
    torch.testing.assert_close(swap_loss, torch.tensor(1.35 ** 2))
    swap_loss.backward()
    assert swapped.grad.abs().sum() > 0.0


def test_critical_weighted_mean_can_exclude_anchor_on_critical_steps():
    values = torch.tensor([0.5, 9.0, 2.5])
    critical = torch.tensor([False, True, False])
    loss = CriticalEstimatorTPPO._weighted_mean(
        values, critical, critical_weight=0.0
    )
    torch.testing.assert_close(loss, torch.tensor(1.5))


def test_critical_weighted_mean_shape_mismatch_fails_closed():
    try:
        CriticalEstimatorTPPO._weighted_mean(
            torch.zeros(3),
            torch.zeros(2, dtype=torch.bool),
            critical_weight=1.0,
        )
    except RuntimeError as error:
        assert "phases do not match recurrent action steps" in str(error)
    else:
        raise AssertionError("shape mismatch must fail closed")


def test_gap_propagation_translation_and_yaw():
    gap = torch.tensor([[[2.0, 0.0, 2.5, 0.0, 0.5, 0.6, 0.0]]])
    motion = torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]])
    propagated = MultiGapStudentPolicy.propagate_gap_geometry(gap, motion)
    torch.testing.assert_close(propagated[..., 0], torch.tensor([[1.5]]))
    torch.testing.assert_close(propagated[..., 2], torch.tensor([[2.0]]))

    quarter_turn = motion.clone()
    quarter_turn[..., 0] = 0.0
    quarter_turn[..., 5] = torch.pi / 2
    propagated = MultiGapStudentPolicy.propagate_gap_geometry(gap, quarter_turn)
    torch.testing.assert_close(
        propagated[..., 1], torch.tensor([[-2.0]]), atol=1e-6, rtol=0
    )


def test_bounded_spatial_gap_decode_is_two_dimensional_and_consistent():
    policy = _policy(
        max_gap_slots=2,
        use_spatial_visual_gap_head=True,
        bounded_spatial_gap_head=True,
    )
    raw = torch.zeros(1, 2, 8)
    raw[0, 0, 0] = 0.4
    raw[0, 0, 1] = 0.3
    raw[0, 0, 4] = -0.2
    raw[0, 0, 6] = 0.25
    raw[0, 0, 7] = 2.0
    geometry, confidence = policy._decode_visual_gaps(
        torch.zeros(1, 16), raw
    )
    near = geometry[0, 0, :2]
    far = geometry[0, 0, 2:4]
    width = geometry[0, 0, 4]
    heading = geometry[0, 0, 6]
    expected_far = near + width * torch.stack((
        torch.cos(heading), torch.sin(heading)
    ))
    torch.testing.assert_close(far, expected_far)
    assert near[1].abs() > 0.0
    assert heading.abs() > 0.0
    assert -0.5 <= near[0] <= 2.5
    assert 0.2 <= width <= 0.9
    torch.testing.assert_close(
        confidence[0, 0], torch.sigmoid(torch.tensor(2.0))
    )


def test_command_motion_uses_observation_scaling_for_short_propagation():
    torch.manual_seed(14)
    policy = _policy(
        use_command_ego_motion=True,
        command_obs_scale_x=2.0,
        command_obs_scale_y=2.0,
        control_dt=0.02,
    )
    obs = torch.zeros(2, 48 + 48 * 64)
    # Command observations are normalized by [2, 2, 0.25]. A physical
    # 1.65 m/s forward command is therefore stored as 3.3.
    obs[:, 9] = 3.3
    with torch.no_grad():
        policy.act_inference(obs)
    used_motion = policy.get_auxiliary_predictions()["propagation_ego_motion"]
    torch.testing.assert_close(
        used_motion[:, 0], torch.full((2,), 0.033), atol=1e-6, rtol=0
    )


def test_learned_motion_forward_scale_calibrates_only_dx():
    policy = _policy(
        use_command_ego_motion=False,
        use_kinematic_ego_motion=False,
        learned_ego_motion_forward_scale=1.04,
    )
    with torch.no_grad():
        for parameter in policy.ego_motion_head.parameters():
            parameter.zero_()
        policy.ego_motion_head.model[-1].bias[:6] = torch.tensor(
            [0.03, -0.01, 0.02, 0.1, -0.2, 0.05]
        )
        policy.act_inference(torch.zeros(1, 48 + 48 * 64))
    prediction = policy.get_auxiliary_predictions()
    torch.testing.assert_close(
        prediction["learned_ego_motion"][0],
        torch.tensor([0.03, -0.01, 0.02, 0.1, -0.2, 0.05]),
    )
    torch.testing.assert_close(
        prediction["propagation_ego_motion"][0],
        torch.tensor([0.0312, -0.01, 0.02, 0.1, -0.2, 0.05]),
    )


def test_gap_association_preserves_identity_when_visual_rank_changes():
    policy = _policy(
        analytic_gap_confidence_threshold=0.5,
        gap_association_distance_threshold=0.55,
    )
    memory = torch.zeros(1, 3, 7)
    memory[0, 0] = torch.tensor([
        -0.30, 0.0, 0.20, 0.0, 0.50, 0.65, 0.0
    ])
    memory_confidence = torch.tensor([[0.90, 0.0, 0.0]])
    visual = torch.zeros_like(memory)
    # Detector ranks are local. Gap 1 remains visual slot 0 while newly seen
    # Gap 2 is visual slot 1 and must become a new persistent object.
    visual[0, 0] = torch.tensor([
        -0.27, 0.0, 0.23, 0.0, 0.50, 0.65, 0.0
    ])
    visual[0, 1] = torch.tensor([
        1.23, 0.0, 1.73, 0.0, 0.50, 0.65, 0.0
    ])
    confidence = torch.tensor([[0.95, 0.92, 0.01]])
    write = confidence > 0.5

    gap, fused_confidence, written = policy.associate_gap_candidates(
        memory, memory_confidence, visual, confidence, write
    )
    torch.testing.assert_close(gap[0, :2, 0], torch.tensor([-0.27, 1.23]))
    torch.testing.assert_close(fused_confidence[0, :2], torch.tensor([0.95, 0.92]))
    assert written[0, :2].all()

    # Once Gap 1 has retired, the detector promotes Gap 2 to visual slot 0.
    # It must update the same physical memory object, not duplicate Gap 2.
    retired_memory = gap.clone()
    retired_confidence = fused_confidence.clone()
    retired_memory[0, 0] = 0.0
    retired_confidence[0, 0] = 0.0
    visual.fill_(0.0)
    visual[0, 0] = torch.tensor([
        1.05, 0.0, 1.55, 0.0, 0.50, 0.65, 0.0
    ])
    confidence = torch.tensor([[0.96, 0.01, 0.01]])
    gap, fused_confidence, _ = policy.associate_gap_candidates(
        retired_memory,
        retired_confidence,
        visual,
        confidence,
        confidence > 0.5,
    )
    active = fused_confidence > policy.memory_valid_threshold
    assert active.sum() == 1
    torch.testing.assert_close(gap[0, 0, 0], torch.tensor(1.05))


def test_gap_association_does_not_merge_adjacent_gaps_one_metre_apart():
    policy = _policy(gap_association_distance_threshold=0.55)
    memory = torch.zeros(1, 3, 7)
    memory[0, 0, [0, 2, 4, 5]] = torch.tensor([-0.2, 0.3, 0.5, 0.6])
    memory_confidence = torch.tensor([[0.9, 0.0, 0.0]])
    visual = torch.zeros_like(memory)
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([1.3, 1.8, 0.5, 0.6])
    visual_confidence = torch.tensor([[0.9, 0.0, 0.0]])
    gap, confidence, _ = policy.associate_gap_candidates(
        memory,
        memory_confidence,
        visual,
        visual_confidence,
        visual_confidence > 0.5,
    )
    active = confidence > policy.memory_valid_threshold
    assert active.sum() == 2
    torch.testing.assert_close(gap[0, :2, 0], torch.tensor([-0.2, 1.3]))


def test_gap_association_can_keep_first_reliable_measurement():
    policy = _policy(
        gap_association_distance_threshold=0.55,
        update_matched_gap_memory=False,
    )
    memory = torch.zeros(1, 3, 7)
    memory[0, 0, [0, 2, 4, 5]] = torch.tensor([0.9, 1.4, 0.5, 0.6])
    memory_confidence = torch.tensor([[0.9, 0.0, 0.0]])
    visual = memory.clone()
    visual[0, 0, 0] = 1.2
    visual[0, 0, 2] = 1.7
    visual_confidence = torch.tensor([[0.95, 0.0, 0.0]])
    gap, confidence, written = policy.associate_gap_candidates(
        memory,
        memory_confidence,
        visual,
        visual_confidence,
        visual_confidence > 0.8,
    )
    torch.testing.assert_close(gap, memory)
    torch.testing.assert_close(confidence[0, 0], torch.tensor(0.95))
    assert written[0, 0]


def test_gap_association_can_reanchor_translation_without_changing_shape():
    policy = _policy(
        update_matched_gap_memory=False,
        correct_matched_gap_translation=True,
        matched_gap_translation_gain=1.0,
        matched_gap_translation_max_innovation=0.21,
    )
    memory = torch.zeros(1, 3, 7)
    memory[0, 0, [0, 2, 4, 5]] = torch.tensor([0.9, 1.55, 0.65, 0.7])
    memory_confidence = torch.tensor([[0.9, 0.0, 0.0]])
    visual = torch.zeros_like(memory)
    # The new range anchor is 20 cm closer, while its apparent near-field
    # width/depth are deliberately corrupted by pitch.
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([0.7, 1.1, 0.4, 0.3])
    confidence = torch.tensor([[0.95, 0.0, 0.0]])
    gap, fused_confidence, written = policy.associate_gap_candidates(
        memory, memory_confidence, visual, confidence, confidence > 0.8
    )
    torch.testing.assert_close(
        gap[0, 0, [0, 2, 4, 5]],
        torch.tensor([0.7, 1.35, 0.65, 0.7]),
    )
    torch.testing.assert_close(fused_confidence[0, 0], torch.tensor(0.95))
    assert written[0, 0]


def test_two_frame_confirmation_rejects_single_frame_identity():
    policy = _policy(
        max_gap_slots=2,
        confirm_new_gap_with_two_frames=True,
        use_regular_gap_prior=True,
        regular_gap_spacing=1.0,
        regular_gap_width=0.4,
        regular_gap_prior_confidence=0.7,
    )
    memory = torch.zeros(1, 2, 7)
    confidence = torch.zeros(1, 2)
    visual = torch.zeros_like(memory)
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([0.8, 1.2, 0.4, 0.6])
    visual_confidence = torch.tensor([[0.95, 0.0]])

    tentative, tentative_confidence, _ = policy.associate_gap_candidates(
        memory, confidence, visual, visual_confidence,
        visual_confidence > 0.8,
    )
    assert tentative_confidence[0, 0] < 0.0
    assert not (tentative_confidence > policy.memory_valid_threshold).any()
    # A tentative one-frame object cannot seed a downstream regular prior.
    _, uncompleted_confidence = policy.complete_regular_gap_objects(
        tentative, tentative_confidence
    )
    torch.testing.assert_close(uncompleted_confidence, tentative_confidence)

    confirmed, confirmed_confidence, _ = policy.associate_gap_candidates(
        tentative, tentative_confidence, visual, visual_confidence,
        visual_confidence > 0.8,
    )
    assert confirmed_confidence[0, 0] > policy.memory_valid_threshold
    completed, completed_confidence = policy.complete_regular_gap_objects(
        confirmed, confirmed_confidence
    )
    torch.testing.assert_close(completed[0, 1, 0], torch.tensor(2.2))
    torch.testing.assert_close(completed_confidence[0, 1], torch.tensor(0.7))

    # If the next delivered frame does not repeat the candidate, confirmation
    # continuity is broken and the tentative reservation is released.
    expired, expired_confidence, _ = policy.associate_gap_candidates(
        tentative, tentative_confidence, torch.zeros_like(visual),
        torch.zeros_like(visual_confidence),
        torch.zeros_like(visual_confidence, dtype=torch.bool),
        visual_frame_mask=torch.ones(1, dtype=torch.bool),
    )
    assert not (expired_confidence != 0.0).any()
    assert not expired.abs().any()


def test_two_gap_belief_survives_gap1_retirement_with_monotonic_identity():
    policy = _policy(
        max_gap_slots=2,
        use_regular_gap_prior=True,
        regular_gap_spacing=1.0,
        regular_gap_width=0.4,
        regular_gap_prior_confidence=0.7,
        gap_retire_far_x=-0.1,
        update_matched_gap_memory=False,
    )
    geometry = torch.zeros(1, 2, 7)
    geometry[0, 0, [0, 2, 4, 5]] = torch.tensor([-0.55, -0.11, 0.44, 0.6])
    geometry[0, 1, [0, 2, 4, 5]] = torch.tensor([0.89, 1.29, 0.40, 0.6])
    confidence = torch.tensor([[0.92, 0.70]])
    gap2_before = geometry[0, 1].clone()

    retired, retired_confidence, retired_mask = (
        policy.retire_passed_gap_objects(geometry, confidence)
    )
    assert retired_mask.sum() == 1
    # Gap 2 changes only its local actor rank (slot 1 -> slot 0). Its belief
    # and absolute course identity remain unchanged.
    torch.testing.assert_close(retired[0, 0], gap2_before)
    torch.testing.assert_close(retired_confidence[0, 0], torch.tensor(0.70))
    assert retired_confidence[0, 1] <= -1.5
    retired_count = (retired_confidence <= -1.5).sum(dim=-1, keepdim=True)
    gap2_course_index = retired_count + torch.zeros_like(retired_count)
    torch.testing.assert_close(gap2_course_index, torch.tensor([[1]]))

    # The two-Gap course has no unassigned identity left, so completion cannot
    # manufacture Gap 3 after Gap 1 retires.
    completed, completed_confidence = policy.complete_regular_gap_objects(
        retired, retired_confidence
    )
    torch.testing.assert_close(completed, retired)
    torch.testing.assert_close(completed_confidence, retired_confidence)

    # A late shifted Gap-1 candidate cannot consume the retirement tombstone
    # or overwrite the persistent Gap-2 identity.
    visual = torch.zeros_like(completed)
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([0.2, 0.6, 0.4, 0.6])
    visual_confidence = torch.tensor([[0.99, 0.0]])
    after_late_frame, after_confidence, written = policy.associate_gap_candidates(
        completed, completed_confidence, visual, visual_confidence,
        visual_confidence > 0.8,
    )
    torch.testing.assert_close(after_late_frame, completed)
    torch.testing.assert_close(after_confidence, completed_confidence)
    assert not written.any()


def test_retirement_is_edge_triggered_and_requires_crossing_dynamics():
    policy = _policy(
        max_gap_slots=2,
        gap_retire_far_x=-0.1,
        gap_retire_after_first_far_x=-0.02,
    )
    previous = torch.zeros(2, 2, 7)
    previous[:, 0, [0, 2, 4]] = torch.tensor([-0.40, 0.0, 0.4])
    # Both rows have already retired Gap 1; slot 1 is its immutable tombstone.
    previous[:, 1, [0, 2, 4]] = torch.tensor([-1.0, -0.6, 0.4])
    current = previous.clone()
    current[:, 0, [0, 2]] -= 0.04
    confidence = torch.tensor([[0.9, -2.0], [0.9, -2.0]])

    retired, retired_confidence, retired_mask = (
        policy.retire_passed_gap_objects(
            current,
            confidence,
            previous_geometry=previous,
            previous_confidence=confidence,
            retirement_event_mask=torch.tensor([True, False]),
        )
    )
    assert retired_mask[0, 0]
    assert (retired_confidence[0] <= -1.5).all()
    assert not retired_mask[1].any()
    assert retired_confidence[1, 0] > policy.memory_valid_threshold

    # Becoming dynamically valid later must not retroactively retire a track
    # whose actual threshold-crossing event lacked passage evidence.
    later = current[1:2].clone()
    later[:, 0, [0, 2]] -= 0.04
    kept, kept_confidence, late_mask = policy.retire_passed_gap_objects(
        later,
        retired_confidence[1:2],
        previous_geometry=current[1:2],
        previous_confidence=retired_confidence[1:2],
        retirement_event_mask=torch.tensor([True]),
    )
    assert not late_mask.any()
    assert kept_confidence[0, 0] > policy.memory_valid_threshold
    torch.testing.assert_close(kept[0, 0], later[0, 0])

    # Gap 1 does not require the later-course dynamics gate: it must retire
    # monotonically so the already tracked Gap 2 becomes actor slot 0.
    first_previous = torch.zeros(1, 2, 7)
    first_previous[0, 0, [0, 2, 4]] = torch.tensor([-0.48, -0.08, 0.4])
    first_previous[0, 1, [0, 2, 4]] = torch.tensor([0.9, 1.3, 0.4])
    first_current = first_previous.clone()
    first_current[:, :, [0, 2]] -= 0.04
    first_confidence = torch.tensor([[0.9, 0.8]])
    first_retired, first_confidence_out, first_mask = (
        policy.retire_passed_gap_objects(
            first_current,
            first_confidence,
            previous_geometry=first_previous,
            previous_confidence=first_confidence,
            retirement_event_mask=torch.tensor([False]),
        )
    )
    assert first_mask[0, 0]
    assert first_confidence_out[0, 0] > policy.memory_valid_threshold
    torch.testing.assert_close(first_retired[0, 0], first_current[0, 1])


def test_final_two_gap_identity_is_held_until_reset():
    policy = _policy(
        max_gap_slots=2,
        max_course_gaps=2,
        hold_final_gap_until_reset=True,
        gap_retire_after_first_far_x=-0.02,
    )
    previous = torch.zeros(1, 2, 7)
    previous[0, 0, [0, 2, 4]] = torch.tensor([-0.40, 0.0, 0.4])
    previous[0, 1, [0, 2, 4]] = torch.tensor([-1.0, -0.6, 0.4])
    current = previous.clone()
    current[:, 0, [0, 2]] -= 0.04
    confidence = torch.tensor([[0.9, -2.0]])
    held, held_confidence, retired = policy.retire_passed_gap_objects(
        current,
        confidence,
        previous_geometry=previous,
        previous_confidence=confidence,
        retirement_event_mask=torch.tensor([True]),
    )
    assert not retired.any()
    torch.testing.assert_close(held, current)
    torch.testing.assert_close(held_confidence, confidence)


def test_two_gap_identity_invariants_hold_for_128_random_sequences():
    torch.manual_seed(814)
    policy = _policy(
        max_gap_slots=2,
        max_course_gaps=2,
        use_regular_gap_prior=True,
        regular_gap_prior_confidence=0.7,
        gap_retire_far_x=-0.1,
        update_matched_gap_memory=False,
    )
    batch_size = 128
    geometry = torch.zeros(batch_size, 2, 7)
    gap1_width = 0.3 + 0.2 * torch.rand(batch_size)
    gap1_far = -0.11 - 0.2 * torch.rand(batch_size)
    gap2_width = 0.3 + 0.2 * torch.rand(batch_size)
    gap2_near = 0.65 + 0.5 * torch.rand(batch_size)
    geometry[:, 0, 0] = gap1_far - gap1_width
    geometry[:, 0, 2] = gap1_far
    geometry[:, 0, 4] = gap1_width
    geometry[:, 0, 5] = 0.6
    geometry[:, 1, 0] = gap2_near
    geometry[:, 1, 2] = gap2_near + gap2_width
    geometry[:, 1, 4] = gap2_width
    geometry[:, 1, 5] = 0.6
    confidence = torch.stack((
        0.8 + 0.19 * torch.rand(batch_size),
        0.7 + 0.29 * torch.rand(batch_size),
    ), dim=-1)
    gap2_before = geometry[:, 1].clone()

    retired, retired_confidence, retired_mask = (
        policy.retire_passed_gap_objects(geometry, confidence)
    )
    assert retired_mask[:, 0].all() and not retired_mask[:, 1].any()
    torch.testing.assert_close(retired[:, 0], gap2_before)
    assert (retired_confidence[:, 0] > policy.memory_valid_threshold).all()
    assert (retired_confidence[:, 1] <= -1.5).all()

    completed, completed_confidence = policy.complete_regular_gap_objects(
        retired, retired_confidence
    )
    torch.testing.assert_close(completed, retired)
    torch.testing.assert_close(completed_confidence, retired_confidence)

    late_visual = torch.zeros_like(completed)
    late_visual[:, 0, 0] = 0.2 + 0.2 * torch.rand(batch_size)
    late_visual[:, 0, 2] = late_visual[:, 0, 0] + 0.4
    late_visual[:, 0, 4] = 0.4
    late_visual[:, 0, 5] = 0.6
    late_confidence = torch.zeros(batch_size, 2)
    late_confidence[:, 0] = 0.99
    after, after_confidence, written = policy.associate_gap_candidates(
        completed, completed_confidence, late_visual, late_confidence,
        late_confidence > 0.8,
    )
    torch.testing.assert_close(after, completed)
    # A severely shifted interval may overlap Gap 2 and refresh only its
    # confidence, but it cannot alter geometry, allocate a new course index,
    # or consume the retired Gap-1 tombstone.
    assert (after_confidence[:, 0] > policy.memory_valid_threshold).all()
    assert (after_confidence[:, 1] <= -1.5).all()
    assert (after_confidence > policy.memory_valid_threshold).sum(dim=-1).eq(1).all()


def test_matched_translation_rejects_flight_and_large_innovation():
    policy = _policy(
        update_matched_gap_memory=False,
        correct_matched_gap_translation=True,
        matched_gap_translation_max_innovation=0.2,
        matched_gap_translation_gain=0.5,
        matched_gap_translation_hold_near_x=0.5,
    )
    memory = torch.zeros(1, 3, 7)
    memory[0, 0, [0, 2, 4, 5]] = torch.tensor([0.9, 1.3, 0.4, 0.6])
    memory_confidence = torch.tensor([[0.9, 0.0, 0.0]])
    visual = memory.clone()
    visual_confidence = torch.tensor([[0.99, 0.0, 0.0]])

    # Even a geometrically consistent frame only refreshes confidence during
    # flight; the propagated interval remains the belief owner.
    visual[0, 0, 0] = 1.0
    visual[0, 0, 2] = 1.4
    held, _, _ = policy.associate_gap_candidates(
        memory, memory_confidence, visual, visual_confidence,
        visual_confidence > 0.8,
        translation_update_mask=torch.zeros(1, 3, dtype=torch.bool),
    )
    torch.testing.assert_close(held, memory)

    # Stable contact does not admit a catastrophic 30 cm innovation either.
    visual[0, 0, 0] = 1.2
    visual[0, 0, 2] = 1.6
    rejected, _, _ = policy.associate_gap_candidates(
        memory, memory_confidence, visual, visual_confidence,
        visual_confidence > 0.8,
        translation_update_mask=torch.ones(1, 3, dtype=torch.bool),
    )
    torch.testing.assert_close(rejected, memory)


def test_regular_gap_prior_completes_slots_and_real_measurement_replaces_prior():
    policy = _policy(
        use_regular_gap_prior=True,
        regular_gap_spacing=1.0,
        regular_gap_width=0.55,
        regular_gap_prior_confidence=0.25,
        update_matched_gap_memory=False,
        correct_matched_gap_translation=True,
    )
    geometry = torch.zeros(1, 3, 7)
    geometry[0, 0, [0, 2, 4, 5]] = torch.tensor([0.8, 1.4, 0.6, 0.7])
    confidence = torch.tensor([[0.9, 0.0, 0.0]])
    completed, completed_confidence = policy.complete_regular_gap_objects(
        geometry, confidence
    )
    torch.testing.assert_close(
        completed[0, :, 0], torch.tensor([0.8, 2.4, 3.95])
    )
    torch.testing.assert_close(
        completed_confidence[0], torch.tensor([0.9, 0.25, 0.25])
    )

    visual = torch.zeros_like(completed)
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([2.35, 3.0, 0.65, 0.5])
    visual_confidence = torch.tensor([[0.95, 0.0, 0.0]])
    updated, updated_confidence, _ = policy.associate_gap_candidates(
        completed,
        completed_confidence,
        visual,
        visual_confidence,
        visual_confidence > 0.8,
    )
    # The real Gap-2 observation confirms this identity and applies only the
    # configured 0.5-gain common translation. Its one-frame width/depth may
    # not bypass the innovation gate and replace conservative history.
    torch.testing.assert_close(
        updated[0, 1, [0, 2, 4, 5]],
        torch.tensor([2.375, 2.925, 0.55, 0.7]),
    )
    torch.testing.assert_close(updated_confidence[0, 1], torch.tensor(0.95))


def test_regular_gap_prior_confidence_remains_actor_visible():
    policy = _policy(
        use_regular_gap_prior=True,
        regular_gap_prior_confidence=0.70,
        memory_confidence_decay=0.996,
    )
    confidence = torch.tensor([[0.95, 0.70, 0.69]])
    for _ in range(100):
        confidence = policy.decay_gap_confidence(confidence)
    torch.testing.assert_close(
        confidence, torch.full_like(confidence, 0.70)
    )


def test_fixed_course_prior_initializes_two_gaps_without_oracle_input():
    policy = _policy(
        max_gap_slots=3,
        max_course_gaps=2,
        use_regular_gap_prior=True,
        regular_gap_first_near=2.1,
        regular_gap_width=0.4,
        regular_gap_spacing=1.0,
        regular_gap_depth=0.6,
        regular_gap_prior_confidence=0.7,
    )
    geometry, confidence = policy.complete_regular_gap_objects(
        torch.zeros(2, 3, 7), torch.zeros(2, 3)
    )
    torch.testing.assert_close(
        geometry[:, :2, 0], torch.tensor([[2.1, 3.5], [2.1, 3.5]])
    )
    torch.testing.assert_close(
        geometry[:, :2, 2], torch.tensor([[2.5, 3.9], [2.5, 3.9]])
    )
    torch.testing.assert_close(confidence[:, :2], torch.full((2, 2), 0.7))
    assert not confidence[:, 2].any()


def test_gap_association_overlap_prevents_near_field_duplicate():
    policy = _policy(
        gap_association_distance_threshold=0.55,
        gap_association_min_overlap=0.05,
        update_matched_gap_memory=False,
    )
    memory = torch.zeros(1, 3, 7)
    memory[0, 0, [0, 2, 4, 5]] = torch.tensor([0.88, 1.54, 0.66, 0.6])
    memory_confidence = torch.tensor([[0.48, 0.0, 0.0]])
    visual = torch.zeros_like(memory)
    # Both edges have drifted enough that the old max-edge test rejects the
    # match, but the intervals overlap by 0.414 m and describe the same Gap.
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([1.126, 1.897, 0.771, 0.6])
    visual_confidence = torch.tensor([[0.99, 0.0, 0.0]])
    gap, confidence, written = policy.associate_gap_candidates(
        memory,
        memory_confidence,
        visual,
        visual_confidence,
        visual_confidence > 0.8,
    )
    active = confidence > policy.memory_valid_threshold
    assert active.sum() == 1
    torch.testing.assert_close(gap, memory)
    torch.testing.assert_close(confidence[0, 0], torch.tensor(0.99))
    assert written[0, 0]


def test_gap_association_requires_platform_before_new_identity():
    policy = _policy(
        gap_association_distance_threshold=0.55,
        gap_association_min_overlap=0.05,
        gap_new_object_min_platform=0.4,
        update_matched_gap_memory=False,
    )
    memory = torch.zeros(1, 3, 7)
    memory[0, 0, [0, 2, 4, 5]] = torch.tensor([0.52, 0.97, 0.45, 0.6])
    memory_confidence = torch.tensor([[0.9, 0.0, 0.0]])
    visual = torch.zeros_like(memory)
    visual_confidence = torch.tensor([[0.99, 0.0, 0.0]])

    # A wide, shifted near-field detection starts only 8 cm beyond the known
    # far edge. It is neither a match nor evidence for a distinct Gap.
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([1.05, 1.79, 0.74, 0.6])
    gap, confidence, written = policy.associate_gap_candidates(
        memory, memory_confidence, visual, visual_confidence,
        visual_confidence > 0.8,
    )
    assert (confidence > policy.memory_valid_threshold).sum() == 1
    torch.testing.assert_close(gap, memory)
    assert not written.any()

    # Once a later observation is separated by a real platform, it is a new
    # identity and may occupy the second slot.
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([1.45, 1.95, 0.50, 0.6])
    gap, confidence, written = policy.associate_gap_candidates(
        memory, memory_confidence, visual, visual_confidence,
        visual_confidence > 0.8,
    )
    assert (confidence > policy.memory_valid_threshold).sum() == 2
    torch.testing.assert_close(gap[0, 1, 0], torch.tensor(1.45))
    assert written[0, 1]


def test_visual_rank_cannot_skip_course0_and_overwrite_course1():
    policy = _policy(
        max_gap_slots=2,
        max_course_gaps=2,
        update_matched_gap_memory=False,
        correct_matched_gap_translation=True,
        matched_gap_translation_max_innovation=0.2,
    )
    memory = torch.zeros(1, 2, 7)
    memory[0, 0, [0, 2, 4, 5]] = torch.tensor([0.0, 0.4, 0.4, 0.6])
    memory[0, 1, [0, 2, 4, 5]] = torch.tensor([1.4, 1.8, 0.4, 0.6])
    confidence = torch.tensor([[0.9, 0.8]])
    visual = torch.zeros_like(memory)
    # This rank-0 detection is close to course 1 but cannot be course 1 while
    # the earlier course 0 identity is still live and unmatched.
    visual[0, 0, [0, 2, 4, 5]] = torch.tensor([1.1, 1.5, 0.4, 0.6])
    visual_confidence = torch.tensor([[0.99, 0.0]])
    after, after_confidence, written = policy.associate_gap_candidates(
        memory,
        confidence,
        visual,
        visual_confidence,
        visual_confidence > 0.8,
        translation_update_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    torch.testing.assert_close(after, memory)
    torch.testing.assert_close(after_confidence, confidence)
    assert not written.any()


def test_multi_interval_bridge_exposes_three_visual_candidates():
    torch.manual_seed(18)
    policy = _policy(
        use_analytic_height_bridge=True,
        use_visual_height_bridge=True,
        use_spatial_visual_gap_interval_bridge=False,
        use_spatial_visual_gap_multi_interval_bridge=True,
        use_height_profile_gap_objects=True,
        stale_safe_by_depth_change=True,
        visual_height_frame_age=1.0e-6,
    )
    obs = torch.rand(1, 48 + 48 * 64)
    with torch.no_grad():
        final = policy.visual_gap_multi_interval_head.model[-1]
        final.weight.zero_()
        final.bias.zero_()
        final.bias[0::4] = 20.0
        # Three ordered, separated intervals in the decoder's metric range.
        target_near = torch.tensor([0.3, 1.2, 2.1])
        near_probability = (target_near + 0.5) / 3.0
        final.bias[1::4] = torch.logit(near_probability)
        final.bias[2::4] = torch.logit(torch.full((3,), (0.5 - 0.2) / 0.7))
        policy.act_inference(obs)
        policy.act_inference(obs + 0.01)
    prediction = policy.get_auxiliary_predictions()
    visual = prediction["visual_gap"]
    confidence = prediction["visual_confidence"]
    assert visual.shape == (1, 3, 7)
    assert confidence.shape == (1, 3)
    torch.testing.assert_close(
        visual[0, :, 0], target_near, atol=1.0e-5, rtol=0
    )
    assert (confidence > 0.99).all()


def test_multi_interval_width_can_be_clamped_to_known_task_range():
    policy = _policy(
        use_spatial_visual_gap_interval_bridge=False,
        use_spatial_visual_gap_multi_interval_bridge=True,
        visual_gap_interval_width_offset=0.15,
        visual_gap_interval_min_width=0.3,
        visual_gap_interval_max_width=0.5,
    )
    final = policy.visual_gap_multi_interval_head.model[-1]
    with torch.no_grad():
        final.weight.zero_()
        final.bias.zero_()
        final.bias[2::4] = 20.0
    obs = torch.rand(2, 48 + 48 * 64)
    with torch.no_grad():
        policy.act_inference(obs)
    width = policy.get_auxiliary_predictions()["visual_gap"][..., 4]
    torch.testing.assert_close(width, torch.full_like(width, 0.5))


def test_interval_memory_min_width_preserves_far_edge():
    policy = _policy(
        use_spatial_visual_gap_interval_bridge=False,
        use_spatial_visual_gap_multi_interval_bridge=True,
        visual_gap_interval_min_width=0.3,
        visual_gap_interval_max_width=0.5,
        visual_gap_interval_memory_min_width=0.4,
    )
    final = policy.visual_gap_multi_interval_head.model[-1]
    target_near = 0.8
    raw_width = 0.3
    with torch.no_grad():
        final.weight.zero_()
        final.bias.zero_()
        final.bias[0::4] = 20.0
        final.bias[1::4] = torch.logit(torch.tensor(
            (target_near + 0.5) / 3.0
        ))
        final.bias[2::4] = torch.logit(torch.tensor(
            (raw_width - 0.2) / 0.7
        ))
        policy.act_inference(torch.rand(1, 48 + 48 * 64))
    visual = policy.get_auxiliary_predictions()["visual_gap"]
    torch.testing.assert_close(
        visual[..., 4], torch.full_like(visual[..., 4], 0.4),
        atol=1.0e-6, rtol=0,
    )
    torch.testing.assert_close(
        visual[..., 2], torch.full_like(visual[..., 2], target_near + raw_width),
        atol=1.0e-6, rtol=0,
    )
    torch.testing.assert_close(
        visual[..., 0], torch.full_like(visual[..., 0], target_near - 0.1),
        atol=1.0e-6, rtol=0,
    )


def test_analytic_height_reconstruction_matches_teacher_raster_convention():
    policy = _policy()
    gaps = torch.zeros(1, 3, 7)
    gaps[0, 0] = torch.tensor([
        0.15, 0.0, 0.85, 0.0, 0.70, 0.75, 0.0
    ])
    confidence = torch.tensor([[1.0, 0.0, 0.0]])
    base_height = torch.tensor([[0.31]])

    raster = policy.reconstruct_height_measurements(
        gaps, confidence, base_height
    ).reshape(1, 21, 11)
    flat_value = (0.31 - 0.2) * 5.0
    gap_value = (0.31 - 0.2 + 0.75) * 5.0
    expected = torch.full_like(raster, flat_value)
    expected[:, 7:14] = gap_value  # x = 0.2 through 0.8
    torch.testing.assert_close(raster, expected)


def test_policy_forward_builds_temporal_predictions_and_resets():
    torch.manual_seed(1)
    policy = _policy()
    obs = torch.rand(2, 48 + 48 * 64)
    with torch.no_grad():
        action = policy.act_inference(obs)
    assert action.shape == (2, 12)
    prediction = policy.get_auxiliary_predictions()
    assert prediction["ego_motion"].shape == (2, 6)
    assert prediction["motion_uncertainty"].shape == (2, 6)
    assert prediction["contact_probability"].shape == (2, 4)
    assert prediction["base_height"].shape == (2, 1)
    assert prediction["visual_gap"].shape == (2, 3, 7)
    assert prediction["raw_visual_confidence"].shape == (2, 3)
    assert prediction["propagated_gap"].shape == (2, 3, 7)
    assert prediction["propagated_gap_course_index"].shape == (2, 3)
    assert prediction["propagated_gap_course_index"].dtype == torch.long
    # Empty memory has no physical identity, regardless of visual detections.
    assert torch.all(prediction["propagated_gap_course_index"] == -1)
    assert prediction["reliability_gate"].shape == (2, 3)
    assert prediction["fused_gap"].shape == (2, 3, 7)
    assert prediction["terrain_latent"].shape == (2, 16)
    assert prediction["depth_terrain_residual"].shape == (2, 16)

    # RolloutStorage expects each recurrent state leaf to use [layers, B, D].
    assert policy.get_hidden_states().actor.gap_geometry.shape == (1, 2, 21)
    with torch.no_grad():
        policy.reset(torch.tensor([True, False]))
    assert torch.count_nonzero(policy._gap_geometry_state[:, 0]) == 0


def test_visual_height_profile_preserves_forward_rows_and_expands_laterally():
    torch.manual_seed(11)
    policy = _policy(
        use_analytic_height_bridge=True,
        use_visual_height_bridge=True,
        use_visual_height_profile_bridge=True,
    )
    obs = torch.rand(2, 48 + 48 * 64)
    with torch.no_grad():
        policy.act_inference(obs)
    prediction = policy.get_auxiliary_predictions()
    confidence = prediction["visual_height_confidence"].reshape(2, 21, 11)
    depth = prediction["visual_height_depth"].reshape(2, 21, 11)
    torch.testing.assert_close(
        confidence,
        confidence[..., :1].expand_as(confidence),
    )
    torch.testing.assert_close(depth, depth[..., :1].expand_as(depth))


def test_spatial_height_profile_preserves_step_batch_dimension():
    torch.manual_seed(15)
    policy = _policy(
        use_analytic_height_bridge=True,
        use_visual_height_bridge=True,
        use_spatial_visual_height_profile_bridge=True,
    )
    obs = torch.rand(2, 48 + 48 * 64)
    with torch.no_grad():
        policy.act_inference(obs)
    prediction = policy.get_auxiliary_predictions()
    assert prediction["visual_height_confidence"].shape == (2, 231)
    assert prediction["visual_height_depth"].shape == (2, 231)


def test_row_height_bridge_rejects_isolated_active_row():
    torch.manual_seed(17)
    policy = _policy(
        use_analytic_height_bridge=True,
        use_visual_height_bridge=True,
        use_spatial_visual_height_row_bridge=True,
        visual_height_min_row_run=2,
        visual_height_confidence_threshold=0.5,
    )
    obs = torch.rand(1, 48 + 48 * 64)
    with torch.no_grad():
        policy.visual_height_spatial_row_head.model[-1].weight.zero_()
        policy.visual_height_spatial_row_head.model[-1].bias[:21] = -20.0
        policy.visual_height_spatial_row_head.model[-1].bias[10] = 20.0
        policy.visual_height_spatial_row_head.model[-1].bias[21:] = 1.0
        policy.act_inference(obs)
    residual = policy.get_auxiliary_predictions()["visual_height_residual"]
    torch.testing.assert_close(residual, torch.zeros_like(residual))

    with torch.no_grad():
        policy.visual_height_spatial_row_head.model[-1].bias[11] = 20.0
        policy.act_inference(obs + 0.01)
    residual = policy.get_auxiliary_predictions()[
        "visual_height_residual"
    ].reshape(1, 21, 11)
    assert (residual[:, 10:12] > 0.0).all()


def test_height_profile_memory_refreshes_positive_and_keeps_visual_negative():
    torch.manual_seed(16)
    policy = _policy(
        use_analytic_height_bridge=True,
        use_visual_height_bridge=True,
        use_spatial_visual_height_profile_bridge=True,
        stale_safe_by_depth_change=True,
        visual_height_confidence_threshold=0.5,
        visual_height_frame_age=1.0e-6,
    )
    obs = torch.rand(1, 48 + 48 * 64)
    # The first delivered image is only a freshness reference: after a reset
    # the latency queue may still contain the preceding episode's last frame.
    with torch.no_grad():
        policy.act_inference(obs)
        assert not policy.get_auxiliary_predictions()[
            "height_memory_valid"
        ].bool().any()
        policy.visual_height_spatial_profile_head.model[-1].weight.zero_()
        policy.visual_height_spatial_profile_head.model[-1].bias[:21] = 20.0
        policy.visual_height_spatial_profile_head.model[-1].bias[21:] = 1.0
        policy.act_inference(obs + 0.01)
    positive_memory = policy.get_auxiliary_predictions()[
        "fused_height_residual"
    ].clone()
    assert positive_memory.max() > 0.0

    # A genuinely changed next image with zero confidence is an absence of a
    # new measurement. It must not clear the propagated Gap being crossed.
    with torch.no_grad():
        policy.visual_height_spatial_profile_head.model[-1].bias[:21] = -20.0
        policy.act_inference(obs + 0.02)
    retained_memory = policy.get_auxiliary_predictions()[
        "fused_height_residual"
    ]
    assert retained_memory.max() > 0.0

    # A later reliable positive replaces historical raster evidence.
    with torch.no_grad():
        policy.visual_height_spatial_profile_head.model[-1].bias[:21] = -20.0
        policy.visual_height_spatial_profile_head.model[-1].bias[10] = 20.0
        policy.act_inference(obs + 0.03)
    refreshed = policy.get_auxiliary_predictions()[
        "fused_height_residual"
    ].reshape(1, 21, 11)
    assert (refreshed[:, 10] > 0.0).all()
    assert (refreshed[:, 0] == 0.0).all()


def _audit_supervision(batch_size=2, is_new=True):
    geometry = torch.tensor(
        [
            [1.0, 0.0, 1.5, 0.0, 0.5, 0.6, 0.0],
            [2.5, 0.0, 3.0, 0.0, 0.5, 0.6, 0.0],
            [4.0, 0.0, 4.5, 0.0, 0.5, 0.6, 0.0],
        ]
    ).unsqueeze(0).expand(batch_size, -1, -1).clone()
    return {
        "depth_is_new": torch.full((batch_size, 1), is_new),
        "gap_geometry_gt": geometry,
        "gap_valid_gt": torch.ones(batch_size, 3, dtype=torch.bool),
        "gap_future_gt": torch.ones(batch_size, 3, dtype=torch.bool),
        "ego_motion_gt": torch.zeros(batch_size, 6),
    }


def test_stale_safe_uses_propagated_memory_on_repeated_frame():
    torch.manual_seed(2)
    policy = _policy()
    policy.configure_module_audit(stale_safe=True)
    obs = torch.rand(2, 48 + 48 * 64)

    policy.set_module_audit_supervision(_audit_supervision(is_new=True))
    with torch.no_grad():
        # Establish a previous image, then write on the first observable
        # change; a single initial frame cannot prove freshness by comparison.
        policy.act_inference(obs)
        policy.act_inference(obs + 0.005)
    policy.set_module_audit_supervision(_audit_supervision(is_new=False))
    with torch.no_grad():
        policy.act_inference(obs)
    prediction = policy.get_auxiliary_predictions()

    has_memory = (
        prediction["propagated_confidence"]
        > policy.memory_valid_threshold
    )
    torch.testing.assert_close(
        prediction["reliability_gate"][has_memory],
        torch.zeros_like(prediction["reliability_gate"][has_memory]),
    )
    torch.testing.assert_close(
        prediction["fused_gap"][has_memory],
        prediction["propagated_gap"][has_memory],
    )


def test_stale_safe_does_not_erase_memory_with_low_confidence_new_frame():
    torch.manual_seed(12)
    policy = _policy(
        analytic_gap_confidence_threshold=0.5,
        use_command_ego_motion=True,
        visual_gap_frame_age=1.0e-6,
    )
    policy.configure_module_audit(stale_safe=True)
    obs = torch.rand(2, 48 + 48 * 64)
    confidence_indices = slice(7, None, 8)

    # First real image confidently initializes every slot.
    with torch.no_grad():
        policy.visual_gap_head.model[-1].weight.zero_()
        for slot in range(policy.max_gap_slots):
            offset = slot * 8
            policy.visual_gap_head.model[-1].bias[offset + 0] = 0.8 + slot
            policy.visual_gap_head.model[-1].bias[offset + 2] = 1.3 + slot
            policy.visual_gap_head.model[-1].bias[offset + 4] = torch.log(
                torch.expm1(torch.tensor(0.5))
            )
            policy.visual_gap_head.model[-1].bias[offset + 5] = torch.log(
                torch.expm1(torch.tensor(0.6))
            )
        policy.visual_gap_head.model[-1].weight[confidence_indices].zero_()
        policy.visual_gap_head.model[-1].bias[confidence_indices] = 20.0
    policy.set_module_audit_supervision(_audit_supervision(is_new=True))
    with torch.no_grad():
        policy.act_inference(obs)
        policy.act_inference(obs + 0.005)

    # A later real image is a visual negative. It must not zero the valid
    # propagated geometry merely because the pixels changed.
    with torch.no_grad():
        policy.visual_gap_head.model[-1].bias[confidence_indices] = -20.0
    policy.set_module_audit_supervision(_audit_supervision(is_new=True))
    with torch.no_grad():
        policy.act_inference(obs + 0.01)
    prediction = policy.get_auxiliary_predictions()
    has_memory = (
        prediction["propagated_confidence"]
        > policy.memory_valid_threshold
    )
    assert has_memory.any()
    torch.testing.assert_close(
        prediction["reliability_gate"][has_memory],
        torch.zeros_like(prediction["reliability_gate"][has_memory]),
    )
    torch.testing.assert_close(
        prediction["fused_gap"][has_memory],
        prediction["propagated_gap"][has_memory],
    )


def test_oracle_gap_bootstraps_empty_memory_then_uses_oracle_motion():
    torch.manual_seed(3)
    policy = _policy()
    policy.configure_module_audit(oracle_gap=True, oracle_motion=True)
    obs = torch.rand(2, 48 + 48 * 64)
    # Episode reset can initially report no new camera frame.  Empty terrain
    # memory must still be initialized instead of feeding zeros to the actor.
    supervision = _audit_supervision(is_new=False)

    policy.set_module_audit_supervision(supervision)
    with torch.no_grad():
        policy.act_inference(obs)
    torch.testing.assert_close(
        policy.get_auxiliary_predictions()["fused_gap"],
        supervision["gap_geometry_gt"],
    )

    stale_supervision = _audit_supervision(is_new=False)
    stale_supervision["ego_motion_gt"][:, 0] = 0.25
    policy.set_module_audit_supervision(stale_supervision)
    with torch.no_grad():
        policy.act_inference(obs)
    prediction = policy.get_auxiliary_predictions()
    expected = MultiGapStudentPolicy.propagate_gap_geometry(
        supervision["gap_geometry_gt"], stale_supervision["ego_motion_gt"]
    )
    torch.testing.assert_close(prediction["fused_gap"], expected)
    torch.testing.assert_close(
        prediction["propagation_ego_motion"], stale_supervision["ego_motion_gt"]
    )


def test_oracle_gap_writes_all_future_slots_with_stale_safe_default():
    torch.manual_seed(13)
    policy = _policy(stale_safe_by_depth_change=True)
    policy.configure_module_audit(oracle_gap=True, oracle_motion=True)
    obs = torch.rand(2, 48 + 48 * 64)
    supervision = _audit_supervision(is_new=True)
    policy.set_module_audit_supervision(supervision)
    with torch.no_grad():
        policy.act_inference(obs)
    prediction = policy.get_auxiliary_predictions()
    torch.testing.assert_close(
        prediction["fused_gap"], supervision["gap_geometry_gt"]
    )
    torch.testing.assert_close(
        prediction["fused_confidence"], torch.ones(2, 3)
    )


def test_terrain_teacher_forcing_changes_only_actor_encoder_input():
    torch.manual_seed(4)
    policy = _policy()
    obs = torch.rand(2, 48 + 48 * 64)
    supervision = _audit_supervision(is_new=True)
    sequence_supervision = SimpleNamespace(**{
        name: value.unsqueeze(0) for name, value in supervision.items()
    })
    policy.set_terrain_teacher_forcing(sequence_supervision, probability=1.0)
    with torch.no_grad():
        policy.act_inference(obs)
    prediction = policy.get_auxiliary_predictions()

    torch.testing.assert_close(
        prediction["actor_gap"], supervision["gap_geometry_gt"]
    )
    # Auxiliary fusion stays on the deployable path and is not overwritten by
    # the oracle input used only by the actor terrain encoder.
    assert not torch.equal(
        prediction["fused_gap"], supervision["gap_geometry_gt"]
    )
    policy.clear_terrain_teacher_forcing()
