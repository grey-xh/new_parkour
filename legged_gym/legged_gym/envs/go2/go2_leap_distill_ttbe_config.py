"""Lossless model_25000 + Temporal Terrain Belief integration config.

This task intentionally keeps the original Go2 leap-distillation environment.
It is the P1 regression target, not the final compact two-Gap curriculum.  The
policy runs the audited temporal Gap tracker in one checkpoint while an exact
alpha-zero branch preserves the original depth latent consumed by model_25000.
"""

import importlib

from legged_gym.envs.go2.go2_multi_gap_leap_config import (
    Go2MultiGapLeapCfgPPO,
)


_v1 = importlib.import_module(
    "legged_gym.envs.go2.1_go2_leap_distill_config"
)


class Go2LeapDistillTTBECfg(_v1.Go2LeapDistillV1Cfg):
    """Original model_25000 environment used for lossless regression."""

    pass


class Go2LeapDistillTTBECfgPPO(_v1.Go2LeapDistillV1CfgPPO):
    """Single-checkpoint policy with TTBE connected through a zero residual."""

    class algorithm(Go2MultiGapLeapCfgPPO.algorithm):
        pass

    class policy(Go2MultiGapLeapCfgPPO.policy):
        max_gap_slots = 2
        max_course_gaps = 2

        # The final TTBE must establish Gap2 from delivered depth history.  A
        # fixed course-spacing completion prior would invalidate that claim.
        use_regular_gap_prior = False

        # Preserve the original model_25000 depth latent.  The new module is
        # connected only through a zero-initialized residual adapter.
        use_belief_residual_adapter = True
        belief_adapter_hidden_size = 64
        belief_fusion_alpha = 0.0

        # Two close Gaps can be separated by less than the old 0.8 m skip
        # rule.  This is only an association lower bound; the final spacing is
        # calibrated separately by the compact-terrain P0 experiment.
        gap_association_skip_min_platform = 0.30
        hold_final_gap_until_reset = True

    class runner(_v1.Go2LeapDistillV1CfgPPO.runner):
        experiment_name = "distill_leap_go2_ttbe"
        run_name = "model25000_lossless_ttbe_init"
        policy_class_name = "TemporalBeliefLeapPolicy"
        algorithm_class_name = "MultiGapDistillationTPPO"
        resume = False
        load_run = None
        ckpt_manipulator = None

