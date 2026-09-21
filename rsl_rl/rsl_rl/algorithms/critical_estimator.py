"""Phase-aware distillation for the deployable reactive depth student."""

import torch
import torch.nn.functional as F

from rsl_rl.algorithms.estimator import EstimatorTPPO
from rsl_rl.storage.rollout_storage import AuxiliaryActionLabelRollout
from rsl_rl.utils.collections import namedarraytuple


class CriticalEstimatorTPPO(EstimatorTPPO):
    """EstimatorTPPO with loss-only Gap/contact phase supervision.

    Auxiliary simulator labels are used only to weight training losses. The
    actor and its frozen reference continue to receive deployable observations.
    """

    def __init__(
        self,
        *args,
        critical_action_loss_weight=1.0,
        critical_gap_near_min=-0.5,
        critical_gap_near_max=1.5,
        action_anchor_critical_scale=1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.critical_action_loss_weight = float(
            critical_action_loss_weight
        )
        self.critical_gap_near_min = float(critical_gap_near_min)
        self.critical_gap_near_max = float(critical_gap_near_max)
        self.action_anchor_critical_scale = float(
            action_anchor_critical_scale
        )
        if self.critical_action_loss_weight < 1.0:
            raise ValueError(
                "critical_action_loss_weight must be at least 1"
            )
        if self.critical_gap_near_max <= self.critical_gap_near_min:
            raise ValueError(
                "critical_gap_near_max must exceed critical_gap_near_min"
            )
        if not 0.0 <= self.action_anchor_critical_scale <= 1.0:
            raise ValueError(
                "action_anchor_critical_scale must be in [0, 1]"
            )
        self.transition = AuxiliaryActionLabelRollout.Transition()

    def init_storage(self, *args, **kwargs):
        self.storage = AuxiliaryActionLabelRollout(
            *args,
            **kwargs,
            buffer_dilation_ratio=self.buffer_dilation_ratio,
            device=self.device,
        )

    def collect_transition_from_dataset(self, transition, infos):
        if transition.auxiliary is None:
            raise ValueError(
                "Phase-aware distillation requires dataset auxiliary labels"
            )
        self.transition.auxiliary = transition.auxiliary
        return super().collect_transition_from_dataset(transition, infos)

    def set_online_auxiliary(self, auxiliary):
        """Attach loss-only simulator labels to the current online step."""
        if auxiliary is None:
            raise ValueError(
                "Phase-aware online training requires auxiliary labels"
            )
        field_names = tuple(auxiliary.keys())
        if not hasattr(self, "_online_auxiliary_type"):
            self._online_auxiliary_type = namedarraytuple(
                "OnlineCriticalAuxiliary", field_names
            )
            self._online_auxiliary_fields = field_names
        elif field_names != self._online_auxiliary_fields:
            raise ValueError("Online auxiliary fields changed during rollout")
        self.transition.auxiliary = self._online_auxiliary_type(
            *(auxiliary[name] for name in field_names)
        )

    @staticmethod
    def _select_valid_steps(value, masks):
        return value if masks is None else value[masks]

    def _critical_action_phase(self, auxiliary, masks):
        gap_geometry = self._select_valid_steps(
            auxiliary.gap_geometry_gt, masks
        )
        gap_valid = self._select_valid_steps(
            auxiliary.gap_valid_gt, masks
        ).bool()
        gap_future = self._select_valid_steps(
            auxiliary.gap_future_gt, masks
        ).bool()
        contact_state = self._select_valid_steps(
            auxiliary.contact_state_gt, masks
        ).bool()
        gap_near = gap_geometry[..., 0]
        gap_far = gap_geometry[..., 2]
        active_gap = (
            gap_valid
            & gap_future
            & (gap_near <= self.critical_gap_near_max)
            & (gap_far >= self.critical_gap_near_min)
        ).any(dim=-1)
        airborne_or_unstable = contact_state.sum(dim=-1) < 2
        return active_gap | airborne_or_unstable

    @staticmethod
    def _weighted_mean(values, critical_phase, critical_weight):
        values = values.reshape(-1)
        critical_phase = critical_phase.reshape(-1)
        if values.numel() != critical_phase.numel():
            raise RuntimeError(
                "Critical phases do not match recurrent action steps: "
                "{} != {}".format(
                    critical_phase.numel(), values.numel()
                )
            )
        weights = torch.where(
            critical_phase,
            torch.full_like(values, critical_weight),
            torch.ones_like(values),
        )
        return (values * weights).sum() / weights.sum().clamp_min(1.0)

    def compute_losses(self, minibatch):
        losses, inter_vars, stats = super().compute_losses(minibatch)
        critical_phase = self._critical_action_phase(
            minibatch.auxiliary, minibatch.masks
        )
        stats["critical_action_fraction"] = (
            critical_phase.float().mean().detach()
        )

        if self.critical_action_loss_weight > 1.0:
            if self.distill_target != "l1":
                raise ValueError(
                    "CriticalEstimatorTPPO currently requires distill_target=l1"
                )
            action_error = torch.norm(
                self.actor_critic.action_mean - minibatch.action_labels,
                dim=-1,
                p=1,
            )
            losses["distillation_loss"] = self._weighted_mean(
                action_error,
                critical_phase,
                self.critical_action_loss_weight,
            )

        if (
            self.action_anchor_loss_coef > 0.0
            and self.action_anchor_critical_scale != 1.0
        ):
            current_action = inter_vars["action_anchor_current_action"]
            reference_action = inter_vars[
                "action_anchor_reference_action"
            ]
            anchor_error = F.smooth_l1_loss(
                current_action,
                reference_action,
                reduction="none",
                beta=self.action_anchor_beta,
            ).mean(dim=-1)
            losses["action_anchor_loss"] = self._weighted_mean(
                anchor_error,
                critical_phase,
                self.action_anchor_critical_scale,
            )

        return losses, inter_vars, stats
