"""Offline held-out admission audit for compact three-Gap TTBE checkpoints."""

import argparse
from collections import OrderedDict, defaultdict
import csv
import glob
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import pickle
import re

import numpy as np
np.float = np.float32
import isaacgym

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils.helpers import class_to_dict
from legged_gym.utils.task_registry import task_registry
import torch
from rsl_rl.modules import build_actor_critic
from rsl_rl.utils import data_compresser


FIELDS = ("near_x", "near_y", "far_x", "far_y", "width", "depth", "heading")
CHUNK_RE = re.compile(r"traj_(\d+)_(\d+)\.pickle$")


class PolicyEnvSpec:
    def __init__(self, metadata, train_cfg):
        self.obs_segments = OrderedDict(
            (name, tuple(shape))
            for name, shape in metadata["obs_segments"].items()
        )
        self.privileged_obs_segments = OrderedDict(
            (name, tuple(shape))
            for name, shape in train_cfg.algorithm.teacher_policy.obs_segments.items()
        )
        self.num_obs = sum(int(np.prod(shape)) for shape in self.obs_segments.values())
        self.num_privileged_obs = sum(
            int(np.prod(shape)) for shape in self.privileged_obs_segments.values()
        )
        self.num_actions = 12


def _chunk_key(filename):
    match = CHUNK_RE.search(filename)
    if match is None:
        raise ValueError("Unexpected trajectory chunk name: {}".format(filename))
    return tuple(map(int, match.groups()))


def _load_trajectory(directory, metadata):
    chunks = []
    for filename in sorted(glob.glob(os.path.join(directory, "traj_*.pickle")), key=_chunk_key):
        with open(filename, "rb") as stream:
            chunks.append(pickle.load(stream))
    if not chunks:
        raise ValueError("No trajectory chunks in {}".format(directory))

    observations = []
    mapping = metadata.get("obs_disassemble_mapping", {})
    for chunk in chunks:
        components = []
        for name in metadata["obs_segments"]:
            value = chunk["obs_" + name]
            if name in mapping:
                value = getattr(
                    data_compresser, "decompress_" + mapping[name]
                )(value)
            components.append(value.astype(np.float32, copy=False))
        observations.append(np.concatenate(components, axis=-1))

    auxiliary_names = list(metadata["auxiliary_supervision"]["fields"])
    result = {"observation": np.concatenate(observations, axis=0)}
    for name in auxiliary_names:
        result[name] = np.concatenate(
            [chunk["aux_" + name] for chunk in chunks], axis=0
        )
    result["done"] = np.concatenate([chunk["dones"] for chunk in chunks], axis=0)
    return result


def _percentile(values, q):
    return None if not values else float(np.percentile(np.asarray(values), q))


def _error_summary(values):
    return {
        "count": len(values),
        "p50_m": _percentile(values, 50),
        "p95_m": _percentile(values, 95),
        "mean_m": None if not values else float(np.mean(values)),
    }


def _matched_slot(course_index, confidence, course_id, threshold):
    candidates = np.flatnonzero(
        (course_index == course_id) & (confidence >= threshold)
    )
    if candidates.size == 0:
        return None
    return int(candidates[np.argmax(confidence[candidates])])


def evaluate(args):
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with (dataset_dir / "metadata.json").open() as stream:
        metadata = json.load(stream, object_pairs_hook=OrderedDict)
    trajectory_dirs = sorted(
        path for path in dataset_dir.glob("trajectory_*") if path.is_dir()
    )
    if args.max_trajectories is not None:
        trajectory_dirs = trajectory_dirs[:args.max_trajectories]
    trajectories = [
        _load_trajectory(str(directory), metadata) for directory in trajectory_dirs
    ]

    _, train_cfg = task_registry.get_cfgs(name=args.task)
    env_spec = PolicyEnvSpec(metadata, train_cfg)
    run_config_path = checkpoint.parent / "config.json"
    if run_config_path.is_file():
        with run_config_path.open() as stream:
            run_config = json.load(stream)
        policy_class_name = run_config["runner"]["policy_class_name"]
        policy_cfg = run_config["policy"]
    else:
        policy_class_name = train_cfg.runner.policy_class_name
        policy_cfg = class_to_dict(train_cfg.policy)
    actor = build_actor_critic(
        env_spec,
        policy_class_name,
        policy_cfg,
    ).to(args.device)
    checkpoint_data = torch.load(checkpoint, map_location=args.device)
    actor.load_state_dict(checkpoint_data["model_state_dict"], strict=True)
    if args.kinematic_motion and args.command_motion:
        raise ValueError("Select at most one ego-motion override")
    if args.kinematic_motion:
        actor.use_kinematic_ego_motion = True
        actor.use_command_ego_motion = False
    elif args.command_motion:
        actor.use_kinematic_ego_motion = False
        actor.use_command_ego_motion = True
    actor.eval()
    if not hasattr(actor, "get_auxiliary_predictions"):
        raise TypeError("Checkpoint policy has no TTBE auxiliary predictions")
    if bool(actor.use_regular_gap_prior):
        raise RuntimeError("Held-out admission forbids use_regular_gap_prior=True")
    if float(actor.belief_fusion_alpha.item()) != 0.0:
        raise RuntimeError("T4 held-out audit requires exact alpha=0")
    if any(actor._module_audit_options.values()):
        raise RuntimeError("T4 held-out audit requires every oracle/module override off")

    num_gaps = min(
        int(actor.max_course_gaps),
        int(metadata["auxiliary_supervision"]["spec"]["max_gap_slots"]),
    )
    if num_gaps < 2:
        raise RuntimeError("Temporal belief admission requires at least two Gaps")

    errors = {
        gap: {field: [] for field in ("near", "far", "width")}
        for gap in range(num_gaps)
    }
    takeoff_errors = {
        gap: {field: [] for field in ("near", "far", "width")}
        for gap in range(num_gaps)
    }
    takeoff_misses = defaultdict(int)
    takeoff_events = defaultdict(int)
    frame_matches = defaultdict(int)
    frame_targets = defaultdict(int)
    visibility = {
        gap: {"visible_match": 0, "visible_total": 0, "hidden_match": 0, "hidden_total": 0}
        for gap in range(num_gaps)
    }
    repeat_monotonic = 0
    repeat_checks = 0
    repeat_propagation_abs_error = []
    ego_errors = {field: [] for field in ("dx", "dy", "dz", "droll", "dpitch", "dyaw")}
    ego_bias = {field: [] for field in ego_errors}
    temporal_gap2_errors = {field: [] for field in ("near", "far", "width")}
    local_visual_errors = {field: [] for field in ("near", "far", "width")}
    duplicate_identity_steps = 0
    identity_geometry_mismatch = 0
    identity_geometry_checks = 0
    nearest_geometry_disagreement = 0
    retired_count_decrease = 0
    resurrection_steps = 0
    hold_numerator = defaultdict(int)
    hold_denominator = defaultdict(int)
    hold_episode_rates = defaultdict(list)
    takeoff_rows = []
    identity_mismatch_rows = []
    nearest_geometry_disagreement_rows = []
    total_frames = 0
    new_frames = 0
    observed_new_agreement = 0
    action_sequence_digest = hashlib.sha256()
    action_sequence_values = 0

    with torch.inference_mode():
        for batch_start in range(0, len(trajectories), args.batch_size):
            batch = trajectories[batch_start:batch_start + args.batch_size]
            batch_size = len(batch)
            max_steps = max(len(traj["observation"]) for traj in batch)
            actor.reset()
            # Memory.reset(None) zeroes values but intentionally retains the
            # collection batch dimension. Held-out's final partial batch can
            # have a different size, so start its recurrent tensors afresh.
            for memory_name in (
                "memory_a", "memory_s", "memory_c", "dynamics_memory",
            ):
                memory = getattr(actor, memory_name, None)
                if memory is not None:
                    memory.hidden_states = None
            states = []
            for _ in batch:
                states.append({
                    "prev_airborne": False,
                    "takeoff_seen": set(),
                    "previous_active": {},
                    "previous_gt": None,
                    "previous_retired_count": 0,
                    "hold_target": None,
                    "hold_hit": 0,
                    "hold_total": 0,
                })

            for step in range(max_steps):
                active = np.asarray(
                    [step < len(traj["observation"]) for traj in batch],
                    dtype=bool,
                )
                observations = np.zeros(
                    (batch_size, env_spec.num_obs), dtype=np.float32
                )
                for index, traj in enumerate(batch):
                    if active[index]:
                        observations[index] = traj["observation"][step]
                obs_tensor = torch.from_numpy(observations).to(args.device)
                actions = actor.act_inference(obs_tensor)
                action_sequence_digest.update(
                    actions.detach().cpu().contiguous().numpy().tobytes()
                )
                action_sequence_values += actions.numel()
                aux = {
                    name: value.detach().cpu().numpy()
                    for name, value in actor.get_auxiliary_predictions().items()
                    if torch.is_tensor(value)
                }

                dones = torch.zeros(batch_size, dtype=torch.bool, device=args.device)
                for index, traj in enumerate(batch):
                    if not active[index]:
                        dones[index] = True
                        continue
                    state = states[index]
                    total_frames += 1
                    depth_is_new = bool(traj["depth_is_new"][step, 0])
                    new_frames += int(depth_is_new)
                    observed_new_agreement += int(
                        bool(aux["observed_new_frame"][index, 0]) == depth_is_new
                    )
                    gt = traj["gap_geometry_gt"][step]
                    gt_valid = traj["gap_valid_gt"][step].astype(bool)
                    gt_future = traj["gap_future_gt"][step].astype(bool)
                    gt_visible = traj["gap_visible_gt"][step].astype(bool)
                    pred = aux["fused_gap"][index]
                    confidence = aux["fused_confidence"][index]
                    course_index = aux["gap_course_index"][index]
                    active_slots = confidence >= args.confidence_threshold
                    active_ids = course_index[active_slots]
                    if len(active_ids) != len(set(map(int, active_ids))):
                        duplicate_identity_steps += 1
                    retired_count = int(aux["retired_gap_count"][index, 0])
                    if retired_count < state["previous_retired_count"]:
                        retired_count_decrease += 1
                    state["previous_retired_count"] = retired_count

                    if bool(traj["ego_motion_valid"][step, 0]):
                        motion_gt = traj["ego_motion_gt"][step]
                        motion_pred = aux["propagation_ego_motion"][index]
                        for motion_index, field in enumerate(ego_errors):
                            delta = float(motion_pred[motion_index] - motion_gt[motion_index])
                            ego_errors[field].append(abs(delta))
                            ego_bias[field].append(delta)

                    temporal_geometry = np.asarray(
                        aux["temporal_gap_geometry"][index]
                    ).reshape(-1, 7)
                    temporal_confidence = np.asarray(
                        aux["temporal_gap_confidence"][index]
                    ).reshape(-1)
                    # Multi-slot heads use immutable course IDs.  The legacy
                    # single-output head represented physical Gap2 directly.
                    temporal_gap2_slot = 1 if len(temporal_confidence) > 1 else 0
                    if (
                        gt_valid[1] and gt_future[1]
                        and float(temporal_confidence[temporal_gap2_slot])
                        >= args.confidence_threshold
                    ):
                        temporal_geometry = temporal_geometry[temporal_gap2_slot]
                        for key, pred_col, gt_col in (
                            ("near", 0, 0), ("far", 2, 2), ("width", 4, 4)
                        ):
                            temporal_gap2_errors[key].append(abs(float(
                                temporal_geometry[pred_col] - gt[1, gt_col]
                            )))

                    if bool(aux["observed_new_frame"][index, 0]):
                        local_active = (
                            gt_valid & gt_future & gt_visible
                            & (gt[:, 0] >= 0.15) & (gt[:, 0] <= 2.5)
                        )
                        local_ids = np.flatnonzero(local_active)
                        local_ids = local_ids[np.argsort(gt[local_ids, 0])]
                        visual_gap = aux["aligned_visual_gap"][index]
                        visual_confidence = aux["visual_confidence"][index]
                        for local_slot, gap_id in enumerate(local_ids[:num_gaps]):
                            if visual_confidence[local_slot] < args.confidence_threshold:
                                continue
                            for key, pred_col, gt_col in (
                                ("near", 0, 0), ("far", 2, 2), ("width", 4, 4)
                            ):
                                local_visual_errors[key].append(abs(float(
                                    visual_gap[local_slot, pred_col] - gt[gap_id, gt_col]
                                )))

                    current_active = {}
                    for gap in range(num_gaps):
                        if not (gt_valid[gap] and gt_future[gap]):
                            continue
                        frame_targets[gap] += 1
                        slot = _matched_slot(
                            course_index, confidence, gap,
                            args.confidence_threshold,
                        )
                        visible_key = "visible" if gt_visible[gap] else "hidden"
                        visibility[gap][visible_key + "_total"] += 1
                        if slot is None:
                            continue
                        frame_matches[gap] += 1
                        visibility[gap][visible_key + "_match"] += 1
                        current_active[gap] = pred[slot].copy()
                        errors[gap]["near"].append(abs(float(pred[slot, 0] - gt[gap, 0])))
                        errors[gap]["far"].append(abs(float(pred[slot, 2] - gt[gap, 2])))
                        errors[gap]["width"].append(abs(float(pred[slot, 4] - gt[gap, 4])))
                        # A two-slot policy is audited only against the two
                        # immutable course identities it is configured to
                        # represent.  The source trajectories may contain a
                        # longer successful course prefix; later labels must
                        # not leak into either training or identity auditing.
                        future_ids = np.flatnonzero(
                            (gt_valid & gt_future)[:num_gaps]
                        )
                        if len(future_ids) > 1:
                            assignment_errors = {
                                int(other): abs(pred[slot, 0] - gt[other, 0])
                                + abs(pred[slot, 2] - gt[other, 2])
                                for other in future_ids
                            }
                            assigned_error = assignment_errors[gap]
                            nearest = min(assignment_errors, key=assignment_errors.get)
                            if (
                                int(nearest) != gap
                                and assigned_error - assignment_errors[nearest]
                                > args.identity_margin
                            ):
                                nearest_geometry_disagreement += 1
                                nearest_geometry_disagreement_rows.append({
                                    "trajectory": batch_start + index,
                                    "step": step,
                                    "course_gap": gap + 1,
                                    "nearest_gap": int(nearest) + 1,
                                    "slot": slot,
                                    "depth_is_new": depth_is_new,
                                    "visible": bool(gt_visible[gap]),
                                    "confidence": float(confidence[slot]),
                                    "retired_gap_count": retired_count,
                                    "pred_near_m": float(pred[slot, 0]),
                                    "pred_far_m": float(pred[slot, 2]),
                                    "assigned_gt_near_m": float(gt[gap, 0]),
                                    "assigned_gt_far_m": float(gt[gap, 2]),
                                    "nearest_gt_near_m": float(gt[nearest, 0]),
                                    "nearest_gt_far_m": float(gt[nearest, 2]),
                                    "assigned_edge_l1_m": float(assigned_error),
                                    "nearest_edge_l1_m": float(
                                        assignment_errors[nearest]
                                    ),
                                    "margin_m": float(
                                        assigned_error - assignment_errors[nearest]
                                    ),
                                    "slot0_pred_near_m": float(pred[0, 0]),
                                    "slot0_pred_far_m": float(pred[0, 2]),
                                    "slot1_pred_near_m": float(pred[1, 0]),
                                    "slot1_pred_far_m": float(pred[1, 2]),
                                })

                    # Identity is a joint assignment property.  A range-biased
                    # Gap1 estimate can be individually closer to Gap2 while
                    # the ordered pair is still unambiguously Gap1/Gap2.  The
                    # old per-slot nearest-neighbour check mislabeled that
                    # ordinary geometry error as an identity swap.  Compare
                    # the configured course assignment with every joint
                    # permutation and gate only on a genuinely better swapped
                    # assignment.  The old count remains a diagnostic below.
                    matched_ids = sorted(current_active)
                    if len(matched_ids) > 1:
                        identity_geometry_checks += 1

                        def assignment_cost(assignment):
                            return sum(
                                abs(current_active[pred_id][0] - gt[gt_id, 0])
                                + abs(current_active[pred_id][2] - gt[gt_id, 2])
                                for pred_id, gt_id in zip(
                                    matched_ids, assignment
                                )
                            )

                        direct_assignment = tuple(matched_ids)
                        direct_cost = assignment_cost(direct_assignment)
                        best_assignment = min(
                            permutations(matched_ids), key=assignment_cost
                        )
                        best_cost = assignment_cost(best_assignment)
                        if (
                            best_assignment != direct_assignment
                            and direct_cost - best_cost > args.identity_margin
                        ):
                            identity_geometry_mismatch += 1
                            identity_mismatch_rows.append({
                                "trajectory": batch_start + index,
                                "step": step,
                                "course_order": "|".join(
                                    str(gap + 1) for gap in matched_ids
                                ),
                                "best_assignment": "|".join(
                                    str(gap + 1) for gap in best_assignment
                                ),
                                "direct_edge_l1_m": float(direct_cost),
                                "best_edge_l1_m": float(best_cost),
                                "margin_m": float(direct_cost - best_cost),
                            })

                    # A retired identity may remain as a negative tombstone,
                    # but must never become active again. Do not confuse a
                    # legitimate post-edge retirement delay (or the configured
                    # final-Gap hold-until-reset) with resurrection.
                    resurrection_steps += int(np.any(
                        active_slots & (course_index >= 0)
                        & (course_index < retired_count)
                    ))

                    if not depth_is_new and state["previous_gt"] is not None:
                        ego_dx = float(traj["ego_motion_gt"][step, 0])
                        if ego_dx > 1.0e-4:
                            for gap, current in current_active.items():
                                previous = state["previous_active"].get(gap)
                                if previous is None:
                                    continue
                                repeat_checks += 1
                                repeat_monotonic += int(
                                    current[0] <= previous[0] + args.monotonic_tolerance
                                    and current[2] <= previous[2] + args.monotonic_tolerance
                                )
                                repeat_propagation_abs_error.append(
                                    abs(float((current[0] - previous[0]) + ego_dx))
                                )

                    airborne = bool(traj["airborne_gt"][step, 0])
                    future_ids = np.flatnonzero(
                        (gt_valid & gt_future)[:num_gaps]
                    )
                    candidate_target = (
                        int(future_ids[0]) if future_ids.size else None
                    )
                    # Foot-contact labels toggle during the approach gait, so
                    # a raw ground->air transition is not by itself a leap.
                    # Admit the first such transition in the physical takeoff
                    # window for each course Gap exactly once.
                    takeoff = (
                        airborne
                        and not state["prev_airborne"]
                        and candidate_target is not None
                        and candidate_target not in state["takeoff_seen"]
                        and args.takeoff_near_min
                        <= float(gt[candidate_target, 0])
                        <= args.takeoff_near_max
                    )
                    if state["hold_target"] is not None and not takeoff:
                        target = state["hold_target"]
                        state["hold_total"] += 1
                        slot = _matched_slot(
                            course_index, confidence, target,
                            args.confidence_threshold,
                        )
                        state["hold_hit"] += int(slot is not None)
                    if takeoff:
                        if candidate_target is not None:
                            target = candidate_target
                            state["takeoff_seen"].add(target)
                            if state["hold_target"] == target:
                                hold_numerator[target] += state["hold_hit"]
                                hold_denominator[target] += state["hold_total"]
                                if state["hold_total"]:
                                    hold_episode_rates[target].append(
                                        state["hold_hit"] / state["hold_total"]
                                    )
                            takeoff_events[target] += 1
                            slot = _matched_slot(
                                course_index, confidence, target,
                                args.confidence_threshold,
                            )
                            row = {
                                "trajectory": batch_start + index,
                                "step": step,
                                "gap": target + 1,
                                "matched": slot is not None,
                                "depth_is_new": depth_is_new,
                                "visible": bool(gt_visible[target]),
                            }
                            if slot is None:
                                takeoff_misses[target] += 1
                            else:
                                for key, pred_col, gt_col in (
                                    ("near", 0, 0), ("far", 2, 2), ("width", 4, 4)
                                ):
                                    value = abs(float(pred[slot, pred_col] - gt[target, gt_col]))
                                    takeoff_errors[target][key].append(value)
                                    row[key + "_abs_error_m"] = value
                                    row["pred_{}_m".format(key)] = float(
                                        pred[slot, pred_col]
                                    )
                                    row["gt_{}_m".format(key)] = float(
                                        gt[target, gt_col]
                                    )
                            takeoff_rows.append(row)
                            next_target = target + 1
                            state["hold_target"] = (
                                next_target if next_target < num_gaps else None
                            )
                            state["hold_hit"] = 0
                            state["hold_total"] = 0
                    state["prev_airborne"] = airborne
                    state["previous_active"] = current_active
                    state["previous_gt"] = gt.copy()
                    if step + 1 >= len(traj["observation"]):
                        dones[index] = True
                actor.reset(dones)

    gap_metrics = {}
    takeoff_metrics = {}
    perception_gate = True
    for gap in range(num_gaps):
        gap_metrics["gap{}".format(gap + 1)] = {
            "target_frames": frame_targets[gap],
            "matched_frames": frame_matches[gap],
            "match_rate": (
                frame_matches[gap] / frame_targets[gap]
                if frame_targets[gap] else None
            ),
            "near_abs_error": _error_summary(errors[gap]["near"]),
            "far_abs_error": _error_summary(errors[gap]["far"]),
            "width_abs_error": _error_summary(errors[gap]["width"]),
            "visibility": visibility[gap],
        }
        takeoff_metrics["gap{}".format(gap + 1)] = {
            "events": takeoff_events[gap],
            "misses": takeoff_misses[gap],
            "match_rate": (
                (takeoff_events[gap] - takeoff_misses[gap]) / takeoff_events[gap]
                if takeoff_events[gap] else None
            ),
            "near_abs_error": _error_summary(takeoff_errors[gap]["near"]),
            "far_abs_error": _error_summary(takeoff_errors[gap]["far"]),
            "width_abs_error": _error_summary(takeoff_errors[gap]["width"]),
        }
        near_p95 = takeoff_metrics["gap{}".format(gap + 1)]["near_abs_error"]["p95_m"]
        far_p95 = takeoff_metrics["gap{}".format(gap + 1)]["far_abs_error"]["p95_m"]
        perception_gate &= (
            takeoff_events[gap] > 0
            and (
                (takeoff_events[gap] - takeoff_misses[gap])
                / takeoff_events[gap]
            ) >= args.takeoff_match_threshold
            and near_p95 is not None and near_p95 <= args.takeoff_p95_threshold
            and far_p95 is not None and far_p95 <= args.takeoff_p95_threshold
        )

    hold_metrics = {}
    for gap in range(1, num_gaps):
        rate = (
            hold_numerator[gap] / hold_denominator[gap]
            if hold_denominator[gap] else None
        )
        hold_metrics["gap{}".format(gap + 1)] = {
            "held_frames": hold_numerator[gap],
            "interval_frames": hold_denominator[gap],
            "aggregate_rate": rate,
            "episode_rate_p50": _percentile(hold_episode_rates[gap], 50),
            "episode_rate_p05": _percentile(hold_episode_rates[gap], 5),
            "completed_intervals": len(hold_episode_rates[gap]),
        }
        perception_gate &= rate is not None and rate >= args.hold_threshold

    repeat_rate = repeat_monotonic / repeat_checks if repeat_checks else None
    perception_gate &= repeat_rate is not None and repeat_rate >= args.monotonic_rate_threshold
    perception_gate &= (
        duplicate_identity_steps == 0
        and retired_count_decrease == 0
        and resurrection_steps == 0
        and identity_geometry_mismatch == 0
    )

    summary = {
        "checkpoint": str(checkpoint),
        "checkpoint_iteration": int(checkpoint_data.get("iter", -1)),
        "policy_config": str(run_config_path) if run_config_path.is_file() else args.task,
        "dataset": str(dataset_dir),
        "split": "heldout",
        "num_course_gaps": num_gaps,
        "trajectories": len(trajectories),
        "frames": total_frames,
        "new_frame_rate": new_frames / total_frames if total_frames else None,
        "policy_audit": {
            "use_regular_gap_prior": bool(actor.use_regular_gap_prior),
            "belief_fusion_alpha": float(actor.belief_fusion_alpha.item()),
            "oracle_flags": dict(actor._module_audit_options),
            "temporal_observer_enabled": bool(actor.use_temporal_gap_geometry_observer),
            "dedicated_observer_enabled": bool(actor.use_dedicated_visual_gap_observer),
            "use_kinematic_ego_motion": bool(actor.use_kinematic_ego_motion),
            "use_command_ego_motion": bool(actor.use_command_ego_motion),
            "observed_new_frame_agreement": observed_new_agreement / total_frames,
            "action_sequence_sha256": action_sequence_digest.hexdigest(),
            "action_sequence_values": action_sequence_values,
        },
        "all_future_frame_metrics": gap_metrics,
        "takeoff_metrics": takeoff_metrics,
        "hold_metrics": hold_metrics,
        "repeated_frame_propagation": {
            "checks": repeat_checks,
            "monotonic_count": repeat_monotonic,
            "monotonic_rate": repeat_rate,
            "near_translation_abs_error": _error_summary(repeat_propagation_abs_error),
        },
        "ego_motion": {
            field: {
                "abs_error": _error_summary(values),
                "mean_signed_error": (
                    None if not ego_bias[field] else float(np.mean(ego_bias[field]))
                ),
            }
            for field, values in ego_errors.items()
        },
        "direct_observer_diagnostics": {
            "local_visual": {
                field: _error_summary(values)
                for field, values in local_visual_errors.items()
            },
            "temporal_gap2": {
                field: _error_summary(values)
                for field, values in temporal_gap2_errors.items()
            },
        },
        "identity_lifecycle": {
            "duplicate_identity_steps": duplicate_identity_steps,
            "geometry_identity_checks": identity_geometry_checks,
            "geometry_identity_mismatches": identity_geometry_mismatch,
            "nearest_geometry_disagreements": nearest_geometry_disagreement,
            "retired_count_decreases": retired_count_decrease,
            "resurrection_steps": resurrection_steps,
        },
        "thresholds": {
            "confidence": args.confidence_threshold,
            "takeoff_near_far_p95_m": args.takeoff_p95_threshold,
            "takeoff_match_rate": args.takeoff_match_threshold,
            "post_gap1_hold_rate": args.hold_threshold,
            "repeated_frame_monotonic_rate": args.monotonic_rate_threshold,
        },
        "perception_admission_passed": bool(perception_gate),
    }
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    with (output_dir / "takeoff_events.csv").open("w", newline="") as stream:
        fieldnames = [
            "trajectory", "step", "gap", "matched",
            "depth_is_new", "visible",
            "near_abs_error_m", "far_abs_error_m", "width_abs_error_m",
            "pred_near_m", "gt_near_m", "pred_far_m", "gt_far_m",
            "pred_width_m", "gt_width_m",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(takeoff_rows)
    with (output_dir / "identity_mismatches.csv").open(
        "w", newline=""
    ) as stream:
        fieldnames = [
            "trajectory", "step", "course_order", "best_assignment",
            "direct_edge_l1_m", "best_edge_l1_m", "margin_m",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(identity_mismatch_rows)
    with (output_dir / "nearest_geometry_disagreements.csv").open(
        "w", newline=""
    ) as stream:
        fieldnames = [
            "trajectory", "step", "course_gap", "nearest_gap", "slot",
            "depth_is_new", "visible", "confidence", "retired_gap_count",
            "pred_near_m", "pred_far_m", "assigned_gt_near_m",
            "assigned_gt_far_m", "nearest_gt_near_m", "nearest_gt_far_m",
            "assigned_edge_l1_m", "nearest_edge_l1_m", "margin_m",
            "slot0_pred_near_m", "slot0_pred_far_m", "slot1_pred_near_m",
            "slot1_pred_far_m",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(nearest_geometry_disagreement_rows)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--task", default="go2_compact_multi_gap_ttbe_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_trajectories", type=int)
    parser.add_argument("--confidence_threshold", type=float, default=0.05)
    parser.add_argument("--takeoff_p95_threshold", type=float, default=0.20)
    parser.add_argument("--takeoff_match_threshold", type=float, default=0.80)
    parser.add_argument("--hold_threshold", type=float, default=0.80)
    parser.add_argument("--monotonic_tolerance", type=float, default=0.02)
    parser.add_argument("--monotonic_rate_threshold", type=float, default=0.95)
    parser.add_argument("--identity_margin", type=float, default=0.20)
    parser.add_argument("--kinematic_motion", action="store_true")
    parser.add_argument("--command_motion", action="store_true")
    parser.add_argument("--takeoff_near_min", type=float, default=-0.05)
    parser.add_argument("--takeoff_near_max", type=float, default=0.45)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
