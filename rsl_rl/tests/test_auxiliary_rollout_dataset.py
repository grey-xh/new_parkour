import json
import pickle
import sys
import types
from collections import OrderedDict

import numpy as np
import torch

try:
    import tensorboardX  # noqa: F401
except ModuleNotFoundError:
    tensorboard_stub = types.ModuleType("tensorboardX")
    tensorboard_stub.SummaryWriter = object
    sys.modules["tensorboardX"] = tensorboard_stub

from rsl_rl.storage.rollout_files.rollout_dataset import RolloutDataset
from rsl_rl.runners.demonstration import DemonstrationSaver


class _FakeAuxiliaryEnv:
    num_envs = 2
    num_obs = 4
    num_privileged_obs = 5
    num_actions = 2
    device = "cpu"
    obs_segments = OrderedDict(observation=(4,))

    def get_auxiliary_supervision(self):
        return OrderedDict(
            ego_motion_gt=torch.arange(12, dtype=torch.float32).reshape(2, 6),
            gap_visible_gt=torch.tensor(
                [[True, False, False], [True, True, False]]
            ),
        )

    def get_auxiliary_supervision_spec(self):
        return {"actor_observation_unchanged": True}


def _write_dataset(root, with_auxiliary):
    trajectory_dir = root / "trajectory_0"
    trajectory_dir.mkdir(parents=True)
    metadata = OrderedDict(total_timesteps=3, total_trajectories=1)
    if with_auxiliary:
        metadata["auxiliary_supervision"] = {
            "enabled": True,
            "fields": OrderedDict(
                ego_motion_gt={"shape": [6], "dtype": "float32"},
                gap_visible_gt={"shape": [3], "dtype": "bool"},
            ),
        }
    (root / "metadata.json").write_text(json.dumps(metadata))

    trajectory = {
        "observations": np.arange(12, dtype=np.float32).reshape(3, 4),
        "privileged_observations": np.arange(15, dtype=np.float32).reshape(3, 5),
        "actions": np.arange(6, dtype=np.float32).reshape(3, 2),
        "rewards": np.arange(3, dtype=np.float32).reshape(3, 1),
        "dones": np.array([[False], [False], [True]]),
        "timeouts": np.array([False, False, True]),
    }
    if with_auxiliary:
        trajectory["aux_ego_motion_gt"] = np.arange(
            18, dtype=np.float32
        ).reshape(3, 6)
        trajectory["aux_gap_visible_gt"] = np.array(
            [[True, False, False], [True, True, False], [False, True, True]]
        )
    with (trajectory_dir / "traj_000000_000003.pickle").open("wb") as file:
        pickle.dump(trajectory, file)


def test_auxiliary_and_next_auxiliary_are_time_aligned(tmp_path):
    _write_dataset(tmp_path, with_auxiliary=True)
    dataset = RolloutDataset(
        str(tmp_path), num_envs=1, dataset_loops=1, device="cpu"
    )

    transition, infos = dataset.get_transition_batch()

    assert "time_outs" in infos
    assert transition.auxiliary.ego_motion_gt.shape == (1, 6)
    assert transition.next_auxiliary.ego_motion_gt.shape == (1, 6)
    torch.testing.assert_close(
        transition.auxiliary.ego_motion_gt[0], torch.arange(6).float()
    )
    torch.testing.assert_close(
        transition.next_auxiliary.ego_motion_gt[0], torch.arange(6, 12).float()
    )
    assert transition.auxiliary.gap_visible_gt.dtype == torch.bool
    assert transition.next_auxiliary.gap_visible_gt[0].tolist() == [True, True, False]


def test_legacy_dataset_keeps_auxiliary_fields_empty(tmp_path):
    _write_dataset(tmp_path, with_auxiliary=False)
    dataset = RolloutDataset(
        str(tmp_path), num_envs=1, dataset_loops=1, device="cpu"
    )

    transition, _ = dataset.get_transition_batch()

    assert transition.auxiliary is None
    assert transition.next_auxiliary is None


def test_demonstration_saver_allocates_and_copies_auxiliary_fields(tmp_path):
    env = _FakeAuxiliaryEnv()
    saver = DemonstrationSaver(
        env=env,
        policy=None,
        save_dir=str(tmp_path),
        rollout_storage_length=2,
    )
    saver.metadata = {}
    saver.init_traj_handlers()
    saver.init_storage_buffer()

    auxiliary = env.get_auxiliary_supervision()
    saver.add_auxiliary_transition(0, auxiliary)

    assert saver.metadata["auxiliary_supervision"]["enabled"]
    assert list(saver.auxiliary_storage) == [
        "ego_motion_gt",
        "gap_visible_gt",
    ]
    torch.testing.assert_close(
        saver.auxiliary_storage["ego_motion_gt"][0],
        auxiliary["ego_motion_gt"],
    )
    assert saver.auxiliary_storage["gap_visible_gt"].dtype == torch.bool
