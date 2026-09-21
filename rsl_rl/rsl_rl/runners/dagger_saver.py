import os
import os.path as osp
import json
import pickle
import re
import time

import numpy as np
import torch
from tensorboardX import SummaryWriter
from tabulate import tabulate

from rsl_rl.modules import build_actor_critic
from rsl_rl.runners.demonstration import DemonstrationSaver
from rsl_rl.algorithms.tppo import GET_PROB_FUNC

class DaggerSaver(DemonstrationSaver):
    """ This demonstration saver will rollout the trajectory by running the student policy
    (with a probablity) and label the trajectory by running the teacher policy
    """
    def __init__(self,
            *args,
            training_policy_logdir,
            training_checkpoint_path=None,
            training_policy_belief_alpha=None,
            teacher_act_prob= "exp",
            update_times_scale= 5000,
            action_sample_std= 0.0, # if > 0, add Gaussian noise to the action in effort.
            teacher_action_blend= None, # if set, execute a smooth teacher/student action blend.
            log_to_tensorboard= False, # if True, log the rollout episode info to tensorboard
            **kwargs,
        ):
        """
        Args:
            teacher_act_prob: The same as in TPPO, but the iteration will be get from the model checkpoint
        """
        super().__init__(*args, **kwargs)
        self.training_policy_logdir = training_policy_logdir
        self.training_checkpoint_path = training_checkpoint_path
        self.training_policy_belief_alpha = training_policy_belief_alpha
        if (
            self.training_policy_belief_alpha is not None
            and not 0.0 <= self.training_policy_belief_alpha <= 1.0
        ):
            raise ValueError(
                "training_policy_belief_alpha must be between 0 and 1"
            )
        self.teacher_act_prob_spec = teacher_act_prob
        self.teacher_act_prob = teacher_act_prob
        self.update_times_scale = update_times_scale
        self.action_sample_std = action_sample_std
        self.teacher_action_blend = teacher_action_blend
        if (
            self.teacher_action_blend is not None
            and not 0.0 <= self.teacher_action_blend <= 1.0
        ):
            raise ValueError("teacher_action_blend must be between 0 and 1")
        self.log_to_tensorboard = log_to_tensorboard
        if self.log_to_tensorboard:
            self.tb_writer = SummaryWriter(
                log_dir= osp.join(
                    self.training_policy_logdir,
                    "_".join(["collector", *(osp.basename(self.save_dir).split("_")[:2])]),
                ),
                flush_secs= 10,
            )

        if isinstance(self.teacher_act_prob, str):
            self.teacher_act_prob = GET_PROB_FUNC(self.teacher_act_prob, update_times_scale)
        else:
            self.__teacher_act_prob = self.teacher_act_prob
            self.teacher_act_prob = lambda x: self.__teacher_act_prob

    def init_traj_handlers(self):
        return_ = super().init_traj_handlers()
        self.metadata["training_policy_logdir"] = self.training_policy_logdir
        self.metadata["update_times_scale"] = self.update_times_scale
        self.metadata["action_sample_std"] = self.action_sample_std
        self.metadata["teacher_action_blend"] = self.teacher_action_blend
        self.metadata["training_checkpoint_path"] = (
            self.training_checkpoint_path
        )
        self.metadata["training_policy_belief_alpha"] = (
            self.training_policy_belief_alpha
        )
        config = self.metadata.get("config") or {}
        algorithm_config = config.get("algorithm") or {}
        teacher_checkpoint_path = algorithm_config.get("teacher_ac_path")
        fixed_teacher_probability = (
            float(self.teacher_act_prob_spec)
            if isinstance(self.teacher_act_prob_spec, (int, float))
            else None
        )
        student_source = (
            "student_sampled"
            if self.action_sample_std > 0.0
            else "student_deterministic"
        )
        if self.teacher_action_blend is not None:
            execution_source = "{}_teacher_linear_blend".format(
                student_source
            )
        elif fixed_teacher_probability == 0.0:
            execution_source = student_source
        elif fixed_teacher_probability == 1.0:
            execution_source = "teacher"
        else:
            execution_source = "per_episode_{}_teacher_mixture".format(
                student_source
            )
        self.metadata["dagger_provenance"] = {
            "student_checkpoint_path": self.training_checkpoint_path,
            "teacher_checkpoint_path": teacher_checkpoint_path,
            "execution_action_source": execution_source,
            "label_action_source": "privileged_teacher",
            "teacher_action_probability": self.teacher_act_prob_spec,
            "teacher_action_blend": self.teacher_action_blend,
            "student_action_sample_std": self.action_sample_std,
            "teacher_label_sampled": bool(self.demo_by_sample),
            "failed_trajectories_retained": not self.success_traj_only,
            "seed": config.get("seed"),
        }
        self.build_training_policy()
        return return_

    def init_storage_buffer(self):
        return_ = super().init_storage_buffer()
        self.rollout_episode_infos = []
        return return_

    def build_training_policy(self):
        """ Load the latest training policy model. """
        with open(osp.join(self.training_policy_logdir, "config.json"), "r") as f:
            config = json.load(f)
        training_policy = build_actor_critic(
            self.env,
            config["runner"]["policy_class_name"],
            config["policy"],
        ).to(self.env.device)
        self.training_policy = training_policy
        self.training_policy_iteration = 0
        self.collection_save_iteration = 0

    def _apply_training_policy_overrides(self):
        if self.training_policy_belief_alpha is None:
            return
        if not hasattr(self.training_policy, "set_belief_fusion_alpha"):
            raise TypeError(
                "training_policy_belief_alpha requires a residual-belief policy"
            )
        self.training_policy.set_belief_fusion_alpha(
            self.training_policy_belief_alpha
        )
    
    def load_latest_training_policy(self):
        assert hasattr(self, "training_policy"), "Please build the training policy first."
        if self.training_checkpoint_path is not None:
            if self.training_policy_iteration > 0:
                return
            checkpoint = os.path.abspath(os.path.expanduser(
                self.training_checkpoint_path
            ))
            if not os.path.isfile(checkpoint):
                raise FileNotFoundError(
                    "Training policy checkpoint not found: {}".format(
                        checkpoint
                    )
                )
            loaded_dict = torch.load(
                checkpoint, map_location=self.env.device
            )
            self.training_policy.load_state_dict(
                loaded_dict["model_state_dict"], strict=True
            )
            self.training_policy_iteration = int(
                loaded_dict.get("iter", 1)
            )
            self._apply_training_policy_overrides()
            self.training_policy.reset()
            with torch.no_grad():
                if self.action_sample_std > 0:
                    self.training_policy.std[:] = self.action_sample_std
            print(
                "Training policy checkpoint: {} (iteration {})".format(
                    checkpoint, self.training_policy_iteration
                )
            )
            self.use_teacher_act_mask = (
                torch.rand(self.env.num_envs, device=self.env.device)
                < self.teacher_act_prob(self.training_policy_iteration)
            )
            return
        model_pattern = re.compile(r"^model_(\d+)\.pt$")
        models = []
        for filename in os.listdir(self.training_policy_logdir):
            match = model_pattern.fullmatch(filename)
            if match is not None:
                models.append((int(match.group(1)), filename))
        if len(models) == 0:
            raise FileNotFoundError(
                "No model_<iteration>.pt found in {}".format(
                    self.training_policy_logdir
                )
            )
        model_f_iter, model_f = max(models)
        if model_f_iter > self.training_policy_iteration:
            loaded_dict = None
            while loaded_dict is None:
                try:
                    loaded_dict = torch.load(
                        osp.join(self.training_policy_logdir, model_f),
                        map_location=self.env.device,
                    )
                except RuntimeError:
                    print("Failed to load model state dict file, wait 0.1s")
                    time.sleep(0.1)
            self.training_policy.load_state_dict(loaded_dict["model_state_dict"])
            self._apply_training_policy_overrides()
            self.training_policy_iteration = loaded_dict["iter"]
            self.training_policy.reset()
            # Keep stochastic exploration explicit.  A zero value selects
            # deterministic inference in get_transition().
            with torch.no_grad():
                if self.action_sample_std > 0:
                    self.training_policy.std[:] = self.action_sample_std
            print("Training policy iteration: {}".format(self.training_policy_iteration))
        self.use_teacher_act_mask = (
            torch.rand(self.env.num_envs, device=self.env.device)
            < self.teacher_act_prob(self.training_policy_iteration)
        )

    def get_transition(self):
        teacher_actions = self.get_policy_actions()
        if self.action_sample_std > 0:
            actions = self.training_policy.act(self.obs)
        else:
            actions = self.training_policy.act_inference(self.obs)
        if self.teacher_action_blend is None:
            actions[self.use_teacher_act_mask] = teacher_actions[
                self.use_teacher_act_mask
            ]
        else:
            actions = torch.lerp(
                actions,
                teacher_actions,
                self.teacher_action_blend,
            )
        n_obs, n_critic_obs, rewards, dones, infos = self.env.step(actions)
        # Use teacher actions to label the trajectory, no matter what the student policy does
        return teacher_actions, rewards, dones, infos, n_obs, n_critic_obs

    def add_transition(self, step_i, infos):
        return_ = super().add_transition(step_i, infos)
        if "episode" in infos:
            self.rollout_episode_infos.append(infos["episode"])
        return return_
    
    def policy_reset(self, dones):
        return_ = super().policy_reset(dones)
        if dones.any():
            self.training_policy.reset(dones)
        return return_
        
    def check_stop(self):
        """ Also check whether need to load the latest training policy model. """
        self.load_latest_training_policy()
        return super().check_stop()
    
    def print_log(self):
        # Copy from runner logging mechanism. TODO: optimize these implementation into one.
        ep_table = []
        for key in self.rollout_episode_infos[0].keys():
            infotensor = torch.tensor([], device= self.env.device)
            for ep_info in self.rollout_episode_infos:
                if not isinstance(ep_info[key], torch.Tensor):
                    ep_info[key] = torch.Tensor([ep_info[key]])
                if len(ep_info[key].shape) == 0:
                    ep_info[key] = ep_info[key].unsqueeze(0)
                infotensor = torch.cat((infotensor, ep_info[key].to(self.env.device)))
            if "_max" in key:
                infotensor = infotensor[~infotensor.isnan()]
                value = torch.max(infotensor) if len(infotensor) > 0 else torch.tensor(float("nan"))
            elif "_min" in key:
                infotensor = infotensor[~infotensor.isnan()]
                value = torch.min(infotensor) if len(infotensor) > 0 else torch.tensor(float("nan"))
            else:
                value = torch.nanmean(infotensor)
            if self.log_to_tensorboard:
                self.tb_writer.add_scalar('Episode/' + key, value, self.training_policy_iteration)
            ep_table.append(("Episode/" + key, value.detach().cpu().item()))
        self.collection_save_iteration += 1
        print(
            "Sampling shard {} saved for training policy iteration: {}"
            .format(
                self.collection_save_iteration,
                self.training_policy_iteration,
            )
        )
        print(tabulate(ep_table))
        self.rollout_episode_infos = []
        return super().print_log()
