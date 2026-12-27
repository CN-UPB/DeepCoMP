import os

import torch
from ray.rllib.core import COMPONENT_LEARNER, COMPONENT_LEARNER_GROUP, COMPONENT_RL_MODULE, DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.utils.numpy import flatten_inputs_to_1d_tensor
from ray.rllib.utils.spaces.space_utils import get_base_struct_from_space


class PPOAgent:
    """
    Trained RLlib PPO agent for testing/inference. Always selects the most likely action, ie, without exploration.
    Only loads the trained neural network(s) from an RLlib checkpoint. Does not require a running Ray instance.
    """
    def __init__(self, checkpoint_path):
        """
        :param checkpoint_path: Path to an RLlib checkpoint directory
        """
        # contains one RLModule (= neural network) per policy
        self.modules = RLModule.from_checkpoint(
            os.path.join(checkpoint_path, COMPONENT_LEARNER_GROUP, COMPONENT_LEARNER, COMPONENT_RL_MODULE)
        )
        # structure of the env's observations per policy; needed for flattening them
        self.obs_structs = {}

    def check_spaces(self, obs_space, action_space, policy_id=DEFAULT_MODULE_ID):
        """
        Check that the trained policy fits the given env's spaces. Must be called for each policy before using it.

        :raises ValueError: If the policy doesn't exist or doesn't fit the env
        """
        if policy_id not in self.modules:
            raise ValueError(f"No policy {policy_id} in checkpoint. Available: {list(self.modules.keys())}")
        module = self.modules[policy_id]
        self.obs_structs[policy_id] = get_base_struct_from_space(obs_space)

        obs_shape = self.flatten_obs(obs_space.sample(), policy_id).shape
        if obs_shape != module.observation_space.shape:
            raise ValueError(f"Observation shape is {obs_shape} but policy expects {module.observation_space.shape}")
        if action_space != module.action_space:
            raise ValueError(f"Action space is {action_space} but policy expects {module.action_space}")

    def flatten_obs(self, obs, policy_id):
        """Flatten dict observation into a vector, exactly as RLlib's FlattenObservations connector during training"""
        return flatten_inputs_to_1d_tensor(obs, self.obs_structs[policy_id], batch_axis=False)

    def compute_action(self, obs, policy_id=DEFAULT_MODULE_ID, state=None):
        """
        Compute the action for the given observation.

        :param obs: Dict observation from the env
        :param policy_id: ID of the policy to use
        :param state: State of the LSTM returned by the previous call. None at the beginning of an episode.
        :return: Tuple of action, new state (None if no LSTM is used)
        """
        module = self.modules[policy_id]
        # add batch dimension
        obs = torch.from_numpy(self.flatten_obs(obs, policy_id)).unsqueeze(0)
        batch = {Columns.OBS: obs}
        if module.is_stateful():
            if state is None:
                state = {key: torch.as_tensor(value).unsqueeze(0) for key, value in module.get_initial_state().items()}
            # LSTMs also need a time dimension
            batch = {Columns.OBS: obs.unsqueeze(1), Columns.STATE_IN: state}

        with torch.no_grad():
            output = module.forward_inference(batch)
        logits = output[Columns.ACTION_DIST_INPUTS]
        if module.is_stateful():
            logits = logits.squeeze(1)

        action_dist = module.get_inference_action_dist_cls().from_logits(logits).to_deterministic()
        # remove batch dimension; convert to int for discrete actions and to array for multi-discrete actions
        action = action_dist.sample()[0].numpy()
        if action.ndim == 0:
            action = int(action)
        return action, output.get(Columns.STATE_OUT)
