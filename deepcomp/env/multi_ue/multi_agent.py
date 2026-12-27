from ray.rllib.env.multi_agent_env import MultiAgentEnv

from deepcomp.env.single_ue.variants import RelNormEnv


class MultiAgentMobileEnv(RelNormEnv, MultiAgentEnv):
    """
    Multi-UE and multi-agent env.
    Inherits the parent env's (eg, DatarateMobileEnv) constructor, step, visualization
    & overwrites MultiAgentEnv's reset and step.
    https://docs.ray.io/en/latest/rllib-env.html#multi-agent-and-hierarchical
    """
    def __init__(self, env_config):
        super().__init__(env_config)
        # inherits attributes, obs and action space from parent env

        # how to aggregate rewards from multiple UEs (sum or min utility)
        self.reward_agg = env_config['reward']

        # tell RLlib about all agents = UEs that may ever be active, incl. UEs that only arrive later
        ue_ids = [ue.id for ue in self.ue_list]
        ue_ids += [str(self.last_ue_id + i + 1) for i in range(self.get_num_diff_ues() - self.num_ue)]
        self.possible_agents = ue_ids
        self.observation_spaces = {ue_id: self.observation_space for ue_id in ue_ids}
        self.action_spaces = {ue_id: self.action_space for ue_id in ue_ids}
        # last obs of UEs that departed in the current step
        self.departed_obs = {}

    @property
    def agents(self):
        """IDs of all currently active agents, ie, UEs. Required by RLlib. Varies if UEs arrive or depart."""
        # the UE list doesn't exist yet when RLlib's MultiAgentEnv accesses this in its constructor
        return [ue.id for ue in getattr(self, 'ue_list', [])]

    @agents.setter
    def agents(self, value):
        """Ignore attempts by RLlib's MultiAgentEnv to set the agents; they always follow from the UE list."""

    def prepare_departure(self, ue):
        """Save the last observation of the departing UE"""
        self.departed_obs[ue.id] = self.obs_to_numpy(self.get_ue_obs(ue))

    def step(self, action):
        """Same as in the parent env, but also properly end the trajectories of UEs that departed in this step"""
        self.departed_obs = {}
        obs, rewards, terminated, truncated, info = super().step(action)
        for ue_id, last_obs in self.departed_obs.items():
            # RLlib requires a last obs and reward. Neutral reward of 0 to not affect the total reward of active UEs.
            obs[ue_id] = last_obs
            rewards[ue_id] = 0
            terminated[ue_id] = False
            truncated[ue_id] = True
        return obs, rewards, terminated, truncated, info

    def get_ue_actions(self, action):
        """
        Retrieve the action per UE from the RL agent's action and return in in form of a dict.
        Does not yet apply actions to env.

        :param action: Action that depends on the agent type (single, central, multi)
        :return: Dict that consistently (indep. of agent type) maps UE (object) --> action
        """
        # get action for each UE based on ID
        return {ue: action[ue.id] for ue in self.ue_list if ue.id in action}

    def get_obs(self):
        """Return next obs: Dict with UE --> obs"""
        obs = {}
        for ue in self.ue_list:
            obs[ue.id] = self.obs_to_numpy(self.get_ue_obs(ue))
        return obs

    def step_reward(self, rewards):
        """
        Return rewards as they are but use UE ID as key instead of UE itself.
        The reward key needs to be same as obs key & sortable not just hashable.
        """
        # sum_rewards = sum(rewards.values())
        # return {ue.id: sum_rewards for ue in rewards.keys()}
        # return {ue.id: r for ue, r in rewards.items()}

        # variant: add aggregated utility of UEs at the same BS
        new_rewards = {}
        for ue, r in rewards.items():
            # initialize to own utility in case the UE is not connected to any BS and has no neighbors
            # agg_util = r
            agg_util = ue.utility

            # neighbors include the UE itself
            # neighbors = ue.ues_at_same_bs()

            # new idea: get avg QoE of all UEs that are connected to any BS *in range*
            # ie, include BS that the current UE is in range of but not connected to
            bs_in_range = [bs for bs in self.bs_list if bs.can_connect(ue.pos)]
            # if len(neighbors) > 0:
            if len(bs_in_range) > 0:
                # aggregate utility of different UEs as configured
                if self.reward_agg == 'avg':
                    # again: need to use AVG not sum since the total number of UEs in the neighborhood is changing!
                    # calc weighted avg depending on number of UEs per BS
                    num_neighbors = sum([bs.num_conn_ues for bs in bs_in_range])
                    if num_neighbors > 0:
                        total_util_neighbors = sum([bs.total_utility for bs in bs_in_range])
                        # include own QoE explicitly if the UE is not connected itself
                        if len(ue.bs_dr) == 0:
                            agg_util = (total_util_neighbors + ue.utility) / (num_neighbors + 1)
                        # else, the UE is part of the total_util_neighbors already
                        else:
                            agg_util = total_util_neighbors / num_neighbors

                elif self.reward_agg == 'sum':
                    # old reward based on sum utility at competing set
                    # IMPORTANT: using a sum here is bad! in high load, all UEs have neg. utility/reward and summing up
                    # may lead to worse reward than simply disconnecting from all cells (-1). not what we want!
                    # instead, avg over all neighbors' reward
                    # for central deepcomp, it's not as important because it's always a fix set of UEs (all)
                    neighbors = ue.ues_at_same_bs()
                    agg_util = sum([rewards[neighbor] for neighbor in neighbors])

                elif self.reward_agg == 'min':
                    # agg_util = min([rewards[neighbor] for neighbor in neighbors])

                    # alternative: min QoE over all neighboring BS; always include own QoE (in case not connected)
                    agg_util = min([bs.min_utility for bs in bs_in_range] + [ue.utility])
                else:
                    raise NotImplementedError(f"Unexpected reward aggregation: {self.reward_agg}")
            new_rewards[ue.id] = agg_util
            self.log.debug('Reward', ue=ue, own_r=r, bs_in_range=bs_in_range, agg_util=agg_util)
        return new_rewards

    def terminated(self):
        """Return dict: UE --> terminated?"""
        terminated = super().terminated()
        return {**{ue.id: terminated for ue in self.ue_list}, '__all__': terminated}

    def truncated(self):
        """Return dict: UE --> truncated?"""
        truncated = super().truncated()
        return {**{ue.id: truncated for ue in self.ue_list}, '__all__': truncated}

    def info(self):
        """Return info for each UE as dict. Required by RLlib to be similar to obs."""
        info_dict = super().info()
        return {ue.id: info_dict for ue in self.ue_list}


class SeqMultiAgentMobileEnv(MultiAgentMobileEnv):
    """
    Multi-agent env where all agents observe and act sequentially rather than simultaneously within each time step.
    All agents act sequentially within a single time step before they move and time increments.
    """
    def __init__(self, env_config):
        super().__init__(env_config)
        # order of UEs to make sequential decisions; for now identical to list order
        self.ue_order = self.ue_list
        self.ue_order_idx = 0
        self.curr_ue = self.ue_order[self.ue_order_idx]

    def get_obs(self):
        """Return only obs for current UE, such that only this UE acts"""
        return {self.curr_ue.id: self.obs_to_numpy(self.get_ue_obs(self.curr_ue))}

    def step_reward(self, rewards):
        """Only reward for current UE. Calc as before"""
        new_rewards = super().step_reward(rewards)
        return {self.curr_ue.id: new_rewards[self.curr_ue.id]}

    def terminated(self):
        """Only return for current UE and all"""
        terminated = super().terminated()
        return {ue_id: terminated[ue_id] for ue_id in (self.curr_ue.id, '__all__')}

    def truncated(self):
        """Only return for current UE and all"""
        truncated = super().truncated()
        return {ue_id: truncated[ue_id] for ue_id in (self.curr_ue.id, '__all__')}

    def info(self):
        """Same for info: Only for curr UE. Then increment to next UE since it's the last operation in the step"""
        info_dict = super().info()
        return {self.curr_ue.id: info_dict}

    def step(self, action):
        """Overwrite step to do sequential steps per agent without moving UEs and incrementing time in each step"""
        # when reaching the last UE in the order, move time, UEs, etc
        # if self.ue_order_idx >= len(self.ue_order):
        #     self.ue_order_idx = 0
        #     # move UEs, update drs, increment time
        #     self.move_ues()
        #     self.update_ue_drs_rewards(penalties=None, update_only=True)
        #     self.time += 1
        # self.curr_ue = self.ue_order[self.ue_order_idx]

        # same as in normal step
        prev_obs = self.obs
        action_dict = self.get_ue_actions(action)
        penalties = self.apply_ue_actions(action_dict)
        rewards = self.update_ue_drs_rewards(penalties=penalties)

        # increment UE idx to now handle next user; but do not move or increment time
        if self.ue_order_idx + 1 < len(self.ue_order):
            self.ue_order_idx += 1
        else:
            self.ue_order_idx = 0
            # move UEs, update drs, increment time
            self.move_ues()
            self.update_ue_drs_rewards(penalties=None, update_only=True)
            self.time += 1
        self.curr_ue = self.ue_order[self.ue_order_idx]

        self.obs = self.get_obs()
        reward = self.step_reward(rewards)
        terminated = self.terminated()
        truncated = self.truncated()
        info = self.info()
        self.log.info("Step", time=self.time, prev_obs=prev_obs, action=action, reward=reward, next_obs=self.obs,
                      terminated=terminated, truncated=truncated)
        return self.obs, reward, terminated, truncated, info
