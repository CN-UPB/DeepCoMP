from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode


class CustomMetricCallbacks(RLlibCallback):
    """
    Callbacks for including custom scalar metrics for monitoring with tensorboard
    https://docs.ray.io/en/latest/rllib/metrics-logger.html
    """
    @staticmethod
    def get_info(episode):
        """Return the latest info dict for the given episode"""
        info = episode.get_infos(-1)
        # different treatment for multi-agent envs where we need to get the info dict from a specific UE
        if isinstance(episode, MultiAgentEpisode):
            # get the first non-empty info dict (it's the same for all UEs, but empty for UEs that just departed)
            info = next((ue_info for ue_info in info.values() if ue_info), None)
        return info

    def on_episode_step(self, *, episode, **kwargs):
        info = self.get_info(episode)
        # sum up all custom scalar metrics in the info dict over all time steps inside the episode
        if info is not None and 'scalar_metrics' in info:
            for metric_name, metric_value in info['scalar_metrics'].items():
                eps_metric_name = f'eps_{metric_name}'
                episode.custom_data[metric_name] = metric_value
                episode.custom_data[eps_metric_name] = episode.custom_data.get(eps_metric_name, 0) + metric_value

    def on_episode_end(self, *, episode, env_runner, metrics_logger, **kwargs):  # skipcq: PYL-R0201
        # log the scalar metrics at the end of the episode and their sum over the episode; averaged over episodes
        for metric_name, metric_value in episode.custom_data.items():
            metrics_logger.log_value(('custom_metrics', metric_name), metric_value, reduce='mean',
                                     window=env_runner.config.metrics_num_episodes_for_smoothing)
