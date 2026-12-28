"""Test training, saving, and loading RLlib PPO agents"""
import sys

import pytest
import ray

from deepcomp.agent.ppo import PPOAgent
from deepcomp.util.cli import setup_cli
from deepcomp.util.env_setup import create_env_config


@pytest.fixture(scope='module', autouse=True)
def ray_instance():
    ray.init(num_cpus=1, include_dashboard=False, log_to_driver=False)
    yield
    ray.shutdown()


@pytest.mark.parametrize('cli_args', [
    ['--approach', 'deepcomp'],
    ['--approach', 'ddcomp'],
    ['--approach', 'd3comp', '--ue-arrival', 'updownupdown'],
    ['--approach', 'deepcomp', '--lstm'],
    ['--approach', 'ddcomp', '--lstm'],
])
def test_train_save_load(monkeypatch, tmp_path, cli_args):
    monkeypatch.setattr(sys, 'argv', ['deepcomp', '--env', 'small', '--ues', '2', '--seed', '42', '--workers', '0',
                                      '--eps-length', '50', '--batch-size', '128', *cli_args])
    config = create_env_config(setup_cli())
    algo = config.build_algo()
    result = algo.train()
    assert 'sum_utility' in result['env_runners']['custom_metrics']
    algo.save_to_path(str(tmp_path / 'checkpoint'))
    algo.stop()

    env = config.env(config.env_config)
    agent = PPOAgent(str(tmp_path / 'checkpoint'))
    obs, _ = env.reset()
    if not config.is_multi_agent:
        agent.check_spaces(env.observation_space, env.action_space)
        state = None
        for _ in range(3):
            action, state = agent.compute_action(obs, state=state)
            obs, *_ = env.step(action)
        assert (state is not None) == ('--lstm' in cli_args)
        return

    for ue_id in env.possible_agents:
        agent.check_spaces(env.observation_space, env.action_space, policy_id=config.policy_mapping_fn(ue_id))
    actions = {ue_id: agent.compute_action(ue_obs, policy_id=config.policy_mapping_fn(ue_id))[0]
               for ue_id, ue_obs in obs.items()}
    env.step(actions)


def test_mismatching_env(monkeypatch, tmp_path):
    """A central agent only works for the number of UEs it was trained for"""
    def create_config(num_ues):
        monkeypatch.setattr(sys, 'argv', ['deepcomp', '--env', 'small', '--ues', str(num_ues), '--workers', '0'])
        return create_env_config(setup_cli())

    algo = create_config(2).build_algo()
    algo.save_to_path(str(tmp_path / 'checkpoint'))
    algo.stop()

    config = create_config(3)
    env = config.env(config.env_config)
    with pytest.raises(ValueError, match="Observation shape"):
        PPOAgent(str(tmp_path / 'checkpoint')).check_spaces(env.observation_space, env.action_space)
