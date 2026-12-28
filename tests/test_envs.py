"""Test that the envs implement the Gymnasium and RLlib interfaces and that observations are not changed by logging"""
import random
import sys

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

from deepcomp.util.callbacks import CustomMetricCallbacks
from deepcomp.util.cli import setup_cli
from deepcomp.util.env_setup import create_env_config
from deepcomp.util.logs import NonMutatingFloatRounder


def create_env(monkeypatch, *cli_args):
    monkeypatch.setattr(sys, 'argv', ['deepcomp', '--env', 'small', '--seed', '42', *cli_args])
    config = create_env_config(setup_cli())
    return config.env(config.env_config)


@pytest.mark.parametrize('cli_args', [
    ['--agent', 'single', '--ues', '1'],
    ['--agent', 'central', '--ues', '2'],
    ['--agent', 'central', '--ues', '2', '--ue-arrival', 'updownupdown'],
])
def test_single_agent_env(monkeypatch, cli_args):
    env = create_env(monkeypatch, '--eps-length', '50', *cli_args)
    check_env(env, skip_render_check=True)

    obs, _ = env.reset()
    for t in range(50):
        assert env.observation_space.contains(obs)
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert not terminated
        assert truncated == (t == 49)


@pytest.mark.parametrize('cli_args', [
    ['--ues', '2'],
    ['--ues', '2', '--ue-arrival', 'updownupdown'],
    ['--ues', '2', '--ue-arrival', '3up2down'],
    ['--ues', '1', '--new-ue-interval', '10'],
])
def test_multi_agent_env(monkeypatch, cli_args):
    env = create_env(monkeypatch, '--agent', 'multi', '--eps-length', '50', *cli_args)
    for _ in range(3):
        departed = set()
        obs, _ = env.reset()
        for t in range(50):
            assert set(obs) <= set(env.possible_agents)
            for ue_id, ue_obs in obs.items():
                assert env.observation_spaces[ue_id].contains(ue_obs)
            active = [ue_id for ue_id in obs if ue_id not in departed]
            actions = {ue_id: random.randrange(env.num_bs + 1) for ue_id in active}

            obs, rewards, terminated, truncated, _ = env.step(actions)
            # every UE that acted gets an obs and a reward, even if it just departed
            assert set(actions) <= set(obs) == set(rewards)
            # IDs of departed UEs are never reused within an episode
            assert departed.isdisjoint(obs)
            assert not any(terminated.values())
            assert truncated['__all__'] == (t == 49)
            if not truncated['__all__']:
                departed |= {ue_id for ue_id, trunc in truncated.items() if trunc}
                assert departed.isdisjoint(env.agents)


def test_cont_train(monkeypatch):
    """With continuous training, a reset starts a new episode but continues from the current state"""
    env = create_env(monkeypatch, '--agent', 'multi', '--ues', '2', '--eps-length', '10', '--cont-train')
    env.reset()
    for t in range(1, 31):
        _, _, _, truncated, _ = env.step({'1': 0, '2': 0})
        assert env.time == t
        assert truncated['__all__'] == (t % 10 == 0)
        if truncated['__all__']:
            env.reset()


def test_logging_does_not_change_data():
    obs = {'dr': np.array([0.123456], dtype=np.float32), 'nested': [0.123456]}
    event = NonMutatingFloatRounder(digits=3)(None, None, {'obs': obs})
    assert event['obs'] == {'dr': [0.123], 'nested': [0.123]}
    assert isinstance(obs['dr'], np.ndarray)
    assert obs['nested'] == [0.123456]


def test_callback_info_with_departure(monkeypatch):
    """Metrics have to be available in each step, even if the first UE departs and therefore has no info"""
    env = create_env(monkeypatch, '--approach', 'ddcomp', '--ues', '3', '--eps-length', '10')
    env.ue_arrival = {3: -1}
    remove_ue = env.remove_ue
    monkeypatch.setattr(env, 'remove_ue', lambda: remove_ue(ue_idx=0))
    obs, info = env.reset()
    episode = MultiAgentEpisode(observation_space=env.observation_spaces, action_space=env.action_spaces)
    episode.add_env_reset(observations=obs, infos=info)
    departed = []
    for _ in range(5):
        actions = {ue_id: 0 for ue_id in env.agents}
        obs, rewards, terminated, truncated, info = env.step(actions)
        departed += env.departed_obs
        episode.add_env_step(obs, actions, rewards, info, terminateds=terminated, truncateds=truncated)
        assert 'sum_utility' in CustomMetricCallbacks.get_info(episode)['scalar_metrics']
    assert departed == ['1']


@pytest.mark.parametrize('approach', ['deepcomp', 'ddcomp', 'd3comp'])
def test_cont_train_rejects_unlimited_ues(monkeypatch, approach):
    """New UEs at a fixed interval would add up forever without resets"""
    with pytest.raises(AssertionError, match="--new-ue-interval"):
        create_env(monkeypatch, '--approach', approach, '--ues', '1', '--new-ue-interval', '10', '--cont-train')
