import logging

import gymnasium as gym
import numpy as np
import structlog
from structlog.stdlib import LoggerFactory
from structlog_round import FloatRounder

from deepcomp.util.constants import LOG_ROUND_DIGITS


class NonMutatingFloatRounder(FloatRounder):
    """
    Round floats just for logging. The original FloatRounder also modifies the logged lists, dicts, and arrays in place,
    e.g., it would round the observations and turn them into lists, which are then passed to the agent.
    """
    def _round(self, value):
        if isinstance(value, dict):
            return {k: self._round(v) for k, v in value.items()}
        if isinstance(value, (list, np.ndarray)):
            return [self._round(v) for v in value]
        if isinstance(value, np.generic):
            value = value.item()
        return super()._round(value)


def config_logging():
    """Configure logging using structlog, stdlib logging, and custom float rounder to round to spec numb digits"""
    logging.basicConfig(level=logging.INFO)
    logging.getLogger('deepcomp').setLevel(logging.WARNING)
    logging.getLogger('deepcomp.main').setLevel(logging.INFO)
    logging.getLogger('deepcomp.util.simulation').setLevel(logging.INFO)
    # logging.getLogger('deepcomp.env.entities.user').setLevel(logging.DEBUG)
    # logging.getLogger('deepcomp.env.multi_ue.multi_agent').setLevel(logging.DEBUG)
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    gym.logger.min_level = gym.logger.ERROR
    # structlog.configure(logger_factory=LoggerFactory())
    structlog.configure(logger_factory=LoggerFactory(),
                        processors=[
                            structlog.stdlib.filter_by_level,
                            NonMutatingFloatRounder(digits=LOG_ROUND_DIGITS, not_fields=['sinr', 'signal', 'interference']),
                            structlog.dev.ConsoleRenderer()
    ])
