"""Agent configurations for Strafer navigation task.

This module provides RL algorithm configurations for training:
- RSL-RL (PPO) with standard MLP, RNN, or depth-RNN network

The depth runner's critic is a ``StraferDepthRNNModel`` (extends rsl_rl's
RNNModel with integrated depth encoding), its actor a ``StorePolicy`` (that
model with a memory of past camera views), and ``AffineBetaDistribution`` gives
bounded ``[-1, 1]`` actions.  All are resolved automatically by rsl_rl's
``resolve_callable()`` from the config's ``class_name`` field — no manual
registration is needed.

Exported here: the three runner configs, the bounded-action distribution, the
depth-RNN model, and the depth encoder.  ``demo_buffer`` is deliberately not
re-exported — it pulls in ``h5py``, which nothing else in this package needs;
import it by module path.
"""

from .rsl_rl_ppo_cfg import STRAFER_PPO_RUNNER_CFG, STRAFER_PPO_RECURRENT_RUNNER_CFG, STRAFER_PPO_DEPTH_RUNNER_CFG
from .distributions import AffineBetaDistribution, BetaDistributionCfg
from .depth_rnn_model import StraferDepthRNNModel
from .depth_encoders import DeFMDepthEncoder


__all__ = [
    "STRAFER_PPO_RUNNER_CFG",
    "STRAFER_PPO_RECURRENT_RUNNER_CFG",
    "STRAFER_PPO_DEPTH_RUNNER_CFG",
    "AffineBetaDistribution",
    "BetaDistributionCfg",
    "StraferDepthRNNModel",
    "DeFMDepthEncoder",
]
