# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""
Utilities to save and load models.
"""
import functools
import inspect

import torch


def set_state(model, state, quantizer=None):
    """Set the state on a given model."""
    if state.get('__quantized'):  # vendored: quantized (diffq) checkpoints are not supported
        raise ValueError("Quantized Demucs checkpoints are not supported.")
    model.load_state_dict(state)
    return state


def capture_init(init):
    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        self._init_args_kwargs = (args, kwargs)
        init(self, *args, **kwargs)

    return __init__
