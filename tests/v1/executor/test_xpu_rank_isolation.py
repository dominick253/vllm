# SPDX-License-Identifier: Apache-2.0
"""One device per XPU TP worker: each spawned rank sees only its own card.

With every card visible in one Level Zero context, each device allocation on
one card gets an equal-size GTT (host RAM) mirror on the other card, so a TP2
engine needs host RAM equal to its whole VRAM footprint. Pinning the child's
ZE_AFFINITY_MASK to its own card avoids that.
"""

import pytest

from vllm.v1.executor.xpu_rank_isolation import rank_isolation


def test_disabled_returns_none():
    assert rank_isolation({"ZE_AFFINITY_MASK": "0,1"}, local_rank=1) is None


def test_maps_rank_to_its_own_card():
    env = {"VLLM_XPU_ISOLATE_RANK_DEVICES": "1", "ZE_AFFINITY_MASK": "0,1"}
    assert rank_isolation(env, local_rank=0) == ("0", [0, 1])
    assert rank_isolation(env, local_rank=1) == ("1", [0, 1])


def test_respects_reordered_mask():
    env = {"VLLM_XPU_ISOLATE_RANK_DEVICES": "1", "ZE_AFFINITY_MASK": "3,2"}
    assert rank_isolation(env, local_rank=0) == ("3", [3, 2])


def test_requires_mask():
    with pytest.raises(ValueError):
        rank_isolation({"VLLM_XPU_ISOLATE_RANK_DEVICES": "1"}, local_rank=0)


def test_rank_out_of_range():
    env = {"VLLM_XPU_ISOLATE_RANK_DEVICES": "1", "ZE_AFFINITY_MASK": "0"}
    with pytest.raises(ValueError):
        rank_isolation(env, local_rank=1)
