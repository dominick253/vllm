# SPDX-License-Identifier: Apache-2.0
"""Give each XPU worker process only its own card.

When one Level Zero context holds several cards, every device allocation on
one card gets an equal-size GTT (host RAM) mirror on the other cards
(measured on dual Arc Pro B70, xe, kernel 7.0: a 6 GiB `xpu:0` tensor showed
6 GiB `drm-resident-gtt` on the second card and -6 GiB MemAvailable). A TP
engine then needs host RAM equal to its whole VRAM footprint. Starting each
worker with ZE_AFFINITY_MASK set to its own card keeps allocations in VRAM.

Opt in with VLLM_XPU_ISOLATE_RANK_DEVICES=1; ZE_AFFINITY_MASK must list the
cards, local rank i getting the i-th entry.
"""

from collections.abc import Mapping

ENV_FLAG = "VLLM_XPU_ISOLATE_RANK_DEVICES"
MASK_ENV = "ZE_AFFINITY_MASK"


def rank_isolation(
    env: Mapping[str, str], local_rank: int
) -> tuple[str, list[int]] | None:
    """Return (child mask, physical ids of all ranks), or None when disabled."""
    if env.get(ENV_FLAG, "0") != "1":
        return None
    mask = env.get(MASK_ENV, "")
    if not mask:
        raise ValueError(f"{ENV_FLAG}=1 requires {MASK_ENV} to list the cards")
    entries = [entry.strip() for entry in mask.split(",")]
    if local_rank >= len(entries):
        raise ValueError(
            f"local rank {local_rank} has no card in {MASK_ENV}={mask}"
        )
    return entries[local_rank], [int(entry) for entry in entries]
