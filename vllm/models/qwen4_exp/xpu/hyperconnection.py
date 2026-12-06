# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities — XPU model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). XPU copy of
`nvidia/hyperconnection.py`. This variant delays each HC combine to the following HC mix
boundary. HC glue kernels, including fused combine+RMSNorm, live in
`ops/hc.py`; projections remain standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.models.utils import maybe_prefix

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_triton,
    hc_up_gate_mix_triton_supported,
)


# ---------------------------------------------------------------------------
# Online quantization of the HC projections
# ---------------------------------------------------------------------------
class _HCTargetsQuantConfig(QuantizationConfig):
    """Routes only `quantization_config.targets` to the HC projections.

    The HC projections are never quantized by the checkpoint: its ignore list
    may name only some shards of the fused down+block-inject merge, which makes
    the checkpoint method raise on the fused layer. This view therefore keeps
    every HC projection unquantized (`UnquantizedLinearMethod`) except the ones
    a `targets` pattern selects, which resolve to the online method. It shares
    the online config (and its `quantized_layers` summary) and the model's
    packed-modules mapping with the checkpoint config it wraps.
    """

    def __init__(self, checkpoint_config: QuantizationConfig) -> None:
        # No super().__init__(): the packed mapping is shared, not copied.
        self._checkpoint_config = checkpoint_config
        self.online_quantization_config = checkpoint_config.online_quantization_config

    @property
    def packed_modules_mapping(self) -> dict[str, list[str]]:  # type: ignore[override]
        return self._checkpoint_config.packed_modules_mapping

    def get_name(self) -> Any:
        return "online"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "QuantizationConfig":
        raise NotImplementedError("Derived from a checkpoint quantization config.")

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None


def hc_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Quantization config for the HC projections, or None to keep them BF16.

    Only an online config with `targets` can select HC projections; every other
    configuration (none, checkpoint-only, `linear`/`moe` online) leaves them
    exactly as without quantization.
    """
    if quant_config is None:
        return None
    online = quant_config.online_quantization_config
    if online is None or online.args.targets is None:
        return None
    return _HCTargetsQuantConfig(quant_config)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output, it fuses its
    residual combine with the RMSNorm. A missing injection selects unit-weight
    combine. Final mixers use `use_combine=False` and do not produce a new
    injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject).
    Projections use their Linear module's GEMM dispatch; long prefills use
    the fused Triton up+gate-mix kernel. `quantization_config.targets` patterns
    (for example `*hyper_connection.input_mix_weight_up`) may quantize them
    online; a quantized up projection disables the Triton kernel, which reads
    the BF16 weight directly.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        quant_config = hc_quant_config(quant_config)
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is padded to 16 rows, as on NVIDIA, so
        # the checkpoint-native weight layout is unchanged.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )
        # The Triton kernel reads the up weight as BF16: not once it is FP8.
        up_is_unquantized = isinstance(
            self.input_mix_weight_up.quant_method, UnquantizedLinearMethod
        )
        self._use_hc_up_gate_mix_triton = (
            not envs.VLLM_BATCH_INVARIANT
            and up_is_unquantized
            and hc_up_gate_mix_triton_supported(
                self.input_mix_weight_up.weight, self.hc_count
            )
        )

    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Down projection + SiLU; also returns injection logits if combined."""
        if not self.use_combine:
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None

        down_and_injection = self.input_mix_weight_down_block_inject(xn)
        split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
        lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        return hc_silu(lowrank, self.hc_count), injection

    def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        """Up projection, sigmoid gate and gated mean over the HC streams."""
        # LoRA wraps the module after __init__; its delta must not be skipped.
        lora = not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        # 512 rows: the NVIDIA cutover, not re-tuned on XPU.
        if not lora and self._use_hc_up_gate_mix_triton and xn.shape[0] >= 512:
            return hc_up_gate_mix_triton(lowrank, xn, self.input_mix_weight_up.weight)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        return hc_gate_mix(xn, gate, self.hc_count)

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm. A missing injection applies the block output
        to every stream with unit weight.
        """
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
