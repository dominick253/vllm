# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online FP8 quantization of the Qwen4Exp XPU hyper-connection mixers.

CPU-only: builds the HC projections with a `quantization_config.targets`
online config on top of a partially quantized FP8 checkpoint config and checks
which quantization method each projection resolves to.
"""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import vllm.models.qwen4_exp.xpu.hyperconnection as hc_module
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
)
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.models.qwen4_exp.xpu.hyperconnection import GatedResidual

XPU_DIR = Path(hc_module.__file__).parent

# W8A16: per-output-channel FP8 weights, activations stay BF16.
W8A16 = {"weight": "fp8_per_channel_static", "activation": None}
PER_LAYER_PREFIX = "model.layers.3.attn_hyper_connection"
MIXER_PREFIX = "model.hyper_connection_mixer"
# rank 32 / width 256 satisfy hc_up_gate_mix_triton_supported.
HC_CFG = HyperConnectionConfig(hc_count=4, hidden_size=64, hc_lowrank=32)

# Packed mapping of Qwen4ExpForCausalLM (fused HC shard names).
PACKED = {
    "input_mix_weight_down_block_inject": [
        "input_mix_weight_down",
        "block_inject_weight",
        "_input_mix_padding",
    ],
}

ALL_HC_TARGETS = {
    "*hyper_connection.input_mix_weight_down_block_inject": W8A16,
    "*hyper_connection.input_mix_weight_up": W8A16,
    "*hyper_connection_mixer.input_mix_weight_down": W8A16,
    "*hyper_connection_mixer.input_mix_weight_up": W8A16,
}


class _DummyKernel:
    """Stands in for the XPU W8A16 kernel, which needs an XPU device."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def process_weights_after_loading(self, layer) -> None:
        pass

    def input_quant_key(self):
        return None


@pytest.fixture
def hc_env(monkeypatch):
    # No device is visible, so a full VllmConfig cannot be built: the online
    # method only reads `model_config.dtype` from the current config.
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(quantization_config=None, dtype=torch.bfloat16)
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.fp8."
        "get_current_vllm_config",
        lambda: vllm_config,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.fp8."
        "init_wfp8_a16_linear_kernel",
        lambda *args, **kwargs: _DummyKernel(),
    )
    monkeypatch.setattr(
        "vllm.platforms.current_platform.verify_quantization",
        lambda *args, **kwargs: None,
        raising=False,
    )
    return vllm_config


def _checkpoint_config(targets: dict | None) -> Fp8Config:
    """FP8 checkpoint config whose ignore list splits the fused HC shards."""
    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        # Only one shard of the fused linear is ignored: passing this config to
        # the fused layer directly would raise in is_layer_skipped.
        ignored_layers=[
            f"{PER_LAYER_PREFIX}.input_mix_weight_down",
            f"{PER_LAYER_PREFIX}.input_mix_weight_up",
            f"{MIXER_PREFIX}.input_mix_weight_down",
            f"{MIXER_PREFIX}.input_mix_weight_up",
        ],
        weight_block_size=[128, 128],
    )
    config.packed_modules_mapping = PACKED
    if targets is not None:
        config.online_quantization_config = OnlineQuantizationConfig(
            QuantizationConfigArgs(targets=targets)
        )
    return config


def _build(quant_config, *, use_combine: bool, prefix: str) -> GatedResidual:
    return GatedResidual(
        HC_CFG, use_combine=use_combine, prefix=prefix, quant_config=quant_config
    )


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_targets_resolve_online_fp8_for_per_layer_hc(hc_env) -> None:
    hc = _build(
        _checkpoint_config(ALL_HC_TARGETS), use_combine=True, prefix=PER_LAYER_PREFIX
    )
    down = hc.input_mix_weight_down_block_inject
    assert isinstance(down.quant_method, Fp8PtpcOnlineLinearMethod)
    assert isinstance(hc.input_mix_weight_up.quant_method, Fp8PtpcOnlineLinearMethod)
    # W8A16: activations are not quantized.
    assert down.quant_method.activation_quant_key is None
    # The padded merge keeps its 16-row padding in the online weight shape.
    assert tuple(down.weight.shape) == (
        HC_CFG.hc_lowrank + HC_CFG.hc_count + hc.pad_size,
        hc.hyper_hidden_size,
    )


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_targets_resolve_online_fp8_for_final_mixer(hc_env) -> None:
    hc = _build(
        _checkpoint_config(ALL_HC_TARGETS), use_combine=False, prefix=MIXER_PREFIX
    )
    assert isinstance(hc.input_mix_weight_down.quant_method, Fp8PtpcOnlineLinearMethod)
    assert isinstance(hc.input_mix_weight_up.quant_method, Fp8PtpcOnlineLinearMethod)


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_only_targeted_hc_layers_are_quantized(hc_env) -> None:
    targets = {"*hyper_connection.input_mix_weight_up": W8A16}
    hc = _build(_checkpoint_config(targets), use_combine=True, prefix=PER_LAYER_PREFIX)
    assert isinstance(hc.input_mix_weight_up.quant_method, Fp8PtpcOnlineLinearMethod)
    assert isinstance(
        hc.input_mix_weight_down_block_inject.quant_method, UnquantizedLinearMethod
    )


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
@pytest.mark.parametrize("config_kind", ["none", "checkpoint_only", "other_targets"])
def test_without_hc_targets_everything_stays_unquantized(hc_env, config_kind) -> None:
    quant_config = {
        "none": None,
        "checkpoint_only": _checkpoint_config(None),
        "other_targets": _checkpoint_config({"*self_attn.o_proj": W8A16}),
    }[config_kind]
    for use_combine, prefix in ((True, PER_LAYER_PREFIX), (False, MIXER_PREFIX)):
        hc = _build(quant_config, use_combine=use_combine, prefix=prefix)
        for layer in (
            hc.input_mix_weight_up,
            hc.input_mix_weight_down_block_inject
            if use_combine
            else hc.input_mix_weight_down,
        ):
            assert type(layer.quant_method) is UnquantizedLinearMethod
            assert layer.weight.dtype == torch.bfloat16
        assert hc._use_hc_up_gate_mix_triton is True


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_triton_up_gate_mix_is_disabled_when_up_is_quantized(
    hc_env, monkeypatch
) -> None:
    """FP8 bytes of the up weight must never reach the BF16 Triton kernel."""
    targets = {"*hyper_connection.input_mix_weight_up": W8A16}
    hc = _build(_checkpoint_config(targets), use_combine=True, prefix=PER_LAYER_PREFIX)
    assert hc._use_hc_up_gate_mix_triton is False

    calls: list[str] = []
    monkeypatch.setattr(
        hc_module,
        "hc_up_gate_mix_triton",
        lambda *a, **k: pytest.fail("Triton path read the quantized up weight"),
    )
    monkeypatch.setattr(
        hc_module,
        "hc_gate_mix",
        lambda xn, gate, count: calls.append("gate_mix") or xn[:, : xn.shape[1] // 4],
    )
    hc.input_mix_weight_up.forward = lambda x: (
        calls.append("up_forward") or x.new_zeros(x.shape[0], hc.hyper_hidden_size)
    )
    rows = 512  # at the Triton cutover
    hc._up_gate_mix(
        torch.zeros(rows, HC_CFG.hc_lowrank, dtype=torch.bfloat16),
        torch.zeros(rows, hc.hyper_hidden_size, dtype=torch.bfloat16),
    )
    assert calls == ["up_forward", "gate_mix"]


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_triton_up_gate_mix_enabled_when_only_down_is_quantized(hc_env) -> None:
    """Quantizing only the down/inject merge leaves the BF16 up weight alone."""
    targets = {"*hyper_connection.input_mix_weight_down_block_inject": W8A16}
    hc = _build(_checkpoint_config(targets), use_combine=True, prefix=PER_LAYER_PREFIX)
    assert hc._use_hc_up_gate_mix_triton is True


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_padded_down_inject_rows_get_a_finite_positive_scale(hc_env) -> None:
    """The zero padding rows must not produce a 0/NaN per-channel scale."""
    targets = {"*hyper_connection.input_mix_weight_down_block_inject": W8A16}
    hc = _build(_checkpoint_config(targets), use_combine=True, prefix=PER_LAYER_PREFIX)
    linear = hc.input_mix_weight_down_block_inject
    rows = HC_CFG.hc_lowrank + HC_CFG.hc_count
    weight = torch.zeros(rows + hc.pad_size, hc.hyper_hidden_size, dtype=torch.bfloat16)
    weight[:rows] = torch.randn(rows, hc.hyper_hidden_size).to(torch.bfloat16)
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    method = linear.quant_method
    method.get_weight_for_quantization = lambda layer: layer.weight
    method.process_weights_after_loading(linear)

    scale = linear.weight_scale
    assert torch.isfinite(scale).all()
    assert (scale > 0).all()
    qweight = linear.weight  # transposed [K, N]
    assert not torch.isnan(qweight.to(torch.float32)).any()
    assert not qweight.t()[rows:].to(torch.float32).any()


def _gated_residual_calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text())
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "GatedResidual"
    ]


@pytest.mark.parametrize("filename", ["model.py", "mtp.py"])
def test_every_gated_residual_site_threads_the_quant_config(filename: str) -> None:
    """Per-layer HCs, the final mixer and the MTP mixer all receive the config."""
    calls = _gated_residual_calls(XPU_DIR / filename)
    assert calls, f"no GatedResidual construction in {filename}"
    for call in calls:
        assert "quant_config" in {kw.arg for kw in call.keywords}, (
            f"{filename}:{call.lineno} GatedResidual lacks quant_config"
        )


def test_gated_residual_accepts_quant_config() -> None:
    assert "quant_config" in inspect.signature(GatedResidual.__init__).parameters
