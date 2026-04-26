# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Gemma-4 MoE expert-weight name mapping helper.

Covers all three forms emitted by the expert-weight iterator:

- Dotted-suffix form (2D quantized checkpoints):
  ``experts.0.down_proj.weight_scale``
- Underscore-suffix form (compressed-tensors pack-quantized 3D-fused
  expert checkpoints, exploded by the built-in ``_weight_iterator``):
  ``experts.0.down_proj_packed`` / ``experts.0.gate_proj_scale``
- Bare form (no suffix): ``experts.0.down_proj``

The underscore-suffix case is the regression for the loader bug where
3D-fused MoE expert weights from compressed-tensors W4A16 quants
(public repro: ``cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit``) raised a
``KeyError: 'layers.0.moe.experts.0.down_proj_packed'`` because
``Gemma4ForCausalLM.load_weights`` did not recognise the underscore
form and let those names fall through unbound.

The ``weight_name`` argument matches the form produced by
``FusedMoE.make_expert_params_mapping``:
``f"experts.{expert_id}.{ckpt_proj_name}."`` (with trailing dot).
"""

import pytest

from vllm.model_executor.models.gemma4 import _map_moe_expert_name


@pytest.mark.parametrize(
    "name, weight_name, param_name, expected",
    [
        # Underscore-suffix packed form (3D-fused regression case).
        (
            "model.layers.0.moe.experts.0.down_proj_packed",
            "experts.0.down_proj.",
            "experts.w2_",
            "model.layers.0.moe.experts.w2_weight_packed",
        ),
        # Underscore-suffix scale form.
        (
            "model.layers.0.moe.experts.0.gate_proj_scale",
            "experts.0.gate_proj.",
            "experts.w13_",
            "model.layers.0.moe.experts.w13_weight_scale",
        ),
        # Underscore-suffix shape form.
        (
            "model.layers.0.moe.experts.0.up_proj_shape",
            "experts.0.up_proj.",
            "experts.w13_",
            "model.layers.0.moe.experts.w13_weight_shape",
        ),
        # Underscore-suffix g_idx form.
        (
            "model.layers.0.moe.experts.0.down_proj_g_idx",
            "experts.0.down_proj.",
            "experts.w2_",
            "model.layers.0.moe.experts.w2_weight_g_idx",
        ),
        # Backward compat: dotted-suffix form (2D quantized).
        (
            "model.layers.0.moe.experts.0.down_proj.weight_scale",
            "experts.0.down_proj.",
            "experts.w2_",
            "model.layers.0.moe.experts.w2_weight_scale",
        ),
        # Backward compat: bare form (no suffix).
        (
            "model.layers.0.moe.experts.0.down_proj",
            "experts.0.down_proj.",
            "experts.w2_",
            "model.layers.0.moe.experts.w2_weight",
        ),
    ],
)
def test_map_moe_expert_name_known_forms(
    name: str, weight_name: str, param_name: str, expected: str
) -> None:
    assert _map_moe_expert_name(name, weight_name, param_name) == expected


@pytest.mark.parametrize(
    "name, weight_name, param_name",
    [
        # Unrelated parameter — no shard match.
        (
            "model.layers.0.self_attn.q_proj.weight",
            "experts.0.down_proj.",
            "experts.w2_",
        ),
        # Wrong shard — name references gate_proj but mapping is for down_proj.
        (
            "model.layers.0.moe.experts.0.gate_proj_packed",
            "experts.0.down_proj.",
            "experts.w2_",
        ),
    ],
)
def test_map_moe_expert_name_no_match(
    name: str, weight_name: str, param_name: str
) -> None:
    assert _map_moe_expert_name(name, weight_name, param_name) is None
