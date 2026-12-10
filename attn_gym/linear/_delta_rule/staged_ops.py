# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Torch-only operator contracts shared by the warpdrive staged KDA and GDN handles.

A split staged call plans its summary pieces with Triton and gathers its summaries from the
composed maps by device bounds; both are registered operators with fakes so graph tracers
(``make_fx``, ``torch.compile``) record them. Implementations live in
``attn_gym.linear._delta_rule.warpdrive.drivers.staged`` and load on first dispatch.
"""

from __future__ import annotations

import importlib

import torch

from attn_gym.linear._lazy import register_lazy_cuda_impls

# ``v`` is the packed ``[T, H, V]`` values; ``variant`` names the staged variant ("kda", "gdn").
# Returns the plan tables ``(work_items, work_count, cu_pieces, main_rows)``.
torch.library.define(
    "attn_gym::delta_rule_warpdrive_plan",
    "(Tensor cu_seqlens, Tensor v, str variant) -> (Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::delta_rule_warpdrive_summary_rows",
    "(Tensor maps, Tensor cu_seqlens, Tensor bounds) -> Tensor",
)


def _staged():
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.drivers.staged")
    except ImportError as error:
        raise ImportError("the warpdrive staged backend requires attn-gym[linear]") from error


register_lazy_cuda_impls(
    _staged,
    {
        "delta_rule_warpdrive_plan": "_plan_tables_cuda",
        "delta_rule_warpdrive_summary_rows": "_summary_rows_cuda",
    },
)


@torch.library.register_fake("attn_gym::delta_rule_warpdrive_plan")
def _plan_fake(cu_seqlens: torch.Tensor, v: torch.Tensor, variant: str):
    # The plan's sizes are host functions of the shapes and SM count.
    staged = _staged()
    tokens, heads = v.shape[:2]
    capacity = staged.plan_capacity(variant, tokens, cu_seqlens.shape[0] - 1, heads, v.device)
    return (
        cu_seqlens.new_empty((capacity * heads, staged.WORK_ITEM_FIELDS), dtype=torch.int32),
        cu_seqlens.new_empty((1,), dtype=torch.int32),
        cu_seqlens.new_empty((capacity + 1,), dtype=torch.int32),
        cu_seqlens.new_empty((cu_seqlens.shape[0],), dtype=torch.int32),
    )


@torch.library.register_fake("attn_gym::delta_rule_warpdrive_summary_rows")
def _summary_rows_fake(maps: torch.Tensor, cu_seqlens: torch.Tensor, bounds: torch.Tensor):
    del cu_seqlens
    return maps.new_empty((bounds.shape[0], *maps.shape[1:]))


plan_op = torch.ops.attn_gym.delta_rule_warpdrive_plan.default
summary_rows_op = torch.ops.attn_gym.delta_rule_warpdrive_summary_rows.default
