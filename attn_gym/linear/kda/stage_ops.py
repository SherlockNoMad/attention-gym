# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Operators behind the staged KDA handles (``attn_gym.linear.kda.stages``), fused and warpdrive.

The staged handles split ``chunk_kda`` around a state exchange. Each stage that launches kernels is
one registered operator with a fake, so graph tracers (``make_fx``, ``torch.compile``) record the
stage instead of launching kernels on fake tensors; the handles stay plain Python around them.
Registration needs only torch; the backends load on first dispatch.

The fused backward ``run`` is three operators, not one: its phases release the recomputed tensors
at their last use, and an operator holds every input until it returns.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import NamedTuple

import torch

from attn_gym.linear._delta_rule.chunk_schedule import RaggedChunkMetadata, chunk_capacity
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._lazy import register_lazy_cuda_impls

_SPAN = "Tensor? cu_seqlens, Tensor? chunk_offsets"

torch.library.define(
    "attn_gym::kda_staged_fwd_factors",
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, "
    f"{_SPAN}, float scale, bool autotune, str schedule, bool fastmath)"
    " -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
)
_FWD_RUN_ARGS = (
    "(Tensor q, Tensor cumulative_gate, Tensor w, Tensor u, Tensor kg, Tensor aqk, "
    f"Tensor? initial_state, {_SPAN}, float scale, bool autotune, str schedule, bool fastmath)"
)
torch.library.define("attn_gym::kda_staged_fwd_run", f"{_FWD_RUN_ARGS} -> Tensor")
torch.library.define(
    "attn_gym::kda_staged_fwd_run_with_state", f"{_FWD_RUN_ARGS} -> (Tensor, Tensor)"
)
_BWD_PREPARE_ARGS = (
    "(Tensor q, Tensor k, Tensor v, Tensor cumulative_gate, Tensor beta, {factors}"
    f"Tensor d_output, Tensor? initial_state, {_SPAN}, float scale, bool autotune, "
    "str schedule, bool fastmath)"
)
torch.library.define(
    "attn_gym::kda_staged_bwd_prepare",
    _BWD_PREPARE_ARGS.format(factors="Tensor aqk, Tensor akk, ")
    + " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
# A tape without the forward's factors recomputes them; the factors are outputs here, never
# aliases of inputs.
torch.library.define(
    "attn_gym::kda_staged_bwd_prepare_recompute",
    _BWD_PREPARE_ARGS.format(factors="")
    + " -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
# ``initial_state``'s presence requests its cotangent; the kernel does not read its values.
_BWD_DELTA_H_ARGS = (
    "(Tensor qg, Tensor kg, Tensor w, Tensor d_output, Tensor aqk, Tensor cumulative_gate, "
    f"{{initial_state}}Tensor? d_final_state, {_SPAN}, float scale, bool fastmath)"
)
torch.library.define(
    "attn_gym::kda_staged_bwd_delta_h",
    _BWD_DELTA_H_ARGS.format(initial_state="") + " -> (Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_staged_bwd_delta_h_with_state_grad",
    _BWD_DELTA_H_ARGS.format(initial_state="Tensor initial_state, ")
    + " -> (Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_staged_bwd_wy",
    "(Tensor q, Tensor k, Tensor v, Tensor v_new, Tensor cumulative_gate, Tensor beta, "
    f"Tensor akk, Tensor h, Tensor d_output, Tensor dh, Tensor dv, {_SPAN}, float scale, "
    "bool fastmath) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_staged_bwd_intra",
    "(Tensor q, Tensor k, Tensor cumulative_gate, Tensor beta, Tensor d_aqk, Tensor d_akk, "
    f"Tensor dq, Tensor dk, Tensor dbeta, Tensor dgate, {_SPAN}, bool autotune, bool fastmath)"
    " -> (Tensor, Tensor, Tensor, Tensor)",
)


def _chunk_backend():
    try:
        return importlib.import_module("attn_gym.linear.kda.impl.chunk")
    except ImportError as error:
        raise ImportError("chunk_kda_prepare requires CUDA with Triton support") from error


register_lazy_cuda_impls(
    _chunk_backend,
    {
        "kda_staged_fwd_factors": "_staged_fwd_factors_cuda",
        "kda_staged_fwd_run": "_staged_fwd_run_cuda",
        "kda_staged_fwd_run_with_state": "_staged_fwd_run_with_state_cuda",
        "kda_staged_bwd_prepare": "_staged_bwd_prepare_cuda",
        "kda_staged_bwd_prepare_recompute": "_staged_bwd_prepare_recompute_cuda",
        "kda_staged_bwd_delta_h": "_staged_bwd_delta_h_cuda",
        "kda_staged_bwd_delta_h_with_state_grad": "_staged_bwd_delta_h_with_state_grad_cuda",
        "kda_staged_bwd_wy": "_staged_bwd_wy_cuda",
        "kda_staged_bwd_intra": "_staged_bwd_intra_cuda",
    },
)


def _capacity(tokens: int, cu_seqlens: torch.Tensor | None) -> int:
    """The launch's chunk capacity, as ``RaggedChunkMetadata`` derives it from shapes."""
    if cu_seqlens is None:
        return tokens // _CHUNK_SIZE
    return chunk_capacity(tokens, cu_seqlens.shape[0] - 1, _CHUNK_SIZE)


def _sequences(q: torch.Tensor, cu_seqlens: torch.Tensor | None) -> int:
    return q.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1


def _factor(q: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    """An ``Aqk``/``Akk``-shaped ``[B, T, H, BT]`` tensor."""
    return q.new_empty((*q.shape[:3], _CHUNK_SIZE), dtype=dtype)


def _state(q: torch.Tensor, value_dim: int, cu_seqlens: torch.Tensor | None) -> torch.Tensor:
    """One FP32 ``[N, H, V, K]`` state per sequence."""
    return q.new_empty(
        (_sequences(q, cu_seqlens), q.shape[2], value_dim, q.shape[3]), dtype=torch.float32
    )


def _chunk_states(k: torch.Tensor, value_dim: int, cu_seqlens: torch.Tensor | None):
    """``h``/``dh``: one ``[K, V]`` state per chunk of capacity, in the key dtype."""
    capacity = _capacity(k.shape[1], cu_seqlens)
    return k.new_empty((k.shape[0], capacity, k.shape[2], k.shape[3], value_dim))


@torch.library.register_fake("attn_gym::kda_staged_fwd_factors")
def _staged_fwd_factors_fake(
    q, k, v, cumulative_gate, beta, cu_seqlens, chunk_offsets, scale, autotune, schedule, fastmath
):
    del cumulative_gate, beta, cu_seqlens, chunk_offsets, scale, autotune, schedule, fastmath
    # (w, u, kg, aqk, akk), as ``ChunkKDAFactors``.
    return k.new_empty(k.shape), v.new_empty(v.shape), k.new_empty(k.shape), _factor(q), _factor(q)


def _staged_fwd_run_fake_common(u):
    return u.new_empty(u.shape)


@torch.library.register_fake("attn_gym::kda_staged_fwd_run")
def _staged_fwd_run_fake(
    q, cumulative_gate, w, u, kg, aqk, initial_state, cu_seqlens, chunk_offsets, scale,
    autotune, schedule, fastmath,
):  # fmt: skip
    return _staged_fwd_run_fake_common(u)


@torch.library.register_fake("attn_gym::kda_staged_fwd_run_with_state")
def _staged_fwd_run_with_state_fake(
    q, cumulative_gate, w, u, kg, aqk, initial_state, cu_seqlens, chunk_offsets, scale,
    autotune, schedule, fastmath,
):  # fmt: skip
    return _staged_fwd_run_fake_common(u), _state(q, u.shape[-1], cu_seqlens)


def _staged_bwd_prepare_fake_common(q, k, v, cu_seqlens):
    # (w, qg, kg, h, v_new, d_aqk), as ``ChunkKDABwdPrepared`` after its factors.
    return (
        k.new_empty(k.shape),
        k.new_empty(k.shape),
        k.new_empty(k.shape),
        _chunk_states(k, v.shape[-1], cu_seqlens),
        v.new_empty(v.shape),
        _factor(q, torch.float32),
    )


@torch.library.register_fake("attn_gym::kda_staged_bwd_prepare")
def _staged_bwd_prepare_fake(
    q, k, v, cumulative_gate, beta, aqk, akk, d_output, initial_state, cu_seqlens,
    chunk_offsets, scale, autotune, schedule, fastmath,
):  # fmt: skip
    return _staged_bwd_prepare_fake_common(q, k, v, cu_seqlens)


@torch.library.register_fake("attn_gym::kda_staged_bwd_prepare_recompute")
def _staged_bwd_prepare_recompute_fake(
    q, k, v, cumulative_gate, beta, d_output, initial_state, cu_seqlens, chunk_offsets, scale,
    autotune, schedule, fastmath,
):  # fmt: skip
    return _factor(k), _factor(q), *_staged_bwd_prepare_fake_common(q, k, v, cu_seqlens)


def _staged_bwd_delta_h_fake_common(qg, d_output, cu_seqlens):
    return _chunk_states(qg, d_output.shape[-1], cu_seqlens), d_output.new_empty(d_output.shape)


@torch.library.register_fake("attn_gym::kda_staged_bwd_delta_h")
def _staged_bwd_delta_h_fake(
    qg, kg, w, d_output, aqk, cumulative_gate, d_final_state, cu_seqlens, chunk_offsets, scale,
    fastmath,
):  # fmt: skip
    return _staged_bwd_delta_h_fake_common(qg, d_output, cu_seqlens)


@torch.library.register_fake("attn_gym::kda_staged_bwd_delta_h_with_state_grad")
def _staged_bwd_delta_h_with_state_grad_fake(
    qg, kg, w, d_output, aqk, cumulative_gate, initial_state, d_final_state, cu_seqlens,
    chunk_offsets, scale, fastmath,
):  # fmt: skip
    dh, dv = _staged_bwd_delta_h_fake_common(qg, d_output, cu_seqlens)
    return dh, dv, _state(qg, d_output.shape[-1], cu_seqlens)


def _like(tensor: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    return tensor.new_empty(tensor.shape, dtype=dtype)


@torch.library.register_fake("attn_gym::kda_staged_bwd_wy")
def _staged_bwd_wy_fake(
    q, k, v, v_new, cumulative_gate, beta, akk, h, d_output, dh, dv, cu_seqlens, chunk_offsets,
    scale, fastmath,
):  # fmt: skip
    # (dq, dk, dv, dgate, dbeta, dAkk): dq and dk accumulate in the gate's FP32.
    gate = cumulative_gate
    return _like(gate), _like(gate), _like(v), _like(gate), _like(beta), _like(akk, torch.float32)


@torch.library.register_fake("attn_gym::kda_staged_bwd_intra")
def _staged_bwd_intra_fake(
    q, k, cumulative_gate, beta, d_aqk, d_akk, dq, dk, dbeta, dgate, cu_seqlens, chunk_offsets,
    autotune, fastmath,
):  # fmt: skip
    return _like(q), _like(k), _like(cumulative_gate), _like(dbeta)


staged_fwd_factors_op = torch.ops.attn_gym.kda_staged_fwd_factors.default
staged_fwd_run_op = torch.ops.attn_gym.kda_staged_fwd_run.default
staged_fwd_run_with_state_op = torch.ops.attn_gym.kda_staged_fwd_run_with_state.default
staged_bwd_prepare_op = torch.ops.attn_gym.kda_staged_bwd_prepare.default
staged_bwd_prepare_recompute_op = torch.ops.attn_gym.kda_staged_bwd_prepare_recompute.default
staged_bwd_delta_h_op = torch.ops.attn_gym.kda_staged_bwd_delta_h.default
staged_bwd_delta_h_with_state_grad_op = (
    torch.ops.attn_gym.kda_staged_bwd_delta_h_with_state_grad.default
)
staged_bwd_wy_op = torch.ops.attn_gym.kda_staged_bwd_wy.default
staged_bwd_intra_op = torch.ops.attn_gym.kda_staged_bwd_intra.default


class BackwardPhases(NamedTuple):
    """The fused backward ``run``'s phases, with the signatures of their Triton launchers
    (``chunk_kda_bwd_delta_h_triton``, ``chunk_kda_bwd_wy_triton``,
    ``chunk_kda_bwd_intra_triton``)."""

    delta_h: Callable[..., tuple]
    wy: Callable[..., tuple]
    intra: Callable[..., tuple]


def _span(metadata: RaggedChunkMetadata | None) -> tuple[torch.Tensor | None, ...]:
    return (None, None) if metadata is None else (metadata.cu_seqlens, metadata.chunk_offsets)


def _delta_h(qg, kg, w, d_output, aqk, *, gk, initial_state, d_final_state, scale, metadata,
             fastmath=True):  # fmt: skip
    operands = (qg, kg, w, d_output, aqk, gk)
    tail = (d_final_state, *_span(metadata), scale, fastmath)
    if initial_state is None:
        dh, dv = staged_bwd_delta_h_op(*operands, *tail)
        return dh, None, dv
    dh, dv, d_initial_state = staged_bwd_delta_h_with_state_grad_op(
        *operands, initial_state, *tail
    )
    return dh, d_initial_state, dv


def _wy(q, k, v, v_new, g, beta, A, h, d_output, dh, dv, metadata, *, scale, fastmath=False):
    return staged_bwd_wy_op(
        q, k, v, v_new, g, beta, A, h, d_output, dh, dv, *_span(metadata), scale, fastmath
    )


def _intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, metadata, *, autotune, fastmath=True):
    return staged_bwd_intra_op(
        q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, *_span(metadata), autotune, fastmath
    )


STAGED_BACKWARD_PHASES = BackwardPhases(_delta_h, _wy, _intra)


# Warpdrive staged handles. Inputs keep the handles' ``[1, T, H, D]`` layout; the staged driver
# (``attn_gym.linear._delta_rule.warpdrive.drivers.staged``) runs on the packed ``[T, H, D]`` rows.
# A split plan's tables travel as the four tensors of ``staged.plan_tables``.
_WD = "Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta"
_PLAN = "Tensor work_items, Tensor work_count, Tensor cu_pieces, Tensor main_rows"
_WD_OPTIONS = "bool fastmath, str intra_chunk_dtypes"
torch.library.define(
    "attn_gym::kda_warpdrive_state_summaries",
    "(Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor cu_seqlens, Tensor bounds, "
    f"bool batch_invariant, {_WD_OPTIONS}) -> Tensor",
)
torch.library.define(
    "attn_gym::kda_warpdrive_state_grad_summaries",
    f"({_WD}, Tensor d_output, Tensor cu_seqlens, Tensor bounds, float scale, "
    f"bool batch_invariant, {_WD_OPTIONS}) -> Tensor",
)
torch.library.define(
    "attn_gym::kda_warpdrive_forward_pieces",
    f"({_WD}, Tensor cu_seqlens, {_PLAN}, {_WD_OPTIONS}) -> (Tensor, Tensor)",
)
_WD_FWD_RUN_ARGS = (
    f"({_WD}, Tensor cu_seqlens, Tensor prefix, {_PLAN}, Tensor? initial_state, float scale, "
    f"{_WD_OPTIONS})"
)
torch.library.define(
    "attn_gym::kda_warpdrive_forward_from_pieces", f"{_WD_FWD_RUN_ARGS} -> Tensor"
)
torch.library.define(
    "attn_gym::kda_warpdrive_forward_from_pieces_with_state",
    f"{_WD_FWD_RUN_ARGS} -> (Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_warpdrive_backward_pieces",
    f"({_WD}, Tensor d_output, Tensor cu_seqlens, {_PLAN}, Tensor? initial_state, float scale, "
    f"{_WD_OPTIONS}) -> (Tensor, Tensor, Tensor)",
)
_WD_BWD_RUN_ARGS = (
    f"({_WD}, Tensor d_output, Tensor cu_seqlens, Tensor suffix, Tensor maps, "
    f"Tensor checkpoints, {_PLAN}, Tensor? d_final_state, float scale, {_WD_OPTIONS})"
)
torch.library.define(
    "attn_gym::kda_warpdrive_backward_from_pieces",
    f"{_WD_BWD_RUN_ARGS} -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::kda_warpdrive_backward_from_pieces_with_state_grad",
    f"{_WD_BWD_RUN_ARGS} -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)


def _staged():
    try:
        return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.drivers.staged")
    except ImportError as error:
        raise ImportError("the warpdrive KDA backend requires attn-gym[linear]") from error


def _state_summary_launchers():
    return importlib.import_module("attn_gym.linear._delta_rule.warpdrive.launchers.state_summary")


def _rows(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The packed ``[T, H, D]`` rows of ``[1, T, H, D]`` operands."""
    return tuple(tensor[0] for tensor in tensors)


def _warpdrive_state_summaries_cuda(
    k, v, gate, beta, cu_seqlens, bounds, batch_invariant, fastmath, intra_chunk_dtypes
):
    return _state_summary_launchers().build_warpdrive_state_summaries(
        k, v, gate, beta, cu_seqlens, bounds=bounds, fastmath=fastmath,
        batch_invariant=batch_invariant, intra_chunk_dtypes=intra_chunk_dtypes,
    )  # fmt: skip


def _warpdrive_state_grad_summaries_cuda(
    q, k, v, gate, beta, d_output, cu_seqlens, bounds, scale, batch_invariant, fastmath,
    intra_chunk_dtypes,
):  # fmt: skip
    # The staged backward's ``R`` is the forward's ``A`` transposed: the exact adjoint.
    return _state_summary_launchers().build_warpdrive_state_grad_summaries(
        q, k, v, gate, beta, d_output, cu_seqlens, scale, transpose_forward_transition=True,
        bounds=bounds, fastmath=fastmath, batch_invariant=batch_invariant,
        intra_chunk_dtypes=intra_chunk_dtypes,
    )  # fmt: skip


def _warpdrive_forward_pieces_cuda(
    q, k, v, gate, beta, cu_seqlens, *plan_and_options
):  # fmt: skip
    staged = _staged()
    *tables, fastmath, intra_chunk_dtypes = plan_and_options
    pieces = staged.forward_pieces(
        *_rows(q, k, v, gate, beta), cu_seqlens, staged.plan_from_tables(*tables),
        fastmath=fastmath, intra_chunk_dtypes=intra_chunk_dtypes,
    )  # fmt: skip
    assert pieces is not None, "the caller checked that the pieces launch"
    return pieces.prefix, pieces.maps


def _warpdrive_forward_from_pieces(
    q, k, v, gate, beta, cu_seqlens, prefix, work_items, work_count, cu_pieces, main_rows,
    initial_state, scale, fastmath, intra_chunk_dtypes, *, output_final_state,
):  # fmt: skip
    staged = _staged()
    launch = staged.plan_from_tables(work_items, work_count, cu_pieces, main_rows)
    # The local forward applies only the prefix maps.
    pieces = staged.ForwardPieces(launch, prefix, None)  # type: ignore[arg-type]
    return staged.forward_from_pieces(
        *_rows(q, k, v, gate, beta), cu_seqlens, pieces, scale=scale,
        initial_state=initial_state, output_final_state=output_final_state, fastmath=fastmath,
        intra_chunk_dtypes=intra_chunk_dtypes,
    )  # fmt: skip


def _warpdrive_forward_from_pieces_cuda(*args):
    return _warpdrive_forward_from_pieces(*args, output_final_state=False)[0]


def _warpdrive_forward_from_pieces_with_state_cuda(*args):
    return _warpdrive_forward_from_pieces(*args, output_final_state=True)


def _warpdrive_backward_pieces_cuda(
    q, k, v, gate, beta, d_output, cu_seqlens, work_items, work_count, cu_pieces, main_rows,
    initial_state, scale, fastmath, intra_chunk_dtypes,
):  # fmt: skip
    staged = _staged()
    pieces = staged.backward_pieces(
        *_rows(q, k, v, gate, beta, d_output), cu_seqlens,
        staged.plan_from_tables(work_items, work_count, cu_pieces, main_rows), scale=scale,
        initial_state=initial_state, fastmath=fastmath, intra_chunk_dtypes=intra_chunk_dtypes,
    )  # fmt: skip
    assert pieces is not None, "the caller checked that the pieces launch"
    return pieces.suffix, pieces.maps, pieces.checkpoints


def _warpdrive_backward_from_pieces(
    q, k, v, gate, beta, d_output, cu_seqlens, suffix, maps, checkpoints, work_items, work_count,
    cu_pieces, main_rows, d_final_state, scale, fastmath, intra_chunk_dtypes, *,
    d_initial_state,
):  # fmt: skip
    staged = _staged()
    launch = staged.plan_from_tables(work_items, work_count, cu_pieces, main_rows)
    return staged.backward_from_pieces(
        *_rows(q, k, v, gate, beta, d_output), cu_seqlens,
        staged.BackwardPieces(launch, suffix, maps, checkpoints), scale=scale,
        d_final_state=d_final_state, d_initial_state=d_initial_state, fastmath=fastmath,
        intra_chunk_dtypes=intra_chunk_dtypes,
    )  # fmt: skip


def _warpdrive_backward_from_pieces_cuda(*args):
    return _warpdrive_backward_from_pieces(*args, d_initial_state=False)[:5]


def _warpdrive_backward_from_pieces_with_state_grad_cuda(*args):
    return _warpdrive_backward_from_pieces(*args, d_initial_state=True)


for _name, _impl in (
    ("kda_warpdrive_state_summaries", _warpdrive_state_summaries_cuda),
    ("kda_warpdrive_state_grad_summaries", _warpdrive_state_grad_summaries_cuda),
    ("kda_warpdrive_forward_pieces", _warpdrive_forward_pieces_cuda),
    ("kda_warpdrive_forward_from_pieces", _warpdrive_forward_from_pieces_cuda),
    (
        "kda_warpdrive_forward_from_pieces_with_state",
        _warpdrive_forward_from_pieces_with_state_cuda,
    ),
    ("kda_warpdrive_backward_pieces", _warpdrive_backward_pieces_cuda),
    ("kda_warpdrive_backward_from_pieces", _warpdrive_backward_from_pieces_cuda),
    (
        "kda_warpdrive_backward_from_pieces_with_state_grad",
        _warpdrive_backward_from_pieces_with_state_grad_cuda,
    ),
):
    torch.library.impl(f"attn_gym::{_name}", "CUDA", _impl)


def _maps(like: torch.Tensor, rows: int, heads: int, dim_v: int, dim_k: int) -> torch.Tensor:
    """FP32 ``[rows, H, V + K, K]`` affine maps."""
    return like.new_empty((rows, heads, dim_v + dim_k, dim_k), dtype=torch.float32)


@torch.library.register_fake("attn_gym::kda_warpdrive_state_summaries")
def _warpdrive_state_summaries_fake(
    k, v, gate, beta, cu_seqlens, bounds, batch_invariant, fastmath, intra_chunk_dtypes
):
    return _maps(k, bounds.shape[0], k.shape[2], v.shape[-1], k.shape[-1])


@torch.library.register_fake("attn_gym::kda_warpdrive_state_grad_summaries")
def _warpdrive_state_grad_summaries_fake(
    q, k, v, gate, beta, d_output, cu_seqlens, bounds, scale, batch_invariant, fastmath,
    intra_chunk_dtypes,
):  # fmt: skip
    return _maps(q, bounds.shape[0], q.shape[2], v.shape[-1], k.shape[-1])


def _map_rows(cu_pieces: torch.Tensor) -> int:
    """A split plan's map rows: one per piece of capacity."""
    return cu_pieces.shape[0] - 1


@torch.library.register_fake("attn_gym::kda_warpdrive_forward_pieces")
def _warpdrive_forward_pieces_fake(
    q, k, v, gate, beta, cu_seqlens, work_items, work_count, cu_pieces, main_rows, fastmath,
    intra_chunk_dtypes,
):  # fmt: skip
    heads, dim_v, dim_k = v.shape[2], v.shape[-1], k.shape[-1]
    # (prefix, maps): every piece's incoming map, and every sequence's map.
    return (
        _maps(k, _map_rows(cu_pieces), heads, dim_v, dim_k),
        _maps(k, cu_seqlens.shape[0] - 1, heads, dim_v, dim_k),
    )


def _warpdrive_forward_from_pieces_fake_common(q, v):
    return q.new_empty((q.shape[1], q.shape[2], v.shape[-1]))


@torch.library.register_fake("attn_gym::kda_warpdrive_forward_from_pieces")
def _warpdrive_forward_from_pieces_fake(
    q, k, v, gate, beta, cu_seqlens, prefix, work_items, work_count, cu_pieces, main_rows,
    initial_state, scale, fastmath, intra_chunk_dtypes,
):  # fmt: skip
    return _warpdrive_forward_from_pieces_fake_common(q, v)


@torch.library.register_fake("attn_gym::kda_warpdrive_forward_from_pieces_with_state")
def _warpdrive_forward_from_pieces_with_state_fake(
    q, k, v, gate, beta, cu_seqlens, prefix, work_items, work_count, cu_pieces, main_rows,
    initial_state, scale, fastmath, intra_chunk_dtypes,
):  # fmt: skip
    output = _warpdrive_forward_from_pieces_fake_common(q, v)
    return output, _state(q, v.shape[-1], cu_seqlens)


@torch.library.register_fake("attn_gym::kda_warpdrive_backward_pieces")
def _warpdrive_backward_pieces_fake(
    q, k, v, gate, beta, d_output, cu_seqlens, work_items, work_count, cu_pieces, main_rows,
    initial_state, scale, fastmath, intra_chunk_dtypes,
):  # fmt: skip
    recompute = importlib.import_module("attn_gym.linear._delta_rule.warpdrive.kda_recompute")
    heads, dim_v, dim_k = v.shape[2], v.shape[-1], k.shape[-1]
    map_rows = _map_rows(cu_pieces)
    checkpoints = recompute.checkpoint_rows(k.shape[1], map_rows)
    # (suffix, maps, checkpoints)
    return (
        _maps(k, map_rows, heads, dim_v, dim_k),
        _maps(k, cu_seqlens.shape[0] - 1, heads, dim_v, dim_k),
        k.new_empty((checkpoints, heads, dim_v, dim_k)),
    )


def _warpdrive_backward_from_pieces_fake_common(q, k, v, gate, beta):
    return tuple(torch.empty_like(tensor) for tensor in _rows(q, k, v, gate, beta))


@torch.library.register_fake("attn_gym::kda_warpdrive_backward_from_pieces")
def _warpdrive_backward_from_pieces_fake(
    q, k, v, gate, beta, d_output, cu_seqlens, suffix, maps, checkpoints, work_items, work_count,
    cu_pieces, main_rows, d_final_state, scale, fastmath, intra_chunk_dtypes,
):  # fmt: skip
    return _warpdrive_backward_from_pieces_fake_common(q, k, v, gate, beta)


@torch.library.register_fake("attn_gym::kda_warpdrive_backward_from_pieces_with_state_grad")
def _warpdrive_backward_from_pieces_with_state_grad_fake(
    q, k, v, gate, beta, d_output, cu_seqlens, suffix, maps, checkpoints, work_items, work_count,
    cu_pieces, main_rows, d_final_state, scale, fastmath, intra_chunk_dtypes,
):  # fmt: skip
    grads = _warpdrive_backward_from_pieces_fake_common(q, k, v, gate, beta)
    return *grads, _state(q, v.shape[-1], cu_seqlens)


warpdrive_state_summaries_op = torch.ops.attn_gym.kda_warpdrive_state_summaries.default
warpdrive_state_grad_summaries_op = torch.ops.attn_gym.kda_warpdrive_state_grad_summaries.default
_warpdrive_forward_pieces_op = torch.ops.attn_gym.kda_warpdrive_forward_pieces.default
_warpdrive_forward_from_pieces_op = torch.ops.attn_gym.kda_warpdrive_forward_from_pieces.default
_warpdrive_forward_from_pieces_with_state_op = (
    torch.ops.attn_gym.kda_warpdrive_forward_from_pieces_with_state.default
)
_warpdrive_backward_pieces_op = torch.ops.attn_gym.kda_warpdrive_backward_pieces.default
_warpdrive_backward_from_pieces_op = torch.ops.attn_gym.kda_warpdrive_backward_from_pieces.default
_warpdrive_backward_from_pieces_with_state_grad_op = (
    torch.ops.attn_gym.kda_warpdrive_backward_from_pieces_with_state_grad.default
)


def warpdrive_forward_pieces(q, k, v, gate, beta, cu_seqlens, launch, *, fastmath,
                             intra_chunk_dtypes):  # fmt: skip
    """``staged.forward_pieces`` for ``[1, T, H, D]`` operands through its operator."""
    staged = _staged()
    if not staged.launchable(staged.KDA, launch, *_rows(q, k, v, gate, beta)):
        return None
    prefix, maps = _warpdrive_forward_pieces_op(
        q, k, v, gate, beta, cu_seqlens, *launch.saved(), fastmath, intra_chunk_dtypes
    )
    return staged.ForwardPieces(launch, prefix, maps)


def warpdrive_forward_from_pieces(q, k, v, gate, beta, cu_seqlens, pieces, *, scale,
                                  initial_state, output_final_state, fastmath,
                                  intra_chunk_dtypes):  # fmt: skip
    """``staged.forward_from_pieces`` for ``[1, T, H, D]`` operands through its operators."""
    args = (
        q, k, v, gate, beta, cu_seqlens, pieces.prefix, *pieces.launch.saved(), initial_state,
        scale, fastmath, intra_chunk_dtypes,
    )  # fmt: skip
    if output_final_state:
        return _warpdrive_forward_from_pieces_with_state_op(*args)
    return _warpdrive_forward_from_pieces_op(*args), None


def warpdrive_backward_pieces(q, k, v, gate, beta, d_output, cu_seqlens, launch, *, scale,
                              initial_state, fastmath, intra_chunk_dtypes):  # fmt: skip
    """``staged.backward_pieces`` for ``[1, T, H, D]`` operands through its operator."""
    staged = _staged()
    if not staged.launchable(staged.KDA, launch, *_rows(q, k, v, gate, beta)):
        return None
    suffix, maps, checkpoints = _warpdrive_backward_pieces_op(
        q, k, v, gate, beta, d_output, cu_seqlens, *launch.saved(), initial_state, scale,
        fastmath, intra_chunk_dtypes,
    )  # fmt: skip
    return staged.BackwardPieces(launch, suffix, maps, checkpoints)


def warpdrive_backward_from_pieces(q, k, v, gate, beta, d_output, cu_seqlens, pieces, *, scale,
                                   d_final_state, d_initial_state, fastmath,
                                   intra_chunk_dtypes):  # fmt: skip
    """``staged.backward_from_pieces`` for ``[1, T, H, D]`` operands through its operators."""
    args = (
        q, k, v, gate, beta, d_output, cu_seqlens, pieces.suffix, pieces.maps,
        pieces.checkpoints, *pieces.launch.saved(), d_final_state, scale, fastmath,
        intra_chunk_dtypes,
    )  # fmt: skip
    if d_initial_state:
        return _warpdrive_backward_from_pieces_with_state_grad_op(*args)
    return *_warpdrive_backward_from_pieces_op(*args), None
