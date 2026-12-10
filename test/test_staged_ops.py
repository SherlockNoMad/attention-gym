"""Registered operators behind the staged KDA handles and the context-parallel recipe.

Graph tracers (``make_fx``, ``torch.compile``) record these operators instead of launching kernels
on fake tensors, so every fake must describe what its CUDA implementation returns. A simulated
two-rank context-parallel step records each operator's real call; ``opcheck`` then checks it.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

pytest.importorskip("cutlass")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear.context_parallel import (
    ContextParallelPlan,
    compose_entry_states,
    compose_exit_cotangents,
    fold_slots,
    grad_summary_slots,
    summary_slots,
)
from attn_gym.linear.kda.stages import chunk_kda_prepare, chunk_kda_prepare_backward
from attn_gym.testing.kda import make_kda_test_inputs

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8),
    reason="the staged kernels require CUDA capability 8.0+",
)
requires_warpdrive = pytest.mark.skipif(
    not torch.cuda.is_available() or not cuda_runs_sm100_kernels(),
    reason="warpdrive requires an SM100-family GPU",
)

# Every operator the staged handles and the recipe dispatch (other ``attn_gym`` operators they
# call, such as the gate scan, have their own tests).
STAGED_PREFIXES = ("kda_staged_", "kda_warpdrive_", "delta_rule_")
# Several outputs are sized by a shape-derived capacity and leave rows past the active chunks or
# pieces unwritten (``test_fixed_capacity_intermediates_may_be_uninitialized``), which
# ``test_aot_dispatch_static`` compares; ``_assert_aot_matches_eager`` checks AOT dispatch with
# that slack filled deterministically instead.
OPCHECK_UTILITIES = ("test_schema", "test_faketensor")
FUSED = {"backend": "fused", "autotune": False}
WARPDRIVE = {"backend": "warpdrive", "autotune": False}
SHARED = {"delta_rule_fold_slots", "delta_rule_fold_slots_linked"}
FUSED_OPS = SHARED | {
    "delta_rule_state_summaries",
    "delta_rule_state_grad_summaries",
    "kda_staged_fwd_factors",
    "kda_staged_fwd_run",
    "kda_staged_fwd_run_with_state",
    "kda_staged_bwd_prepare",
    "kda_staged_bwd_prepare_recompute",
    "kda_staged_bwd_delta_h",
    "kda_staged_bwd_delta_h_with_state_grad",
    "kda_staged_bwd_wy",
    "kda_staged_bwd_intra",
}
WARPDRIVE_UNCUT_OPS = SHARED | {
    "kda_warpdrive_state_summaries",
    "kda_warpdrive_state_grad_summaries",
}
WARPDRIVE_SPLIT_OPS = SHARED | {
    "delta_rule_warpdrive_plan",
    "delta_rule_warpdrive_summary_rows",
    "kda_warpdrive_forward_pieces",
    "kda_warpdrive_forward_from_pieces",
    "kda_warpdrive_forward_from_pieces_with_state",
    "kda_warpdrive_backward_pieces",
    "kda_warpdrive_backward_from_pieces",
    "kda_warpdrive_backward_from_pieces_with_state_grad",
}
# (cu_seqlens, fragments per rank). Zig-zag chains state across ranks through packed spans; the
# long document splits warpdrive's summaries into pieces (NOTE [Summary split cost]).
ZIGZAG = ((0, 40, 232, 384), [[(0, 96), (288, 384)], [(96, 192), (192, 288)]])
LONG = ((0, 3000, 3100), [[(0, 1500)], [(1500, 3100)]])


class _RecordStagedOps(TorchDispatchMode):
    """Record the first real call of each staged operator."""

    def __init__(self):
        super().__init__()
        self.calls = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._opname
        if func.namespace == "attn_gym" and name.startswith(STAGED_PREFIXES):
            self.calls.setdefault(name, (func, args, kwargs))
        return func(*args, **kwargs)


def _simulated_step(cu_seqlens, fragments, kernel_options, *, recompute_factors=False):
    """Two ranks of ``context_parallel_kda``'s stages in one process, then a stateless pass."""
    inputs = make_kda_test_inputs(cu_seqlens[-1], heads=2, seed=3)
    plans = [ContextParallelPlan.from_fragments(cu_seqlens, fragments, r) for r in (0, 1)]
    routings = [plan.routing("cuda") for plan in plans]
    spans = [[t[:, plan.global_token_ids("cuda")] for t in inputs] for plan in plans]
    options = {"exact_recompute": True, **kernel_options}
    prepared = [
        chunk_kda_prepare(*span, cu_seqlens=routing.cu_seqlens, kernel_options=options)
        for span, routing in zip(spans, routings, strict=True)
    ]
    gathered = torch.stack([summary_slots(p, r) for p, r in zip(prepared, routings, strict=True)])
    fold_slots(gathered, routings[0].predecessors)
    entry = [compose_entry_states(gathered, routing) for routing in routings]
    outputs = [p.run(e, output_final_state=True) for p, e in zip(prepared, entry, strict=True)]
    d_output = [torch.randn_like(output) for output, _ in outputs]
    d_final = [torch.randn_like(final) for _, final in outputs]
    grads = []
    for p, d_out, e in zip(prepared, d_output, entry, strict=True):
        saved = p.saved._replace(aqk=None, akk=None) if recompute_factors else p.saved
        grads.append(chunk_kda_prepare_backward(saved, d_out, e, scale=p.scale))
    gathered = torch.stack(
        [grad_summary_slots(*args) for args in zip(grads, d_final, routings, strict=True)]
    )
    for grad, d, routing in zip(grads, d_final, routings, strict=True):
        grad.run(compose_exit_cotangents(gathered, d, routing))
    # Without entry states: the stateless run and backward variants.
    prepared[0].run(None)
    chunk_kda_prepare_backward(prepared[0].saved, d_output[0], None, scale=prepared[0].scale).run(
        None
    )


def _assert_aot_matches_eager(func, args, kwargs) -> None:
    """The operator traced and run by AOT dispatch returns its eager bits, uninitialized slack
    aside: deterministic mode fills every ``torch.empty`` with NaN (or the integer maximum)."""
    torch._dynamo.reset()
    compiled = torch.compile(
        lambda *operands: func(*operands, **kwargs), backend="aot_eager", fullgraph=True,
        dynamic=False,
    )  # fmt: skip
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        expected, actual = func(*args, **kwargs), compiled(*args)
    finally:
        torch.use_deterministic_algorithms(previous)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def _opcheck_recorded(*steps) -> set[str]:
    with _RecordStagedOps() as recorder:
        for step in steps:
            step()
    for func, args, kwargs in recorder.calls.values():
        torch.library.opcheck(func, args, kwargs, test_utils=OPCHECK_UTILITIES)
        _assert_aot_matches_eager(func, args, kwargs)
    return set(recorder.calls)


def test_fused_staged_operators_pass_opcheck():
    recorded = _opcheck_recorded(
        lambda: _simulated_step(*ZIGZAG, FUSED),
        lambda: _simulated_step(*ZIGZAG, FUSED, recompute_factors=True),
    )
    assert recorded == FUSED_OPS


@requires_warpdrive
@pytest.mark.parametrize(
    ("layout", "expected"),
    [(ZIGZAG, WARPDRIVE_UNCUT_OPS), (LONG, WARPDRIVE_SPLIT_OPS)],
    ids=["uncut", "split"],
)
def test_warpdrive_staged_operators_pass_opcheck(layout, expected):
    assert _opcheck_recorded(lambda: _simulated_step(*layout, WARPDRIVE)) == expected
