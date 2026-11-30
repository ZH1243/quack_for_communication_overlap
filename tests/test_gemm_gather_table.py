"""SM90 gather-table GEMM tests."""

import math
import time
from dataclasses import replace
from importlib import import_module

import pytest
import torch

from quack.cute_dsl_utils import get_device_capacity
from quack.gemm import gemm as quack_gemm
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gated_to_pytorch_fn_map, gemm_act


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_device_capacity(torch.device("cuda"))[0] != 9,
    reason="gather_work_table is SM90 only",
)


@torch.inference_mode()
@pytest.mark.parametrize("fused", [False, True], ids=["plain", "swiglu"])
def test_gather_table_plan_observer(fused, monkeypatch):
    from quack.epilogue.library import linear_act_mod

    torch.manual_seed(0)
    device = torch.device("cuda")
    xs = tuple(torch.randn(16, 64, dtype=torch.bfloat16, device=device) for _ in range(2))
    w = torch.randn(1, 256 if fused else 128, 64, dtype=torch.bfloat16, device=device) / 8
    ids = torch.arange(8, dtype=torch.int32, device=device)
    ready = torch.ones(1, dtype=torch.int32, device=device)
    if fused:
        mod = linear_act_mod(
            "swiglu", gated=True, has_c=False, has_rowvec=False, has_colvec=False,
            sr=False, has_alpha=False,
        )
        monkeypatch.setattr(mod, "_plan_cache", {})
        config = GemmConfig(
            tile_m=64, tile_n=128, pingpong=True, cluster_m=2, cluster_n=1,
            cluster_k=1, max_swizzle_size=2, device_capacity=9, use_tma_gather=False,
            is_dynamic_persistent=False,
        )
        module, runner = import_module("quack.epilogue.frontend"), "run_gemm_epi_plan"
    else:
        module, runner = import_module("quack.gemm"), "run_gemm_plan"
        monkeypatch.setattr(module, "_gemm_plan_cache", {})

    run_plan = getattr(module, runner)
    events = []

    def record_dispatch(*args, **kwargs):
        events.append("dispatch")
        return run_plan(*args, **kwargs)

    monkeypatch.setattr(module, runner, record_dispatch)
    for rows, hit in ((3, False), (5, False), (3, True)):
        events.clear()
        table = torch.tensor([[0, 0, 0, rows, 0, rows]], dtype=torch.int32, device=device)
        out = torch.empty(2 * rows, 128, dtype=torch.bfloat16, device=device)
        gather = dict(A_idx=(ids[:rows], ids[:rows]), gather_work_table=table,
                      gather_work_table_ready=ready, multi_buffer_gather=True,
                      plan_observer=events.append)
        reference = torch.cat([x[:rows] for x in xs]).float() @ w[0].float().mT
        if fused:
            gemm_act(xs, w.mT, activation="swiglu", postact_out=out, store_preact=False,
                     config=config, tuned=False, concat_layout=("B",), **gather)
            reference = gated_to_pytorch_fn_map["swiglu"](*reference.chunk(2, dim=-1))
        else:
            quack_gemm(xs, w, out, C=None, tile_count_semaphore=None, tile_M=64, tile_N=128,
                       cluster_M=2, cluster_N=1, cluster_K=1, persistent=True, pingpong=True,
                       is_dynamic_persistent=False, max_swizzle_size=2, use_tma_gather=False,
                       **gather)
        expected = ["key_start", "cache_hit"] if hit else ["key_start", "cache_miss", "plan_built"]
        assert events == [*expected, "dispatch"]
        torch.testing.assert_close(out.float(), reference, atol=6e-2, rtol=2e-3)


@torch.inference_mode()
@pytest.mark.parametrize("bind_method", ["bind", "bind_launch"])
def test_prepared_swiglu_gather_live_prefixes(monkeypatch, bind_method):
    from quack.epilogue.library import linear_act_mod
    from quack import hopper_swiglu_gather

    torch.manual_seed(123)
    device, k, n = "cuda", 64, 128
    xs = tuple(torch.randn(16, k, dtype=torch.bfloat16, device=device) for _ in range(2))
    weights = (torch.randn(2, 2 * n, k, dtype=torch.bfloat16, device=device) / 8).mT
    ids = tuple(torch.empty(size, dtype=torch.int32, device=device) for size in (9, 13))
    table = torch.zeros(3, 6, dtype=torch.int32, device=device)
    ready = torch.zeros(1, dtype=torch.int32, device=device)
    out = torch.empty(18, n, dtype=torch.bfloat16, device=device)
    config = GemmConfig(
        tile_m=64, tile_n=128, pingpong=True, cluster_m=2, cluster_n=1, cluster_k=1,
        is_dynamic_persistent=False, max_swizzle_size=2, device_capacity=9, use_tma_gather=False,
    )
    mod = linear_act_mod("swiglu", gated=True, has_c=False, has_rowvec=False,
                         has_colvec=False, sr=False, has_alpha=False)
    monkeypatch.setattr(mod, "_plan_cache", {})
    warm_args = []
    run_plan = hopper_swiglu_gather.run_gemm_epi_plan

    def record_launch(*args, multi_buffer_gather, **kwargs):
        warm_args.append(multi_buffer_gather)
        return run_plan(*args, multi_buffer_gather=multi_buffer_gather, **kwargs)

    monkeypatch.setattr(hopper_swiglu_gather, "run_gemm_epi_plan", record_launch)
    plan = hopper_swiglu_gather.HopperSwiGLUGatherPlan(
        xs, weights, A_idx=ids, gather_work_table=table, gather_work_table_ready=ready,
        postact_out=out, config=config,
    )
    bind = getattr(plan, bind_method)
    with pytest.raises(ValueError, match="extents"):
        bind(10, 1)
    with pytest.raises(ValueError, match="extents"):
        bind(2, 4)
    for epoch, (rows, work) in enumerate(((1, 0), (3, 1), (5, 2), (1, 0), (2, 1), (3, 2))):
        out.fill_(77)
        for src, index in enumerate(ids):
            index.copy_((torch.arange(index.numel(), device=device) * (1 + src) + epoch)
                        % xs[src].shape[0])
        binding = bind(rows, work)
        assert binding.table.shape[0] == work and binding.output.shape[0] == rows * len(xs)
        ready.fill_(work)
        events = []
        if not work:
            binding.launch(plan_observer=events.append)
            assert events == [] and (out == 77).all()
            continue
        ends = [[rows // 2, rows - rows // 2], [rows, rows]] if work == 2 else [[rows, rows]]
        if epoch == 2:
            # A descriptor can become ready with only a secondary source in it.
            ends[0] = [0, rows]
        lo = [0, 0]
        reference = []
        for expert, hi in enumerate(ends):
            table[expert] = torch.tensor(
                [expert, 0, lo[0], hi[0], lo[1], hi[1]], dtype=torch.int32, device=device
            )
            for src, x in enumerate(xs):
                selected = x[ids[src][lo[src]:hi[src]].long()]
                gate, up = (selected.float() @ weights[expert].float()).chunk(2, dim=-1)
                reference.append(gated_to_pytorch_fn_map["swiglu"](gate, up))
            lo = hi
        binding.launch(plan_observer=events.append)
        if epoch == 1:
            assert events == ["key_start", "cache_miss", "plan_built"]

            def reject_lookup(*args, **kwargs):
                pytest.fail("a bound SwiGLU plan rebuilt the shape cache key")

            monkeypatch.setattr("quack.epilogue.frontend._mod_gemm_key", reject_lookup)
        else:
            assert events == ["plan_reused"]
            if bind_method == "bind_launch":
                assert "_live_extra" not in vars(binding)
                assert warm_args[-1] is warm_args[0]
                assert warm_args[-1].a_idx_buffers[0] is ids[1]
            else:
                assert warm_args[-1].a_idx_buffers[0] is binding.indices[1]
        torch.testing.assert_close(binding.output.float(), torch.cat(reference),
                                   atol=6e-2, rtol=2e-3)
        assert (out[2 * rows:] == 77).all()
        for logical, backing in zip(binding.indices, ids):
            assert logical.shape == (rows,) and logical.data_ptr() == backing.data_ptr()


@torch.inference_mode()
@pytest.mark.parametrize("bind_method", ["bind", "bind_launch"])
def test_prepared_pooled_swiglu_live_prefixes(bind_method):
    from quack.hopper_swiglu_gather import HopperSwiGLUGatherPlan

    torch.manual_seed(123)
    dtype = torch.bfloat16
    pool = torch.randn(32, 64, dtype=dtype, device="cuda")
    weights = (torch.randn(2, 256, 64, dtype=dtype, device="cuda") / 8).mT
    flat = torch.empty(12, dtype=torch.int32, device="cuda")
    descriptors = torch.empty(3, 4, dtype=torch.int32, device="cuda")
    ready = torch.zeros(1, dtype=torch.int32, device="cuda")
    output = torch.empty(12, 128, dtype=dtype, device="cuda")
    config = GemmConfig(tile_m=64, tile_n=128, pingpong=True, cluster_m=2, cluster_n=1,
                        cluster_k=1, is_dynamic_persistent=False, max_swizzle_size=2,
                        device_capacity=9, use_tma_gather=False)
    plan = HopperSwiGLUGatherPlan.from_pooled(
        pool, weights, A_idx=flat, gather_work_table=descriptors, gather_work_table_ready=ready,
        postact_out=output, config=config,
    )
    for epoch, (extent, routes) in enumerate(((2, 0), (8, 5), (12, 9), (4, 0), (4, 3))):
        output.fill_(77)
        flat.copy_((torch.arange(12, device="cuda") * 9 + epoch) % pool.shape[0])
        active = 3 if routes else 0
        binding = getattr(plan, bind_method)(extent, active)
        assert binding.indices[0].shape == (extent,) and binding.output.shape == (extent, 128)
        split = routes // 2
        # Descriptor order differs from packed row order. The third descriptor
        # has the empty-range encoding used to drain an early polling kernel.
        descriptors.copy_(torch.tensor([[1, split, routes, 0], [0, 0, split, 0], [0, 0, 0, 0]],
                                       dtype=torch.int32, device="cuda"))
        ready.fill_(active)
        events = []
        binding.launch(plan_observer=events.append)
        if not active:
            assert not events
        else:
            assert ("key_start" in events) if epoch == 1 else (events == ["plan_reused"])
            ref = []
            for expert, indices in enumerate((flat[:split], flat[split:routes])):
                gate, up = (pool[indices.long()].float() @ weights[expert].float()).chunk(2, -1)
                ref.append(gated_to_pytorch_fn_map["swiglu"](gate, up))
            torch.testing.assert_close(output[:routes].float(), torch.cat(ref), atol=6e-2, rtol=2e-3)
        assert (output[routes:] == 77).all()


@torch.inference_mode()
@pytest.mark.parametrize("tokens", [(7, 11, 19), (0, 11, 19)])
def test_gather_table_swiglu_unequal_buffers(tokens):
    """The activation frontend accepts independent token and route extents."""
    torch.manual_seed(0)
    k, n, experts = 64, 128, 2
    routes = [t + 3 if t else 0 for t in tokens]
    counts = [(r // 2, r - r // 2) for r in routes]
    offsets = [(0, a, a + b) for a, b in counts]
    xs = tuple(torch.randn(t, k, device="cuda", dtype=torch.bfloat16) for t in tokens)
    indices = tuple(
        torch.randint(t, (r,), device="cuda", dtype=torch.int32)
        if t else torch.empty(0, device="cuda", dtype=torch.int32)
        for t, r in zip(tokens, routes)
    )
    weights = torch.randn(experts, 2 * n, k, device="cuda", dtype=torch.bfloat16)
    weights = (weights / math.sqrt(k)).transpose(1, 2)
    table = torch.tensor([
        [expert, 0, *[v for bounds in offsets for v in bounds[expert:expert + 2]]]
        for expert in range(experts)
    ], dtype=torch.int32, device="cuda")
    output = torch.empty(sum(routes), n, device="cuda", dtype=torch.bfloat16)
    config = GemmConfig(
        tile_m=64, tile_n=128, pingpong=True, cluster_m=2, cluster_n=1,
        cluster_k=1, max_swizzle_size=2, device_capacity=9, use_tma_gather=False,
    )
    gemm_act(
        xs, weights, activation="swiglu", postact_out=output, A_idx=indices,
        gather_work_table=table, multi_buffer_gather=True, store_preact=False,
        tuned=False, config=config, concat_layout=("B",),
    )
    references, baselines = [], []
    for expert in range(experts):
        for x, index, bounds in zip(xs, indices, offsets):
            selected = x[index[bounds[expert]:bounds[expert + 1]].long()]
            gate, up = (selected.float() @ weights[expert].float()).chunk(2, dim=-1)
            references.append(gated_to_pytorch_fn_map["swiglu"](gate, up))
            gate, up = (selected @ weights[expert]).chunk(2, dim=-1)
            baselines.append(gated_to_pytorch_fn_map["swiglu"](gate, up).float())
    reference, baseline = torch.cat(references), torch.cat(baselines)
    allowed = max(6e-2, 2 * (baseline - reference).abs().max().item())
    torch.testing.assert_close(output.float(), reference, atol=allowed, rtol=2e-3)


@torch.inference_mode()
@pytest.mark.parametrize(
    ("activation", "num_buffers", "pingpong"),
    [("relu", 1, False), ("relu", 1, True), ("swiglu", 3, True)],
)
def test_gather_table_activation_epilogue(activation, num_buffers, pingpong):
    """Activation TileStore follows table route offsets for single and multi-buffer gather."""
    torch.manual_seed(0)
    experts, tokens, routes, k, out_n = 2, 32, 17, 64, 128
    counts = (9, 8)
    gated = activation in gated_to_pytorch_fn_map
    gemm_n = out_n * (2 if gated else 1)
    x_buffers = tuple(
        torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
        for _ in range(num_buffers)
    )
    idx_buffers = []
    for _ in range(num_buffers):
        idx_buffers.append(
            torch.cat(
                [
                    torch.randperm(tokens, dtype=torch.int32, device="cuda")[:count]
                    for count in counts
                ]
            )
        )
    idx_buffers = tuple(idx_buffers)
    weights = torch.randn(
        experts, gemm_n, k, dtype=torch.bfloat16, device="cuda"
    ).transpose(1, 2)
    weights.mul_(1 / math.sqrt(k))

    offsets = (0, counts[0], routes)
    if num_buffers == 1:
        rows = [(expert, offsets[expert], offsets[expert + 1], 0) for expert in range(experts)]
    else:
        rows = [
            (
                expert,
                0,
                *(
                    endpoint
                    for _ in x_buffers
                    for endpoint in (offsets[expert], offsets[expert + 1])
                ),
            )
            for expert in range(experts)
        ]
    work_table = torch.tensor(rows, dtype=torch.int32, device="cuda")
    ready_rows = (
        torch.tensor([len(rows)], dtype=torch.int32, device="cuda")
        if num_buffers > 1
        else None
    )
    output = torch.empty(num_buffers * routes, out_n, dtype=torch.bfloat16, device="cuda")
    config = GemmConfig(
        tile_m=64,
        tile_n=128,
        pingpong=pingpong,
        cluster_m=2,
        cluster_n=1,
        cluster_k=1,
        max_swizzle_size=8,
        device_capacity=9,
        use_tma_gather=False,
    )

    gemm_act(
        x_buffers if num_buffers > 1 else x_buffers[0],
        weights,
        activation=activation,
        postact_out=output,
        A_idx=idx_buffers if num_buffers > 1 else idx_buffers[0],
        gather_work_table=work_table,
        gather_work_table_ready=ready_rows,
        multi_buffer_gather=num_buffers > 1,
        store_preact=False,
        tuned=False,
        config=config,
        concat_layout=("B",) if gated else None,
    )

    reference_parts = []
    for expert, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        for X, A_idx in zip(x_buffers, idx_buffers):
            preact = X[A_idx[start:end].long()].float() @ weights[expert].float()
            if gated:
                gate, up = preact.chunk(2, dim=-1)
                preact = gated_to_pytorch_fn_map[activation](gate, up)
            else:
                preact = torch.relu(preact)
            reference_parts.append(preact)
    reference = torch.cat(reference_parts).to(output.dtype)
    torch.testing.assert_close(output, reference, atol=6e-2, rtol=2e-3)


@torch.inference_mode()
def test_gather_table_pingpong_runs_work_on_both_math_warpgroups():
    """More work than resident clusters makes WG1 execute real table descriptors."""
    torch.manual_seed(0)
    tokens, routes, k, n = 512, 512, 64, 1024
    tile_m, tile_n, rows_per_table_entry = 64, 128, 16
    X = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
    A_idx = torch.randperm(tokens, dtype=torch.int32, device="cuda")[:routes]
    weights = torch.randn(1, n, k, dtype=torch.bfloat16, device="cuda") / math.sqrt(k)
    work_table = torch.tensor(
        [
            (0, start, min(start + rows_per_table_entry, routes), 0)
            for start in range(0, routes, rows_per_table_entry)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    output = torch.empty(routes, n, dtype=torch.bfloat16, device="cuda")

    quack_gemm(
        X,
        weights,
        output,
        C=None,
        tile_count_semaphore=None,
        tile_M=tile_m,
        tile_N=tile_n,
        cluster_M=1,
        cluster_N=1,
        cluster_K=1,
        pingpong=True,
        persistent=True,
        is_dynamic_persistent=False,
        max_swizzle_size=8,
        cu_seqlens_m=None,
        A_idx=A_idx,
        gather_work_table=work_table,
        use_tma_gather=False,
    )

    reference = X[A_idx.long()].float() @ weights[0].float().mT
    torch.testing.assert_close(output, reference.to(output.dtype), atol=3e-2, rtol=1e-3)


@torch.inference_mode()
@pytest.mark.parametrize(
    ("tile_m", "num_buffers", "pingpong"),
    [(64, 5, True), (128, 32, False), (192, 16, True)],
)
def test_multi_buffer_gather_selects_one_source_row(tile_m, num_buffers, pingpong):
    """Loader threads cooperatively prepare one address for each packed row."""
    torch.manual_seed(0)
    num_experts = 2
    tokens, routes, k, n = 32, 19, 64, 128
    counts = (10, 9)

    x_buffers = tuple(
        torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
        for _ in range(num_buffers)
    )
    a_idx_buffers = tuple(
        torch.randperm(tokens, dtype=torch.int32, device="cuda")[:routes]
        for _ in range(num_buffers)
    )
    weights = torch.randn(
        num_experts, n, k, dtype=torch.bfloat16, device="cuda"
    ) / math.sqrt(k)

    # Build one work-table row per M cluster. This covers tile_M below, equal
    # to, and above the 128 address-preparation threads; CTA boundaries also
    # cross input-buffer boundaries and the final cluster is ragged.
    rows = []
    expert_offsets = (0, counts[0], routes)
    for expert in range(num_experts):
        start, end = expert_offsets[expert : expert + 2]
        count = end - start
        packed_count = num_buffers * count
        for packed_start in range(0, packed_count, 2 * tile_m):
            packed_end = min(packed_start + 2 * tile_m, packed_count)
            ranges = []
            for buffer_idx in range(num_buffers):
                buffer_start = buffer_idx * count
                local_start = min(max(packed_start - buffer_start, 0), count)
                local_end = min(max(packed_end - buffer_start, 0), count)
                ranges.extend((start + local_start, start + local_end))
            rows.append((expert, 0, *ranges))
    work_table = torch.tensor(rows, dtype=torch.int32, device="cuda")

    output = torch.empty(num_buffers * routes, n, dtype=torch.bfloat16, device="cuda")
    quack_gemm(
        x_buffers,
        weights,
        output,
        C=None,
        tile_count_semaphore=None,
        tile_M=tile_m,
        tile_N=128,
        cluster_M=2,
        cluster_N=1,
        cluster_K=1,
        pingpong=pingpong,
        persistent=True,
        is_dynamic_persistent=False,
        cu_seqlens_m=None,
        A_idx=a_idx_buffers,
        gather_work_table=work_table,
        multi_buffer_gather=True,
        use_tma_gather=False,
    )

    reference = torch.cat(
        [
            x_buffers[buffer_idx][
                a_idx_buffers[buffer_idx][start:end].long()
            ].float()
            @ weights[expert].float().mT
            for expert, (start, end) in enumerate(zip(expert_offsets[:-1], expert_offsets[1:]))
            for buffer_idx in range(num_buffers)
        ]
    ).to(output.dtype)
    torch.testing.assert_close(output, reference, atol=3e-2, rtol=1e-3)


@torch.inference_mode()
def test_multi_buffer_gather_waits_for_table_ready_prefix():
    """A copy-engine flag publication releases a scheduler initially polling HBM."""
    torch.manual_seed(0)
    tokens, routes, k, n = 32, 17, 64, 128
    x_buffers = tuple(
        torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda") for _ in range(2)
    )
    a_idx_buffers = tuple(
        torch.randperm(tokens, dtype=torch.int32, device="cuda")[:routes] for _ in range(2)
    )
    weights = torch.randn(1, n, k, dtype=torch.bfloat16, device="cuda") / math.sqrt(k)
    work_table = torch.tensor(
        [[0, 0, 0, routes, 0, routes]], dtype=torch.int32, device="cuda"
    )
    ready_rows = torch.zeros(1, dtype=torch.int32, device="cuda")
    host_ready = torch.tensor([1], dtype=torch.int32, pin_memory=True)
    output = torch.empty(2 * routes, n, dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()

    quack_gemm(
        x_buffers,
        weights,
        output,
        C=None,
        tile_count_semaphore=None,
        tile_M=64,
        tile_N=128,
        cluster_M=2,
        cluster_N=1,
        cluster_K=1,
        pingpong=True,
        persistent=True,
        is_dynamic_persistent=False,
        cu_seqlens_m=None,
        A_idx=a_idx_buffers,
        gather_work_table=work_table,
        gather_work_table_ready=ready_rows,
        multi_buffer_gather=True,
        use_tma_gather=False,
    )
    time.sleep(0.01)
    copy_stream = torch.cuda.Stream()
    with torch.cuda.stream(copy_stream):
        ready_rows.copy_(host_ready, non_blocking=True)
    torch.cuda.synchronize()

    reference = torch.cat(
        [
            x[a_idx.long()].float() @ weights[0].float().mT
            for x, a_idx in zip(x_buffers, a_idx_buffers)
        ]
    ).to(output.dtype)
    torch.testing.assert_close(output, reference, atol=3e-2, rtol=1e-3)


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize(
    ("activation", "cluster_m", "pingpong"),
    [(None, 1, False), (None, 2, True), ("relu", 2, False), ("swiglu", 2, True)],
)
def test_indexed_gather_reads_table_tokens(activation, cluster_m, pingpong, dtype):
    """Discrete/repeated tokens, N bundles, K tails, and partially empty M clusters."""
    from run.hopper_gather_table_gemm import (
        check_correctness,
        check_down_correctness,
        make_arg_parser,
        make_launch,
        prepare_inputs,
        validate_args,
    )

    args = make_arg_parser(include_down_projection=True).parse_args([])
    args.indexed_gather = True
    args.tokens, args.routes, args.experts = 97, 421, 3
    args.hidden, args.output_dim = 80, 768
    args.tile_m, args.tile_n, args.cluster_m = 64, 128, cluster_m
    args.max_swizzle_size = 2  # Multiple N groups per M cluster.
    args.pingpong, args.activation, args.dtype = pingpong, activation, dtype
    args.down_projection = activation is not None
    args.routing_with_replacement = True
    validate_args(args)
    torch.manual_seed(42)
    inputs = prepare_inputs(args, torch.device("cuda"))
    reference_indices = inputs.A_idx.clone()
    # A_idx must not be used for loading X in this mode. Poison it with an
    # out-of-range value; restore the independent reference after the launch.
    inputs.A_idx.fill_(args.tokens + 1000)
    make_launch(args, inputs)()
    torch.cuda.synchronize()
    inputs.A_idx = reference_indices
    check_correctness(inputs, activation=activation, atol=3e-2, rtol=1e-3)
    assert inputs.up_output.shape == (args.routes, args.output_dim)
    assert inputs.route_offsets[0][-1] == args.routes
    if args.down_projection:
        check_down_correctness(inputs, atol=3e-2, rtol=1e-3)


@pytest.mark.parametrize("proxy_mode", ["thread", "process"])
@pytest.mark.parametrize(
    ("routes", "extra_args"),
    [(2, []), (773, ["--pingpong"]),
     (773, ["--pingpong", "--activation", "swiglu", "--down-projection"])],
)
def test_stream_indexed_gather_proxy(proxy_mode, routes, extra_args):
    """Exercise proxy-built indexed rows, readiness waits, and numerical references."""
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    artifact = root / "run/cpu_proxy/build" / (
        "libstream_gather_proxy_thread.so" if proxy_mode == "thread" else "stream_gather_proxy"
    )
    if not artifact.is_file():
        pytest.skip("build run/cpu_proxy on Hopper before running proxy integration tests")
    result = subprocess.run(
        [
            sys.executable, str(root / "run/hopper_stream_gather_table_gemm.py"),
            "--indexed-gather", "--proxy-mode", proxy_mode,
            "--tokens", "512", "--routes", str(routes), "--experts", "3",
            "--hidden", "64", "--output-dim", "512",
            "--tile-m", "128", "--tile-n", "128", "--cluster-m", "2",
            "--max-swizzle-size", "2", "--warmup", "1", "--iterations", "2",
            "--timing-samples", "1", "--flush-entries", "1", "--flush-interval-us", "10",
            *extra_args,
        ],
        cwd=root, capture_output=True, text=True, timeout=300,
    )
    # The runner compares GEMM values against float32 PyTorch references;
    # the SwiGLU case additionally verifies the packed grouped down projection.
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Reference check: PASSED" in result.stdout


@pytest.mark.parametrize(
    "proxy_mode,down_mode,trace_ready",
    [(proxy, mode, False) for proxy in ("thread", "process")
     for mode in ("tma", "waves_reduce", "combine")]
    + [("thread", "waves_reduce", True), ("thread", "combine", True)],
)
def test_stream_down_projection2_proxy(proxy_mode, down_mode, trace_ready):
    """Check both GEMMs numerically after repeated streaming launches and resets."""
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    artifact = root / "run/cpu_proxy/build" / (
        "libstream_gather_proxy_thread.so" if proxy_mode == "thread" else "stream_gather_proxy"
    )
    if not artifact.is_file():
        pytest.skip("build run/cpu_proxy on Hopper before running proxy integration tests")
    flags = [
        "--down-projection2", "--activation", "swiglu", "--pingpong",
        "--multi-buffer-gather", "--balanced-multi-buffer-gather",
        "--round-robin-m-clusters", "--num-input-buffers", "2",
        "--tokens-per-buffer", "97", "--routes-per-buffer", "421",
        "--routing-with-replacement", "--experts", "3",
        "--hidden", "128", "--output-dim", "256",
        "--tile-m", "64", "--tile-n", "128", "--max-swizzle-size", "1",
        "--down-tile-m", "64", "--down-tile-n", "64", "--down-cluster-m", "1",
        "--down-max-swizzle-size", "1",
    ]
    if down_mode != "tma":
        flags += [
            "--down-gather-table", "--down-gather-table-expert-waves",
            "--down-gather-table-wave-barrier", "--down-pingpong",
            "--down-scatter-table", "--down-n-tile-major-output",
            "--down-multi-buffer-scatter", "--down-scatter-output-buffers", "2",
            "--down-epilogue-store", "bulk_rows_reduce",
        ]
        if down_mode == "combine":
            flags += ["--down-combine-in-place"]
        else:
            flags += ["--down-scatter-table-with-replacement"]
    if trace_ready:
        # Multiple waves and a partial tail; keep both numerical reference checks.
        flags += ["--trace-down-ready", "--down-gather-table-publish-ready",
                  "--hidden", "512", "--routes-per-buffer", "4097"]
    result = subprocess.run(
        [
            sys.executable, str(root / "run/hopper_stream_gather_table_gemm.py"),
            "--proxy-mode", proxy_mode, "--warmup", "1", "--iterations", "2",
            "--timing-samples", "1", "--flush-entries", "2", "--flush-interval-us", "5",
            *flags,
        ],
        cwd=root, capture_output=True, text=True, timeout=300,
    )
    # The CLI compares up and down values with float32 and same-dtype references.
    # Repeated launches catch omitted reduction resets and in-place input restores.
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Reference check: PASSED (up max error" in result.stdout
    assert "down max error" in result.stdout
    if trace_ready:
        import re

        lines = [line for line in result.stdout.splitlines()
                 if line.startswith("CPU down-ready launch ")]
        assert len(lines) == 1, result.stdout  # Only the final measured launch.
        assert lines[0].startswith("CPU down-ready launch 2:"), result.stdout
        for line in lines:
            observations = re.findall(r"\[(\d+),(\d+)\) at ([0-9.]+) us", line)
            assert observations, line
            previous, previous_time = 0, 0.0
            for start, end, timestamp in observations:
                assert int(start) == previous < int(end) <= 8
                assert float(timestamp) >= previous_time
                previous, previous_time = int(end), float(timestamp)
            assert previous == 8  # hidden=512, down tile_n=64; includes final publication.
    else:
        assert "CPU down-ready launch " not in result.stdout
    if down_mode != "tma":
        import re

        throughputs = {}
        for label in ("excluding", "including"):
            match = re.search(
                rf"Effective throughput \({label} reset\): ([0-9.]+) TFLOP/s", result.stdout
            )
            assert match is not None, result.stdout
            throughputs[label] = float(match.group(1))
        assert throughputs["excluding"] >= throughputs["including"] > 0
    else:
        assert "Effective throughput:" in result.stdout


@torch.inference_mode()
@pytest.mark.parametrize(
    "mode,multi_input,indexed",
    [("tma", False, False), ("waves", False, True),
     ("multi_scatter", True, False), ("reduce", False, False),
     ("publish", True, False)],
)
def test_gather_table_down_projection2(mode, multi_input, indexed):
    """Compose activated gather with configurable down GEMM, including graph replay."""
    from run.hopper_gather_table_gemm import (
        check_correctness,
        check_down_correctness,
        make_arg_parser,
        make_launch,
        prepare_inputs,
        validate_args,
    )

    flags = [
        "--down-projection2", "--activation", "swiglu",
        "--tokens", "97", "--routes", "421", "--experts", "3",
        "--hidden", "80", "--output-dim", "256",
        "--tile-m", "64", "--tile-n", "128", "--max-swizzle-size", "1",
        "--routing-with-replacement",
        "--down-tile-m", "64", "--down-tile-n", "64", "--down-cluster-m", "1",
        "--down-max-swizzle-size", "1",
    ]
    if mode == "waves":
        # Enough tiles for multiple persistent waves on Hopper.
        flags += ["--routes", "12613"]
    if mode != "tma":
        flags += [
            "--down-gather-table", "--down-gather-table-expert-waves",
            "--down-gather-table-wave-barrier", "--down-pingpong",
            "--down-scatter-table", "--down-n-tile-major-output",
            "--down-epilogue-store", "bulk_rows_reduce" if mode == "reduce" else "bulk_rows",
        ]
    if mode == "publish":
        flags += [
            "--down-gather-table-publish-ready",
            "--down-multi-buffer-scatter", "--down-scatter-output-buffers", "3",
            "--down-epilogue-store", "bulk_rows_reduce",
            "--down-scatter-table-with-replacement",
        ]
    if mode == "multi_scatter":
        flags += [
            "--down-multi-buffer-scatter", "--down-scatter-output-buffers", "3",
            "--down-scatter-output-rows", "100", "250", "492",
            "--down-scatter-output-capacity-rows", "160", "300", "512",
        ]
    if mode == "reduce":
        flags += ["--down-scatter-table-with-replacement",
                  "--down-scatter-table-destination-rows", "211"]
    if multi_input:
        flags += ["--multi-buffer-gather", "--num-input-buffers", "2"]
    args = make_arg_parser(
        include_down_projection=True, include_down_projection2=True
    ).parse_args(flags)
    args.indexed_gather = indexed
    validate_args(args)
    torch.manual_seed(42)
    inputs = prepare_inputs(args, torch.device("cuda"))
    launch = make_launch(args, inputs)
    for _ in range(2):
        launch()
    torch.cuda.synchronize()
    check_correctness(inputs, activation=args.activation, atol=args.atol, rtol=args.rtol)
    check_down_correctness(inputs, atol=args.atol, rtol=args.rtol)

    # Changing the source between replays catches stale intermediates. Two launches
    # in one graph also catch missing per-invocation resets for reduction stores.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
        launch()
    buffers = inputs.X if isinstance(inputs.X, tuple) else (inputs.X,)
    for scale in (0.5, -0.75):
        for buffer in buffers:
            buffer.mul_(scale)
        graph.replay()
        torch.cuda.synchronize()
        check_correctness(inputs, activation=args.activation, atol=args.atol, rtol=args.rtol)
        check_down_correctness(inputs, atol=args.atol, rtol=args.rtol)


@torch.inference_mode()
@pytest.mark.parametrize("num_buffers", [1, 32])
def test_gather_table_swiglu_without_primary_epilogue_storage(num_buffers):
    """No preactivation D or input C: both primary epilogue layouts are None.

    Keep the reported 128x128 pingpong tile and balanced/round-robin scheduling,
    but shrink GEMM dimensions to isolate the host-to-kernel annotation failure.
    """
    from run.hopper_gather_table_gemm import (
        check_correctness,
        make_arg_parser,
        make_launch,
        prepare_inputs,
        validate_args,
    )

    flags = [
        "--tokens", "32", "--routes", "17", "--experts", "2",
        "--hidden", "64", "--output-dim", "128",
        "--tile-m", "128", "--tile-n", "128", "--pingpong",
        "--activation", "swiglu",
    ]
    if num_buffers > 1:
        flags += [
            "--multi-buffer-gather", "--balanced-multi-buffer-gather",
            "--round-robin-m-clusters", "--num-input-buffers", str(num_buffers),
            "--tokens-per-buffer", "32", "--routes-per-buffer", "17",
        ]
    args = make_arg_parser(include_down_projection=True).parse_args(flags)
    validate_args(args)
    torch.manual_seed(42)
    inputs = prepare_inputs(args, torch.device("cuda"))
    make_launch(args, inputs)()
    torch.cuda.synchronize()
    # The runner uses store_preact=False and C=None. Its reference compares
    # the activated output to fp32 SwiGLU and a same-dtype rounding baseline.
    check_correctness(inputs, activation="swiglu", atol=args.atol, rtol=args.rtol)


@pytest.mark.parametrize("tiled", [False, True])
def test_down_combine_in_place_original_tokens(tiled):
    """Combine inference tensors from a normal caller, including graph capture."""
    from run.hopper_gather_table_gemm import (
        check_correctness, check_down_correctness, make_arg_parser,
        make_launch, prepare_inputs, validate_args,
    )

    flags = [
        "--multi-buffer-gather", "--balanced-multi-buffer-gather",
        "--round-robin-m-clusters", "--num-input-buffers", "3",
        "--tokens-per-buffer", "32", "--routes-per-buffer", "17",
        "--experts", "3", "--hidden", "128", "--output-dim", "128",
        "--tile-m", "64", "--tile-n", "128", "--pingpong",
        "--activation", "swiglu", "--routing-with-replacement",
        "--down-projection2", "--down-combine-in-place",
        "--down-tile-m", "64", "--down-tile-n", "64", "--down-pingpong",
        "--down-gather-table", "--down-gather-table-expert-waves",
        "--down-max-swizzle-size", "1", "--down-gather-table-wave-barrier",
    ]
    if tiled:
        flags += ["--down-n-tile-major-output"]
    args = make_arg_parser(
        include_down_projection=True, include_down_projection2=True
    ).parse_args(flags)
    validate_args(args)
    torch.manual_seed(42)
    inputs = prepare_inputs(args, torch.device("cuda"))
    originals = tuple(x.clone() for x in inputs.X)
    assert all(x.data_ptr() == y.data_ptr()
               for x, y in zip(inputs.X, inputs.down_inputs.output_buffers()))

    # Independent reference: iterate original buffer/expert routing, without
    # using output_segments, the scatter table, or the packed intermediate.
    references = []
    used = []
    for b, source in enumerate(originals):
        reference = torch.zeros_like(source, dtype=torch.float32)
        counts = torch.zeros(source.shape[0], dtype=torch.int32, device=source.device)
        offsets = inputs.route_offsets[b]
        for e, (start, end) in enumerate(zip(offsets, offsets[1:])):
            indices = inputs.A_idx[b][start:end].long()
            preact = source[indices].float() @ inputs.W[e].float()
            gate, up = preact.chunk(2, dim=-1)
            activated = (torch.nn.functional.silu(gate) * up).to(source.dtype)
            values = activated.float() @ inputs.W_down[e].float()
            reference.index_add_(0, indices, values)
            counts.index_add_(0, indices, torch.ones_like(indices, dtype=torch.int32))
        references.append(reference)
        used.append(counts > 0)
    reference = torch.cat(references)
    used = torch.cat(used)
    assert (~used).any()  # Include tokens with no local expert contribution.

    launch = make_launch(args, inputs)
    assert not torch.is_inference_mode_enabled()
    assert all(torch.is_inference(x) for x in inputs.X)

    def verify():
        actual = inputs.down_inputs.collected_up_output()
        torch.testing.assert_close(actual.float(), reference, atol=6e-2, rtol=2e-2)
        torch.testing.assert_close(actual[~used], torch.zeros_like(actual[~used]), atol=0, rtol=0)
        check_correctness(inputs, activation="swiglu", atol=args.atol, rtol=args.rtol)
        check_down_correctness(inputs, atol=args.atol, rtol=args.rtol)

    for _ in range(2):
        launch()
        torch.cuda.synchronize()
        verify()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
        launch()
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        verify()


@torch.inference_mode()
@pytest.mark.parametrize(
    "cluster_m,single_wave,external_addresses",
    [(1, True, False), (1, False, False), (2, False, False), (1, True, True)],
)
def test_wave_ready_publication_tail_and_replay(monkeypatch, cluster_m, single_wave, external_addresses):
    """Numerical scatter reduction plus final publication/reset on partial waves."""
    from quack.cute_dsl_utils import get_max_active_clusters
    from run import hopper_pregather_gemm as runner

    capacity = get_max_active_clusters(cluster_m)
    tile_m = tile_n = 128
    # P+1 clusters per N tile gives multiple waves with a partial last wave.
    # Both experts have M tails; cluster_M=2 includes entirely predicated CTAs.
    counts = [3, 3] if single_wave else [tile_m * cluster_m * (capacity - 1) + 1, 3]
    flags = [
        "hopper_pregather_gemm.py", "--routes", str(sum(counts)),
        "--tokens", "97", "--experts", "2", "--hidden", "64", "--output-dim", "320",
        "--tile-m", str(tile_m), "--tile-n", str(tile_n), "--cluster-m", str(cluster_m),
        "--pingpong", "--gather-table", "--gather-table-expert-waves",
        "--gather-table-wave-barrier", "--gather-table-publish-ready",
        "--max-swizzle-size", "1", "--scatter-table", "--multi-buffer-scatter",
        "--scatter-output-buffers", "3", "--scatter-table-with-replacement",
        "--n-tile-major-output", "--epilogue-store", "bulk_rows_reduce",
    ]
    monkeypatch.setattr("sys.argv", flags)
    args = runner.parse_args()
    runner.validate_args(args, prepacked=True)
    torch.manual_seed(42)
    a = torch.randn(sum(counts), args.hidden, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(2, args.hidden, args.output_dim, dtype=a.dtype, device=a.device) / 8
    inputs = runner.prepare_grouped_inputs(args, a, weights, counts)
    reference_inputs = inputs
    if external_addresses:
        initial = inputs
        addresses = torch.empty_like(initial.scatter_row_addresses)
        reserved_indices = torch.arange(2 * args.routes, dtype=torch.int32, device=a.device)
        live_indices = reserved_indices[:args.routes]
        for invalid in (reserved_indices, live_indices.view(1, -1), live_indices.long(),
                        reserved_indices[::2], live_indices.cpu()):
            with pytest.raises(ValueError, match="identity_row_indices"):
                runner.prepare_grouped_inputs(args, a, weights, counts, identity_row_indices=invalid)

        slab = torch.empty(initial.gather_work_table.numel() + initial.wave_ready_prefix.numel(),
                           dtype=torch.int32, device=a.device)
        table = slab[:initial.gather_work_table.numel()].view_as(initial.gather_work_table)
        prefix = slab[table.numel():]

        def unexpected_build(*args, **kwargs):
            pytest.fail("prepare_grouped_inputs rebuilt externally published metadata")

        monkeypatch.setattr(runner, "build_scatter_row_addresses", unexpected_build)
        from run import wave_ready
        monkeypatch.setattr(wave_ready, "build_expert_wave_schedule", unexpected_build)
        with monkeypatch.context() as preparation:
            preparation.setattr(torch, "arange", unexpected_build)
            inputs = runner.prepare_grouped_inputs(
                args, a, weights, counts, output_buffers=initial.output_buffers(),
                scatter_row_addresses=addresses, external_wave_schedule=(table, prefix),
                identity_row_indices=live_indices,
            )
        assert inputs.A_idx is live_indices
        assert inputs.gather_work_table is table and inputs.wave_ready_prefix is prefix
        assert inputs.scatter_row_addresses is addresses
        assert inputs.scatter_mapping is None and inputs.scatter_table is None
        # Publish after preparation. The independent logical row indices are for the reference.
        addresses.copy_(initial.scatter_row_addresses)
        table.copy_(initial.gather_work_table)
        prefix.copy_(initial.wave_ready_prefix)
        reference_inputs = replace(inputs, scatter_table=initial.scatter_table)
    assert inputs.A_idx is inputs.identity_A_idx
    launch = runner.make_launch(args, inputs)
    num_work = inputs.gather_work_table.shape[0]  # x=1
    if single_wave:
        assert inputs.wave_ready_prefix.numel() == 1
    else:
        assert num_work > inputs.wave_work_ids and num_work % inputs.wave_work_ids != 0

    def invoke():
        inputs.zero_up_output()
        launch()

    def verify():
        torch.cuda.synchronize()
        runner.check_correctness(reference_inputs, activation=None, atol=args.atol, rtol=args.rtol)
        assert inputs.ready_groups.item() == 3
        assert inputs.wave_store_workspace[0].item() == num_work * cluster_m

    for _ in range(2):
        inputs.wave_store_workspace.fill_(123456)
        invoke()
        verify()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()
        invoke()
    for scale in (0.5, -0.75):
        a.mul_(scale)
        inputs.wave_store_workspace.fill_(123456)
        graph.replay()
        verify()
