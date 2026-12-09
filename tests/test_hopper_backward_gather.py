import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                    reason="requires Hopper")
@pytest.mark.parametrize(
    "weighted,reduce_scores,n,swizzle",
    [(False, False, 256, 1), (True, False, 256, 1),
     (True, True, 272, 1), (True, True, 448, 2)],
)
def test_dgated_pooled_reordered_partial_tiles(weighted, reduce_scores, n, swizzle):
    from quack.epilogue.library import dgated_mod

    device, dtype = "cuda", torch.bfloat16
    gen = torch.Generator(device=device).manual_seed(23)
    def tensor(*shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)
    rows, k, tile_n = 297, 128, 128
    n_tiles = (n + tile_n - 1) // tile_n
    grad, w = tensor(311, k), tensor(3, n, k) / k**0.5
    h = tensor(rows, 2*n)
    indices = torch.randint(len(grad), (rows,), device=device, generator=gen, dtype=torch.int32)
    indices[34] = indices[0]
    scale = torch.rand(rows, device=device, generator=gen) if weighted else None
    if weighted:
        scale[::17] = 0
    # One empty expert, a full cluster and partial clusters in publication order.
    tiles = [(2, 34, 290), (0, 0, 34), (2, 290, rows)]
    descriptors = [*tiles, (1, rows, rows)]
    table = torch.tensor([[e, lo, hi, group] for e, lo, hi in descriptors
                          for group in range(0, n_tiles, swizzle)],
                         device=device, dtype=torch.int32)
    ready = torch.full((1,), len(table), dtype=torch.int32, device=device)
    dh, aux = torch.full_like(h, torch.nan), torch.full_like(h[:, :n], torch.nan)
    args = {"mAuxOut": aux}
    if weighted:
        args["mColVecBroadcast"] = scale
    if reduce_scores:
        storage = torch.full((rows + 256, n_tiles), torch.nan, device=device, dtype=torch.float32)
        partials = args["mColVecReduce"] = storage[128:128 + rows]
    dgated_mod("swiglu", has_scale=weighted, has_reduce=reduce_scores).gemm(
        grad, w, dh, h, epi_args=args, A_idx=indices, gather_work_table=table,
        gather_work_table_ready=ready, tile_M=128, tile_N=tile_n, tile_K=64,
        cluster_M=2, max_swizzle_size=swizzle)
    for e, lo, hi in tiles:
        gate, up = h[lo:hi, ::2].float(), h[lo:hi, 1::2].float()
        da = grad[indices[lo:hi].long()].float() @ w[e].float().T
        p = scale[lo:hi, None] if weighted else 1.
        sig = gate.sigmoid()
        for result, expected in [(dh[lo:hi, ::2], p * da * up * sig * (1 + gate * (1 - sig))),
                                 (dh[lo:hi, 1::2], p * da * gate * sig),
                                 (aux[lo:hi], p * gate * sig * up)]:
            torch.testing.assert_close(result.float(), expected, atol=0.012, rtol=0.018)
        if reduce_scores:
            products = gate * sig * up * da
            expected = torch.stack([cols.sum(dim=1) for cols in products.split(tile_n, dim=1)], dim=1)
            torch.testing.assert_close(partials[lo:hi], expected, atol=0.002, rtol=0.002)
    if reduce_scores:
        assert storage[:128].isnan().all() and storage[128 + rows:].isnan().all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="requires Hopper",
)
def test_down_weight_grad_gather_k_partial_m_tile():
    from quack.gemm_interface import gemm

    # The 264 features span two full M tiles and an eight-row tail on Hopper.
    # Expert lengths count assignments, including repeated pooled rows.
    m, n = 264, 96
    offsets = (0, 67, 67, 80)
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(19)
    do = torch.randint(-2, 3, (31, m), generator=gen, device=device).bfloat16()
    pa = torch.randint(-1, 2, (offsets[-1], n), generator=gen, device=device).bfloat16()
    indices = (torch.arange(offsets[-1], dtype=torch.int32, device=device) * 13 + 7) % len(do)
    dw2 = do.new_full((len(offsets) - 1, n, m), torch.nan)
    gemm(
        do.T,
        pa,
        out=dw2.mT,
        cu_seqlens_k=torch.tensor(offsets, dtype=torch.int32, device=device),
        A_idx=indices,
        tuned=False,
    )

    # Every integer sum is exactly representable in both FP32 and BF16.
    for expert, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        gathered = do.index_select(0, indices[begin:end]).float()
        expected = pa[begin:end].float().T @ gathered
        torch.testing.assert_close(dw2[expert].float(), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="requires Hopper",
)
@pytest.mark.parametrize(
    "tile_m,k,group_size", [(128, 128, 1), (192, 4096, 4)], ids=["small", "h800-warmup"]
)
def test_concat_b_k_scatter_reduction(tile_m, k, group_size):
    from quack.gemm import build_scatter_row_addresses, gemm

    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(814)

    def values(*shape):
        return torch.randint(-1, 2, shape, device=device, generator=rng).bfloat16()

    tile = 128
    n = 2 * group_size * tile
    dh = values(3, k)
    # Spread 64 gate/up pairs across K. Even two contributions fit exactly in BF16.
    dh.view(3, 64, -1)[:, :, 2:] = 0
    w1 = values(3, k, n).mT
    mapping = torch.tensor([[1, 0], [0, 1], [1, 0]], device=device)
    outputs = tuple(dh.new_zeros((n // tile, 2 * tile)) for _ in range(2))
    addresses = build_scatter_row_addresses(outputs, mapping, tile_n=tile, reduce=True)
    # Each descriptor spans one wave. Both routed experts must finish to publish a group.
    table = [[e, lo, hi, base] for base in (0, group_size) for e, lo, hi in ((0, 0, 2), (2, 2, 3))]
    counter = torch.zeros(2, dtype=torch.int32, device=device)
    kwargs = dict(
        C=None, tile_count_semaphore=None, tile_M=tile_m, tile_N=tile, cluster_M=1, cluster_N=1,
        pingpong=True, max_swizzle_size=group_size, sm_count=group_size,
        A_idx=torch.arange(3, device=device, dtype=torch.int32),
        gather_work_table=torch.tensor(table, device=device, dtype=torch.int32),
        epilogue_store="bulk_rows_reduce", scatter_table=addresses, multi_buffer_scatter=True,
        n_tile_major_output=True, wave_store_counter=counter,
        wave_ready_prefix=torch.tensor([0, 1, 1, 2], device=device, dtype=torch.int32),
    )
    gemm(dh, w1, outputs, concat_layout=("B",), **kwargs)
    logical_dh = torch.cat((dh[:, ::2], dh[:, 1::2]), dim=1).float()
    rows = torch.cat((logical_dh[:2] @ w1[0].float().T, logical_dh[2:] @ w1[2].float().T))
    expected = rows.new_zeros((4, n)).index_add_(0, 2 * mapping[:, 0] + mapping[:, 1], rows)
    actual = torch.cat([out.view(-1, 2, tile).transpose(0, 1).reshape(2, n) for out in outputs])
    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=0)
    assert counter.tolist() == [len(table) * group_size, 2]

    for layout, weight in [(("A",), w1), (("B", "out"), w1), (("B",), w1.contiguous())]:
        with pytest.raises(ValueError, match="concat requires"):
            gemm(dh, weight, outputs, concat_layout=layout, **kwargs)
