import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                    reason="requires Hopper")
@pytest.mark.parametrize("weighted", (False, True))
def test_dgated_pooled_reordered_partial_tiles(weighted):
    from quack.epilogue.library import dgated_mod

    device, dtype = "cuda", torch.bfloat16
    gen = torch.Generator(device=device).manual_seed(23)
    def tensor(*shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)
    rows, n, k = 297, 256, 128
    grad, w = tensor(311, k), tensor(2, n, k) / k**0.5
    h = tensor(rows, 2*n)
    indices = torch.randint(len(grad), (rows,), device=device, generator=gen, dtype=torch.int32)
    scale = torch.rand(rows, device=device, generator=gen) if weighted else None
    # The expert-1 tile is intentionally first. Its 263 rows use two M clusters.
    tiles = [(1, 34, 290), (0, 0, 34), (1, 290, rows)]
    table = torch.tensor([[e, lo, hi, group] for e, lo, hi in tiles for group in (0, 1)],
                         device=device, dtype=torch.int32)
    ready = torch.full((1,), len(table), dtype=torch.int32, device=device)
    dh, aux = torch.full_like(h, torch.nan), torch.full_like(h[:, :n], torch.nan)
    args = {"mAuxOut": aux}
    if weighted:
        args["mColVecBroadcast"] = scale
    dgated_mod("swiglu", has_scale=weighted, has_reduce=False).gemm(
        grad, w, dh, h, epi_args=args, A_idx=indices, gather_work_table=table,
        gather_work_table_ready=ready, tile_M=128, tile_N=128, tile_K=64,
        cluster_M=2, max_swizzle_size=1)
    for e, lo, hi in tiles:
        gate, up = h[lo:hi, ::2].float(), h[lo:hi, 1::2].float()
        da = grad[indices[lo:hi].long()].float() @ w[e].float().T
        p = scale[lo:hi, None] if weighted else 1.
        sig = gate.sigmoid()
        for result, expected in [(dh[lo:hi, ::2], p * da * up * sig * (1 + gate * (1 - sig))),
                                 (dh[lo:hi, 1::2], p * da * gate * sig),
                                 (aux[lo:hi], p * gate * sig * up)]:
            torch.testing.assert_close(result.float(), expected, atol=0.012, rtol=0.018)
