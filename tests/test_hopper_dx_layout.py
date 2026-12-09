"""Check the SM90 dX constructor and its B layout on hosts without a CUDA toolchain."""

import __future__
import ast
import enum
import math
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _host_definition(file, name, env, owner=None):
    # Importing quack initializes CuTe. Load the ordinary Python definitions in isolation
    # so this check can reach the same FFI constructor on a CPU-only Mac.
    path = Path(__file__).resolve().parents[1] / "quack" / file
    body = ast.parse(path.read_text()).body
    if owner:
        body = next(node.body for node in body if getattr(node, "name", None) == owner)
    node = next(node for node in body if getattr(node, "name", None) == name)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(path), "exec", __future__.annotations.compiler_flag), env)
    return env[name]


def test_dx_bulk_row_constructor_and_weight_layout():
    # Only the CUDA-specific host primitives are stand-ins. Stop at the CuTe compiler call.
    bf16 = SimpleNamespace(width=16)
    cutlass = SimpleNamespace(
        BFloat16=bf16, Float16=SimpleNamespace(width=16),
        utils=SimpleNamespace(get_smem_capacity_in_bytes=lambda arch: None),
    )
    cute = SimpleNamespace(
        arch=SimpleNamespace(WARP_SIZE=32),
        runtime=SimpleNamespace(make_fake_stream=lambda **kwargs: None),
        compile=lambda kernel, *args, **kwargs: kernel,
        size=lambda tensor, mode: tensor.shape[mode[0]],
        make_layout=lambda shape, stride: (shape, stride),
        make_tensor=lambda storage, layout: (storage, *layout),
    )
    env = dict(
        math=math, enum=enum, IntEnum=enum.IntEnum, partial=partial, Float32=torch.float32,
        cutlass=cutlass, cute=cute, pipeline=SimpleNamespace(NamedBarrier=SimpleNamespace),
    )
    _host_definition("gemm_config.py", "SplitKMode", env)
    _host_definition("gemm_base.py", "NamedBarrierGemm", env)
    split = _host_definition("gemm_base.py", "_init_split_k", env, "GemmBase")
    init = _host_definition("gemm_sm90.py", "__init__", env, "GemmSm90")
    sm90 = type("GemmSm90", (), {"arch": 90, "__init__": init, "_init_split_k": split})
    build = _host_definition("gemm_tvm_ffi_utils.py", "compile_gemm_kernel", env)
    interleave = _host_definition("layout_utils.py", "concat_to_interleave", env)

    options = dict(
        GemmCls=sm90, a_dtype=bf16, tile_shape_mn=(192, 128), cluster_shape_mnk=(1, 1, 1),
        pingpong=True, persistent=True, gather_A=True, is_dynamic_persistent=False,
        device_capacity=(9, 0), mA=None, mB=None, mD=None, mC=None, epi_args=None,
        scheduler_args=None, varlen_args=None, gather_table=True, epilogue_store="bulk_rows_reduce",
        n_tile_major_output=True,
    )
    w1 = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3).mT
    dh = torch.tensor([[2., -1., 3., 1., -1., 2., 1., 0.]])
    gate, up = w1.chunk(2, dim=2)
    expected = dh[:, ::2] @ gate.mT + dh[:, 1::2] @ up.mT
    for layout in (None, ("B",)):
        kernel = build(**options, concat_layout=layout)
        assert kernel.concat_layout == (layout or ())
        if "B" in kernel.concat_layout:
            b = w1.permute(1, 2, 0)  # kernel order (N, K, E)
            tensor = SimpleNamespace(shape=b.shape, stride=b.stride(), iterator=b)
            storage, (n, (p, i), e), (sn, (sp, si), se) = interleave(tensor, 1)
            pairs = storage.as_strided((e, n, i, p), (se, sn, si, sp))
        else:
            pairs = torch.stack((gate, up), dim=-1)
        actual = torch.einsum("rjp,enjp->ern", dh.view(1, 4, 2), pairs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    for change in (
        dict(concat_layout=("A",)), dict(concat_layout=("B", "out")),
        dict(epilogue_store="bulk_rows"),
        dict(n_tile_major_output=False), dict(gather_table=False), dict(gather_table_num_buffers=2),
        dict(pingpong=False), dict(split_k=2), dict(a_dtype=SimpleNamespace(width=8)),
    ):
        with pytest.raises(AssertionError):
            build(**{**options, "concat_layout": ("B",), **change})
