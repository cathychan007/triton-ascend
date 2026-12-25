"""NCHW strips and Load3Dv2. Identity weights expose the L0A panel."""
import sys
from pathlib import Path

_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))

import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_offline, lower_offline, npu_available


@tla.jit
def strip_panel(X, Identity, Y, M_START, K_START, H: tl.constexpr, ROW: tl.constexpr, M: tl.constexpr,
                K: tl.constexpr, TOP: tl.constexpr, BOTTOM: tl.constexpr):
    with tla.scope.cube():
        x = tla.view(X, (1, 63, H, 31), strides=(60543, 961, 31, 1), offsets=(0, 0, ROW, 0))
        strip = tla.alloc((1, 4, H, 31, 16), X.dtype.element_ty, space="l1")
        weights = tla.alloc((K // 16, K // 16, 16, 16), X.dtype.element_ty, space="l1")
        a = tla.alloc((K // 16, (M + 15) // 16, 16, 16), X.dtype.element_ty, space="l0a")
        b = tla.alloc((K // 16, K // 16, 16, 16), X.dtype.element_ty, space="l0b")
        acc = tla.alloc((K // 16, (M + 15) // 16, 16, 16), tl.float32, space="l0c")
        tla.load_nchw_to_l1(x, strip)
        tla.load_gm_to_l1(tla.view(Identity, (K, K)), weights)
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 0)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 0)
        tla.load3d(strip, a, M_START, M, K_START, K, kernel=(3, 3), padding=(1, 1, TOP, BOTTOM))
        tla.copy_l1_to_l0(weights, b, tla.CopyL1ToL0Params(is_transpose=False, k_part_idx=0, k_part=K,
                                                          k_part_ceil=K, k_part_loop=1, k_part_actual=K, m=K))
        tla.sync.set_flag(tla.sync.PIPE.MTE1, tla.sync.PIPE.M, 0)
        tla.sync.wait_flag(tla.sync.PIPE.MTE1, tla.sync.PIPE.M, 0)
        tla.cube.mmad_l0(a, b, acc, m=(M + 15) // 16 * 16, n=K, k=K, clear_accum=True, disable_gemv=True,
                         unit_flag_ctrl=tla.UnitFlagMode.DISABLED)
        tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
        tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
        tla.store_l0c_to_gm(acc, tla.view(Y, ((M + 15) // 16 * 16, K)),
                            tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                    unit_flag_ctrl=tla.UnitFlagMode.DISABLED))
        tla.sync.barrier(tla.sync.PIPE.ALL)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_strip_ir(dtype):
    sig = {"X": "*" + dtype, "Identity": "*" + dtype, "Y": "*fp32", "M_START": "i32", "K_START": "i32"}
    constants = dict(H=7, ROW=3, M=128, K=64, TOP=0, BOTTOM=0)
    module, ctx = compile_offline(strip_panel, sig, constants)
    text = str(lower_offline(module, ctx))
    assert text.count("hivm.hir.nchw2nc1hwc0 ") == 1
    assert text.count("hivm.hir.load3d ") == 1
    assert "961, 31, 1" in text
    assert "kernel_h = 3 : i64" in text and "kernel_w = 3 : i64" in text
    assert "memref<4x8x16x16x" in text


@pytest.mark.skipif(not npu_available(), reason="requires Ascend 950")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("pos, mr, row, height, top, bottom, k_start, k", [
    (0, 128, 0, 6, 1, 0, 0, 128),
    (128, 128, 3, 7, 0, 0, 512, 64),
    (896, 65, 27, 4, 0, 1, 512, 64),
])
def test_strip_panel(dtype, pos, mr, row, height, top, bottom, k_start, k):
    import torch
    import torch_npu  # noqa: F401

    ty = getattr(torch, dtype)
    image = (torch.arange(63 * 31 * 31).reshape(1, 63, 31, 31) % 127 + 1).to(ty)
    padded = torch.nn.functional.pad(image.float(), (0, 0, 0, 0, 0, 1))
    # Unfold produces [C,Kh,Kw,M]. Reorder the channels into C1 and C0.
    panel = torch.nn.functional.unfold(padded, 3, padding=1).view(4, 16, 3, 3, -1)
    panel = panel.permute(4, 0, 2, 3, 1).reshape(31 * 31, 576)
    expected = panel[pos:pos + mr, k_start:k_start + k]
    output = torch.full(((mr + 15) // 16 * 16, k), float("nan"), device="npu", dtype=torch.float32)
    strip_panel[(1, )](image.npu(), torch.eye(k, dtype=ty).npu(), output, pos % 31, k_start,
                       H=height, ROW=row, M=mr, K=k, TOP=top, BOTTOM=bottom, unit_flag=False, sync_solver=False)
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu()[:mr], expected, atol=0, rtol=0)
