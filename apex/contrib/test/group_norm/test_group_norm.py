#!/usr/bin/env python

#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#

import functools
import importlib
import pathlib
import sys
import unittest

import torch

SKIP_TEST = None
try:
    from apex.contrib.group_norm import GroupNorm
    from apex.contrib.group_norm.group_norm import (
        cuda_group_norm_nhwc_one_pass,
        cuda_group_norm_nhwc_two_pass,
        cuda_group_norm_v2_nhwc,
        get_cc_and_sm_count,
    )
except ImportError as e:
    SKIP_TEST = e


def torch_group_norm_high_precision(x, g, w, b, eps, act="", *, compute_type):
    xdtype = x.dtype
    y = torch.nn.functional.group_norm(
        x.to(compute_type),
        g,
        w.to(compute_type),
        b.to(compute_type),
        eps,
    )
    if act in ["silu", "swish"]:
        y = torch.nn.functional.silu(y)
    y = y.to(dtype=xdtype)
    return y


torch_group_norm_high_precision_fp64 = functools.partial(
    torch_group_norm_high_precision,
    compute_type=torch.float64,
)


@functools.cache
def relative_ulp(dtype, device):
    # Unit in the Last Place
    one = torch.tensor(1.0, dtype=dtype, device=device)
    two = torch.tensor(2.0, dtype=dtype, device=device)
    return (torch.nextafter(one, two) - one).item()


def _ref_compute_type(ref_func, xdtype: torch.dtype) -> torch.dtype:
    # `torch_group_norm_high_precision_fp64` is a functools.partial with compute_type keyword.
    if isinstance(ref_func, functools.partial):
        compute_type = (ref_func.keywords or {}).get("compute_type", None)
        if compute_type is not None:
            return compute_type
    return xdtype


def _estimate_group_norm_test_bytes(
    *,
    N: int,
    C: int,
    H: int,
    W: int,
    xdtype: torch.dtype,
    wdtype: torch.dtype,
    ref_func,
) -> int:
    """
    Conservative VRAM estimate for `verify_group_norm`.

    The reference path converts to a high-precision compute type (fp64 by default)
    and runs both forward+backward while retaining graphs, which can roughly require
    multiple full-size buffers at once. We intentionally over-estimate to avoid OOMs.
    """
    numel = int(N) * int(C) * int(H) * int(W)
    ref_dtype = _ref_compute_type(ref_func, xdtype)

    x_bytes = numel * int(xdtype.itemsize)
    ref_bytes = numel * int(ref_dtype.itemsize)

    # Live tensors: x, dy, y_ref, y_tst, dx_ref/dx_tst + autograd saved buffers.
    # Empirically, a ~10x multiplier on the reference compute buffers is a safer
    # lower bound for fp64 reference on large tensors.
    #
    # Keep the estimate simple and intentionally conservative:
    # - Base fp16/bf16 buffers: ~6x (x, dy, y, grads/temps)
    # - Reference high-precision buffers: ~10x
    estimate = (6 * x_bytes) + (10 * ref_bytes)

    # Small extras: weights/bias/grads.
    estimate += 6 * int(C) * int(wdtype.itemsize)
    return int(estimate)


def _has_sufficient_cuda_memory(required_bytes: int, *, safety_factor: float = 0.90) -> bool:
    if not torch.cuda.is_available():
        return False
    # `mem_get_info` reports free/total for the current device.
    free_bytes, _total_bytes = torch.cuda.mem_get_info()
    return required_bytes <= int(free_bytes * safety_factor)


@unittest.skipIf(SKIP_TEST, f"{SKIP_TEST}")
class GroupNormTest(unittest.TestCase):
    def setUp(self, seed=0):
        super().setUp()
        torch.manual_seed(seed)

    def verify_group_norm(
        self,
        tst_func,
        N=32,
        C=128,
        H=256,
        W=256,
        G=32,
        ref_func=torch_group_norm_high_precision_fp64,
        xdtype=torch.float16,
        wdtype=torch.float32,
        eps=1e-5,
        memory_format=torch.channels_last,
        device="cuda",
        act="",
    ):
        # create data
        x_shape = (N, C, H, W)
        w_shape = (C,)
        weight = torch.rand(w_shape, dtype=wdtype, device="cuda", requires_grad=True)
        bias = torch.rand(w_shape, dtype=wdtype, device="cuda", requires_grad=True)
        x = -2.3 + 0.5 * torch.randn(x_shape, dtype=xdtype, device="cuda")
        x = x.to(memory_format=memory_format)
        dy = 0.1 * torch.randn_like(x)
        x.requires_grad_(True)

        # forward pass
        y_ref = ref_func(x, G, weight, bias, eps, act)
        if tst_func is GroupNorm:
            gn = GroupNorm(G, C, eps, device=device, dtype=wdtype, act=act)
            with torch.no_grad():
                gn.weight = torch.nn.Parameter(weight)
                gn.bias = torch.nn.Parameter(bias)
            y_tst = gn(x)
        else:
            y_tst = tst_func(x, G, weight, bias, eps, act)

        # backward pass
        y_ref.backward(dy, retain_graph=True)
        dx_ref, dw_ref, db_ref = [t.grad.clone() for t in [x, weight, bias]]
        x.grad.zero_()
        weight.grad.zero_()
        bias.grad.zero_()
        y_tst.backward(dy, retain_graph=True)
        if tst_func is GroupNorm:
            dx_tst, dw_tst, db_tst = x.grad, gn.weight.grad, gn.bias.grad
        else:
            dx_tst, dw_tst, db_tst = [t.grad.clone() for t in [x, weight, bias]]

        # compare
        torch.testing.assert_close(
            y_tst, y_ref, atol=1e-2, rtol=relative_ulp(y_ref.dtype, y_ref.device)
        )
        torch.testing.assert_close(
            dx_tst, dx_ref, atol=1e-2, rtol=relative_ulp(dx_ref.dtype, dx_ref.device)
        )
        torch.testing.assert_close(
            dw_tst, dw_ref, atol=1e-2, rtol=relative_ulp(dw_ref.dtype, dw_ref.device)
        )
        torch.testing.assert_close(
            db_tst, db_ref, atol=1e-2, rtol=relative_ulp(db_ref.dtype, db_ref.device)
        )

    def test_fp16_one_pass_algo(self):
        self.verify_group_norm(cuda_group_norm_nhwc_one_pass, act="")

    def test_fp16_two_pass_algo(self):
        self.verify_group_norm(cuda_group_norm_nhwc_two_pass, act="")

    def test_fp16_one_pass_algo_with_swish(self):
        self.verify_group_norm(cuda_group_norm_nhwc_one_pass, act="swish")

    def test_fp16_two_pass_algo_with_swish(self):
        self.verify_group_norm(cuda_group_norm_nhwc_two_pass, act="swish")

    def test_bf16_one_pass_algo(self):
        self.verify_group_norm(cuda_group_norm_nhwc_one_pass, xdtype=torch.bfloat16, act="")

    def test_bf16_two_pass_algo(self):
        self.verify_group_norm(cuda_group_norm_nhwc_two_pass, xdtype=torch.bfloat16, act="")

    def test_bf16_one_pass_algo_with_swish(self):
        self.verify_group_norm(cuda_group_norm_nhwc_one_pass, xdtype=torch.bfloat16, act="swish")

    def test_bf16_two_pass_algo_with_swish(self):
        self.verify_group_norm(cuda_group_norm_nhwc_two_pass, xdtype=torch.bfloat16, act="swish")

    def test_fp32_one_pass_algo(self):
        self.verify_group_norm(cuda_group_norm_nhwc_one_pass, xdtype=torch.float32, act="")

    def test_fp32_two_pass_algo(self):
        self.verify_group_norm(cuda_group_norm_nhwc_two_pass, xdtype=torch.float32, act="")

    def test_fp32_one_pass_algo_with_swish(self):
        self.verify_group_norm(cuda_group_norm_nhwc_one_pass, xdtype=torch.float32, act="swish")

    def test_fp32_two_pass_algo_with_swish(self):
        self.verify_group_norm(cuda_group_norm_nhwc_two_pass, xdtype=torch.float32, act="swish")

    def test_group_norm_module(self):
        self.verify_group_norm(GroupNorm, G=16, act="swish")

    def test_group_norm_inductor(self):
        N, C, H, W, G = 32, 320, 256, 256, 16

        model = (
            torch.nn.Sequential(
                GroupNorm(G, C, act="silu", dtype=torch.float16),
                torch.nn.Conv2d(C, C, kernel_size=3, padding="same"),
            )
            .cuda()
            .half()
        )
        compiled = torch.compile(model)

        x = -2.3 + 0.5 * torch.randn((N, C, H, W), dtype=torch.float16, device="cuda")
        x = x.to(memory_format=torch.channels_last)
        dy = 0.1 * torch.randn_like(x)
        x.requires_grad_(True)

        for _ in range(4):
            y = compiled(x)
            y.backward(dy)

        from torch._dynamo.utils import counters

        # TODO: Remove this when 3.9 is no longer supported
        if sys.version_info < (3, 10):
            num_graph_breaks = sum(counters["graph_break"].values())
        else:
            num_graph_breaks = counters["graph_break"].total()
        self.assertEqual(num_graph_breaks, 0, "Shouldn't see any graph breaks.")
        self.assertEqual(counters["stats"]["unique_graphs"], 1, "Expect only one graph.")

    def test_16_groups(self):
        sizes = [
            [8, 2560, 16, 16],
            [8, 1920, 32, 32],
            [8, 1920, 16, 16],
            [8, 2560, 8, 8],
            [1, 128, 16128, 1200],
        ]
        for sz in sizes:
            with self.subTest(size=sz):
                n, c, h, w = sz
                required = _estimate_group_norm_test_bytes(
                    N=n,
                    C=c,
                    H=h,
                    W=w,
                    xdtype=torch.float16,
                    wdtype=torch.float32,
                    ref_func=torch_group_norm_high_precision_fp64,
                )
                if not _has_sufficient_cuda_memory(required):
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                    raise unittest.SkipTest(
                        f"Skipping large GroupNorm case {sz}: estimated {required / 1e9:.1f} GB "
                        f"requires more than available free VRAM ({free_bytes / 1e9:.1f} GB free, "
                        f"{total_bytes / 1e9:.1f} GB total)."
                    )
                self.verify_group_norm(GroupNorm, N=n, C=c, H=h, W=w, G=16, act="swish")

    def test_large_batch_two_pass(self):
        """Regression test for divide-by-zero when batch size is large.

        When batch_size >= 256 and c >= 640, blocks_per_act_slice = 256 / n
        truncates to 0, causing div_up(hw, 0). Test all three heuristic branches.
        """
        sizes = [
            [256, 1280, 8, 8],
            [512, 640, 16, 16],
            [1024, 512, 8, 8],
        ]
        for sz in sizes:
            with self.subTest(size=sz):
                n, c, h, w = sz
                required = _estimate_group_norm_test_bytes(
                    N=n,
                    C=c,
                    H=h,
                    W=w,
                    xdtype=torch.float16,
                    wdtype=torch.float32,
                    ref_func=torch_group_norm_high_precision_fp64,
                )
                if not _has_sufficient_cuda_memory(required):
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                    raise unittest.SkipTest(
                        f"Skipping large-batch GroupNorm case {sz}: estimated "
                        f"{required / 1e9:.1f} GB requires more than available "
                        f"free VRAM ({free_bytes / 1e9:.1f} GB free, "
                        f"{total_bytes / 1e9:.1f} GB total)."
                    )
                self.verify_group_norm(
                    cuda_group_norm_nhwc_two_pass, N=n, C=c, H=h, W=w, G=32, act="silu"
                )

    def test_fp16_parameters(self):
        n, c, h, w = 8, 2560, 16, 16
        self.verify_group_norm(
            GroupNorm,
            N=n,
            C=c,
            H=h,
            W=w,
            G=16,
            xdtype=torch.float16,
            wdtype=torch.float16,
            act="swish",
        )

    @staticmethod
    @functools.cache
    def get_v2_hw_c_list():
        srcpath = pathlib.Path(__file__).parent.absolute()
        gen_module_path = (
            srcpath / ".." / ".." / "csrc" / "group_norm_v2" / "generate_gn_cuda_inst.py"
        )
        spec = importlib.util.spec_from_file_location("generate_gn_cuda_inst", gen_module_path)
        generate_gn_cuda_inst = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generate_gn_cuda_inst)
        return generate_gn_cuda_inst.hw_c_list

    def check_v2_cc_and_sm_count(self):
        cc, sm_count = get_cc_and_sm_count(torch.cuda.current_device())
        return (
            cc in GroupNorm.GN_V2_SUPPORTED_LOWER_BOUND_SM_COUNT
            and sm_count >= GroupNorm.GN_V2_SUPPORTED_LOWER_BOUND_SM_COUNT[cc]
        )

    def skip_if_v2_not_supported(self):
        if not self.check_v2_cc_and_sm_count():
            cc, sm_count = get_cc_and_sm_count(torch.cuda.current_device())
            self.skipTest(
                f"SM count {sm_count} is not supported for compute capability {cc[0]}.{cc[1]}"
            )

    def test_check_v2_legality(self):
        gn = GroupNorm(
            num_groups=16,
            num_channels=640,
            device="cuda",
            dtype=torch.float16,
            act="swish",
        )
        self.skip_if_v2_not_supported()
        # Correct
        x = torch.empty(
            8,
            640,
            32,
            32,
            dtype=torch.float16,
            device="cuda",
            memory_format=torch.channels_last,
        )
        self.assertTrue(gn._check_legality(x) and gn._check_v2_legality(x))
        # Wrong layout
        x = torch.empty(8, 640, 32, 32, dtype=torch.float16, device="cuda")
        self.assertFalse(gn._check_legality(x) and gn._check_v2_legality(x))
        # Wrong shape
        x = torch.empty(
            8,
            640,
            32,
            24,
            dtype=torch.float16,
            device="cuda",
            memory_format=torch.channels_last,
        )
        self.assertFalse(gn._check_legality(x) and gn._check_v2_legality(x))
        # Wrong dtype
        x = torch.empty(
            8,
            640,
            32,
            32,
            dtype=torch.float32,
            device="cuda",
            memory_format=torch.channels_last,
        )
        self.assertFalse(gn._check_legality(x) and gn._check_v2_legality(x))

    def test_fp16_v2_32_groups(self):
        self.skip_if_v2_not_supported()
        for n in [1, 2, 4, 8, 16, 32]:
            for hw, c in self.get_v2_hw_c_list():
                h = w = int(hw**0.5)
                assert hw == h * w
                self.verify_group_norm(
                    cuda_group_norm_v2_nhwc,
                    N=n,
                    C=c,
                    H=h,
                    W=w,
                    G=32,
                    xdtype=torch.float16,
                    wdtype=torch.float16,
                    act="",
                )

    def test_fp16_v2_16_groups_with_swish(self):
        self.skip_if_v2_not_supported()
        for n in [1, 2, 4, 8, 16, 32]:
            for hw, c in self.get_v2_hw_c_list():
                h = w = int(hw**0.5)
                assert hw == h * w
                self.verify_group_norm(
                    cuda_group_norm_v2_nhwc,
                    N=n,
                    C=c,
                    H=h,
                    W=w,
                    G=16,
                    xdtype=torch.float16,
                    wdtype=torch.float16,
                    act="swish",
                )

    def test_bf16_v2_32_groups(self):
        self.skip_if_v2_not_supported()
        for n in [1, 2, 4, 8, 16, 32]:
            for hw, c in self.get_v2_hw_c_list():
                h = w = int(hw**0.5)
                assert hw == h * w
                self.verify_group_norm(
                    cuda_group_norm_v2_nhwc,
                    N=n,
                    C=c,
                    H=h,
                    W=w,
                    G=32,
                    xdtype=torch.bfloat16,
                    wdtype=torch.bfloat16,
                    act="",
                )

    def test_bf16_v2_16_groups_with_swish(self):
        self.skip_if_v2_not_supported()
        for n in [1, 2, 4, 8, 16, 32]:
            for hw, c in self.get_v2_hw_c_list():
                h = w = int(hw**0.5)
                assert hw == h * w
                self.verify_group_norm(
                    cuda_group_norm_v2_nhwc,
                    N=n,
                    C=c,
                    H=h,
                    W=w,
                    G=16,
                    xdtype=torch.bfloat16,
                    wdtype=torch.bfloat16,
                    act="swish",
                )

    def _assert_fwd_bwd_close(self, tst_func, x_init, G, eps, act, atol=1e-2, rtol=None):
        C = x_init.shape[1]
        weight = torch.rand((C,), dtype=torch.float32, device="cuda", requires_grad=True)
        bias = torch.rand((C,), dtype=torch.float32, device="cuda", requires_grad=True)
        x = x_init.to(memory_format=torch.channels_last).detach().requires_grad_(True)
        dy = 0.1 * torch.randn_like(x)

        y_ref = torch_group_norm_high_precision_fp64(x, G, weight, bias, eps, act)
        y_ref.backward(dy)
        dx_ref, dw_ref, db_ref = [t.grad.clone() for t in (x, weight, bias)]
        x.grad.zero_()
        weight.grad.zero_()
        bias.grad.zero_()

        y_tst = tst_func(x, G, weight, bias, eps, act)
        y_tst.backward(dy)
        dx_tst, dw_tst, db_tst = [t.grad.clone() for t in (x, weight, bias)]

        if rtol is None:
            rtol = relative_ulp(y_ref.dtype, y_ref.device)
        torch.testing.assert_close(y_tst, y_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(dx_tst, dx_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(dw_tst, dw_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(db_tst, db_ref, atol=atol, rtol=rtol)

    def test_zero_and_cancelled_variance_one_and_two_pass(self):
        G = 32
        algos = [
            ("one_pass", cuda_group_norm_nhwc_one_pass),
            ("two_pass", cuda_group_norm_nhwc_two_pass),
        ]
        for algo_name, tst_func in algos:
            # (a) Exact constant input (var == 0.f) across dtypes, activations, and eps values.
            for xdtype in (torch.float32, torch.float16, torch.bfloat16):
                for act in ("", "swish"):
                    for eps in (1e-5, 1e-2):
                        with self.subTest(
                            algo=algo_name, case="const", dtype=xdtype, act=act, eps=eps
                        ):
                            x = torch.full((2, 128, 8, 8), 1.0, dtype=xdtype, device="cuda")
                            self._assert_fwd_bwd_close(tst_func, x, G, eps, act)

            # (b) Unit-scale near-constant fp32 input where E[x^2] - E[x]^2 == 0.f
            # while x - mean == +/-1e-4 != 0.
            pat = torch.where((torch.arange(8, device="cuda") % 2) == 0, 1e-4, -1e-4)
            x_near = torch.full((1, 128, 8, 8), 1.0, dtype=torch.float32, device="cuda") + pat.view(
                1, 1, 1, 8
            )
            for act in ("", "swish"):
                with self.subTest(algo=algo_name, case="near_const", act=act):
                    # True variance is 1e-8 while fp32 E[x^2] - E[x]^2 rounds to <= 0 (or +/- ~5e-7
                    # from two_pass atomicAdd order), so allow 2% rel tol at eps=1e-5.
                    self._assert_fwd_bwd_close(tst_func, x_near, G, 1e-5, act, atol=1e-2, rtol=2e-2)

            # (c) Large constant fp32 input with FMA cancellation yielding negative variance.
            with self.subTest(algo=algo_name, case="fma_cancelled"):
                eps = 1e-5
                passes = 1 if algo_name == "one_pass" else 2
                x = (
                    torch.full((1, 128, 1, 3), 4096.1, dtype=torch.float32, device="cuda")
                    .to(memory_format=torch.channels_last)
                    .detach()
                    .requires_grad_(True)
                )
                weight = torch.ones((128,), dtype=torch.float32, device="cuda", requires_grad=True)
                bias = torch.zeros((128,), dtype=torch.float32, device="cuda", requires_grad=True)
                dy = 0.1 * torch.randn_like(x)

                y, sums = torch.ops.apex.group_norm_nhwc_fprop(x, G, weight, bias, eps, "", passes)
                x_mean = sums[0].item()
                x_var = sums[1].item() - x_mean * x_mean
                self.assertLess(x_var, 0.0)
                y.backward(dy)

                self.assertTrue(torch.isfinite(y).all())
                inv_std = eps**-0.5
                x_norm = (x.detach() - x_mean) * inv_std
                dy_g = dy.reshape(1, G, -1)
                xn_g = x_norm.reshape(1, G, -1)
                m1 = (dy_g * xn_g).mean(dim=-1, keepdim=True)
                m2 = dy_g.mean(dim=-1, keepdim=True)
                expected_dx = (dy_g - (xn_g * m1 + m2)).reshape_as(dy) * inv_std
                torch.testing.assert_close(y.detach(), x_norm, atol=1e-3, rtol=1e-3)
                torch.testing.assert_close(x.grad, expected_dx, atol=1e-3, rtol=1e-3)

    def test_nan_input_propagates_without_clamping(self):
        G = 32
        algos = [
            ("one_pass", cuda_group_norm_nhwc_one_pass),
            ("two_pass", cuda_group_norm_nhwc_two_pass),
        ]
        for algo_name, tst_func in algos:
            with self.subTest(algo=algo_name):
                x = torch.ones((1, 128, 4, 4), dtype=torch.float32, device="cuda")
                x[0, 0, 0, 0] = float("nan")
                x = x.to(memory_format=torch.channels_last).detach().requires_grad_(True)
                weight = torch.ones((128,), dtype=torch.float32, device="cuda", requires_grad=True)
                bias = torch.zeros((128,), dtype=torch.float32, device="cuda", requires_grad=True)
                dy = torch.randn_like(x)

                y = tst_func(x, G, weight, bias, 1e-5, "")
                y.backward(dy)

                self.assertTrue(torch.isnan(y[0, :4]).all())
                self.assertTrue(torch.isfinite(y[0, 4:]).all())
                self.assertTrue(torch.isnan(x.grad[0, :4]).all())
                self.assertTrue(torch.isfinite(x.grad[0, 4:]).all())


if __name__ == "__main__":
    unittest.main()
