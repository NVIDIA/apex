import random
import time
import unittest

import numpy as np
import torch

SKIP_TEST = None
try:
    from apex.contrib import xentropy as label_smoothing
except ImportError as e:
    SKIP_TEST = e


def label_smoothing_raw(x, target, padding_idx, smoothing):
    logprobs = torch.nn.functional.log_softmax(x, dim=-1, dtype=torch.float32)

    non_pad_mask = target != padding_idx
    nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
    nll_loss = nll_loss.squeeze(1)[non_pad_mask]
    smooth_loss = -logprobs.mean(dim=-1)[non_pad_mask]
    loss = (1.0 - smoothing) * nll_loss + smoothing * smooth_loss
    return loss


def label_smoothing_opt_1(x, target, padding_idx, smoothing):
    logprobs = torch.nn.functional.log_softmax(x, dim=-1, dtype=torch.float32)

    pad_mask = target == padding_idx
    ll_loss = logprobs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
    smooth_loss = logprobs.mean(dim=-1)
    loss = (smoothing - 1.0) * ll_loss - smoothing * smooth_loss
    loss.masked_fill_(pad_mask, 0)
    return loss


@unittest.skipIf(SKIP_TEST, f"{SKIP_TEST}")
class LabelSmoothingTest(unittest.TestCase):
    def setUp(self, seed=1234):
        super().setUp()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Set pytorch print precision
        torch.set_printoptions(precision=10)

    def gen_test_inputs(self, N, T, H, smoothing, padding_idx, dtype=torch.half):
        logits = torch.randn((N * T, H), dtype=dtype, device="cuda", requires_grad=True)
        labels = torch.randint(0, H, [N * T], device="cuda")
        for i in random.sample(range(N * T), N * T // 6):
            labels[i] = padding_idx
        half_to_float = logits.dtype == torch.half

        return logits, labels, half_to_float

    def print_max_diff_elem(self, ref, tst):
        ref, tst = ref.flatten(), tst.flatten()
        diff = (ref - tst).abs().max()
        idx = (ref - tst).abs().argmax()
        print(f"Max atol idx: {idx}, diff: {diff:.6f}, ref: {ref[idx]:.6f}, tst: {tst[idx]:.6f}")

    def _test_label_smoothing_function(self, dtype):
        # Set label smoothing configuration
        smoothing, padding_idx = 0.1, 0
        N, T, H = 128, 74, 32320
        iters = 10
        loss_func = label_smoothing.SoftmaxCrossEntropyLoss.apply

        for i in range(iters):
            logits, labels, half_to_float = self.gen_test_inputs(N, T, H, smoothing, padding_idx)

            # Run original softmax cross entropy with label smoothing
            logits.grad = None
            losses = label_smoothing_raw(logits, labels, padding_idx, smoothing)
            loss = losses.sum()
            loss.backward()

            ref_loss = loss.clone().detach()
            ref_grad = logits.grad.clone().detach()

            # Run optimized softmax cross entropy with label smoothing
            logits.grad = None
            losses = loss_func(logits, labels, smoothing, padding_idx, half_to_float)
            loss = losses.sum()
            loss.backward()

            val_loss = loss.clone().detach()
            val_grad = logits.grad.clone().detach()

            # Validate
            self.print_max_diff_elem(ref_grad, val_grad)
            torch.testing.assert_close(val_loss, ref_loss)
            torch.testing.assert_close(val_grad, ref_grad)

    def test_label_smoothing_function_fp16(self):
        self._test_label_smoothing_function(torch.half)

    def test_label_smoothing_function_bf16(self):
        self._test_label_smoothing_function(torch.bfloat16)

    def test_small_unaligned_classes(self):
        loss_func = label_smoothing.SoftmaxCrossEntropyLoss.apply
        for dtype in (torch.float32, torch.float16):
            half_to_float = dtype == torch.half
            for classes in (1, 3, 7, 10, 17, 31, 33):
                for smoothing in (0.0, 0.1):
                    logits = torch.randn(
                        (4, classes), dtype=dtype, device="cuda", requires_grad=True
                    )
                    labels = torch.randint(0, classes, (4,), device="cuda", dtype=torch.long)

                    logits.grad = None
                    ref_losses = label_smoothing_raw(logits, labels, -100, smoothing)
                    ref_losses.sum().backward()
                    ref_grad = logits.grad.clone().detach()

                    logits.grad = None
                    tst_losses = loss_func(logits, labels, smoothing, -100, half_to_float)
                    tst_losses.sum().backward()
                    tst_grad = logits.grad.clone().detach()

                    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
                    torch.testing.assert_close(
                        tst_losses.detach(), ref_losses.detach(), atol=atol, rtol=rtol
                    )
                    torch.testing.assert_close(tst_grad, ref_grad, atol=atol, rtol=rtol)

    def test_label_smoothing_perf(self):
        # Set label smoothing configuration
        smoothing, padding_idx = 0.1, 0
        N, T, H = 128, 74, 32320
        iters = 1000
        loss_func = label_smoothing.SoftmaxCrossEntropyLoss.apply
        print()

        logits, labels, half_to_float = self.gen_test_inputs(N, T, H, smoothing, padding_idx)

        # Run original softmax cross entropy with label smoothing
        torch.cuda.synchronize()
        ts = time.time()
        for i in range(iters):
            logits.grad = None
            losses = label_smoothing_raw(logits, labels, padding_idx, smoothing)
            loss = losses.sum() / N
            loss.backward()
        torch.cuda.synchronize()
        print(
            f"Raw time {time.time() - ts:.2f} s elapsed for {iters} iterations, norm {logits.grad.norm():.4f}"
        )

        # Run optimized softmax cross entropy with label smoothing
        torch.cuda.synchronize()
        ts = time.time()
        for i in range(iters):
            logits.grad = None
            losses = loss_func(logits, labels, smoothing, padding_idx, half_to_float)
            loss = losses.sum() / N
            loss.backward()
        torch.cuda.synchronize()
        print(
            f"Opt time {time.time() - ts:.2f} s elapsed for {iters} iterations, norm {logits.grad.norm():.4f}"
        )


if __name__ == "__main__":
    unittest.main()
