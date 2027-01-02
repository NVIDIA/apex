import unittest
from unittest import mock

import torch

from apex.contrib.sparsity import ASP, sparse_masklib
from apex.contrib.sparsity.sparse_masklib import compute_valid_2d_patterns, create_mask


class TestM4N2Best2d(unittest.TestCase):
    def setUp(self):
        sparse_masklib.valid_m4n2_2d_patterns = None

    def test_valid_patterns(self):
        patterns = compute_valid_2d_patterns(4, 2)

        # There are 90 binary 4x4 matrices with two ones in every row and column.
        self.assertEqual(patterns.shape, (90, 4, 4))
        self.assertEqual(torch.unique(patterns, dim=0).shape[0], 90)
        self.assertTrue(((patterns == 0) | (patterns == 1)).all())
        self.assertTrue((patterns.sum(dim=1) == 2).all())
        self.assertTrue((patterns.sum(dim=2) == 2).all())

    def test_reshape_2d(self):
        matrix = torch.arange(8 * 12).view(8, 12)

        blocks = sparse_masklib.reshape_2d(matrix, 4, 4)

        self.assertEqual(blocks.shape, (2, 3, 16))
        self.assertTrue(torch.equal(blocks[1, 2].view(4, 4), matrix[4:8, 8:12]))
        restored = sparse_masklib.reshape_2d_inv(blocks.view(2, 3, 4, 4))
        self.assertTrue(torch.equal(restored, matrix))

    @unittest.skipUnless(torch.cuda.is_available(), "the 2d best search runs on CUDA")
    def test_mask_keeps_the_best_pattern_of_each_block(self):
        torch.manual_seed(0)
        weight = torch.randn(16, 32, device="cuda")

        mask = create_mask(weight, "m4n2_2d_best")

        self.assertEqual(mask.shape, weight.shape)
        self.assertEqual(mask.dtype, weight.dtype)
        patterns = compute_valid_2d_patterns(4, 2).cuda()
        for row in range(0, 16, 4):
            for col in range(0, 32, 4):
                block = weight[row : row + 4, col : col + 4].abs()
                kept = mask[row : row + 4, col : col + 4]
                self.assertTrue((kept.sum(dim=0) == 2).all())
                self.assertTrue((kept.sum(dim=1) == 2).all())
                best = (block * patterns).sum(dim=(1, 2)).max()
                torch.testing.assert_close((block * kept).sum(), best)

    @unittest.skipUnless(torch.cuda.is_available(), "the 2d best search runs on CUDA")
    def test_incomplete_blocks_stay_dense(self):
        torch.manual_seed(0)
        weight = torch.randn(10, 18, device="cuda", dtype=torch.bfloat16)

        mask = create_mask(weight, "m4n2_2d_best")

        self.assertEqual(mask.dtype, weight.dtype)
        self.assertTrue((mask[8:] == 1).all())
        self.assertTrue((mask[:, 16:] == 1).all())
        self.assertTrue(torch.equal(mask[:8, :16], create_mask(weight[:8, :16], "m4n2_2d_best")))
        # Without a single complete block, the whole matrix stays dense.
        for size in ((2, 16), (16, 2)):
            self.assertTrue((create_mask(weight.new_ones(size), "m4n2_2d_best") == 1).all())

    def test_asp_skips_layers_with_incomplete_blocks(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
            with self.subTest(dtype=dtype):
                model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Linear(32, 10))
                state = {"_ASP__model": None, "_ASP__sparse_parameters": []}
                with mock.patch.multiple(ASP, **state):
                    ASP.init_model_for_pruning(
                        model.to(dtype),
                        "m4n2_2d_best",
                        verbosity=0,
                        whitelist=[torch.nn.Linear],
                        allow_permutation=False,
                    )
                    names = [name for name, *_ in ASP._ASP__sparse_parameters]
                self.assertEqual(names, ["0"])


if __name__ == "__main__":
    unittest.main()
