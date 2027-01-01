import os
import tempfile
import unittest
from unittest import mock

import torch

from apex.contrib.sparsity.permutation_search_kernels import (
    accelerated_search_for_good_permutation,
    sum_after_2_to_4,
)
from apex.contrib.sparsity.permutation_search_kernels.channel_swap import Channel_Swap


class TestPermutationSearch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.matrix = torch.randn(32, 16)

        # The exhaustive search caches its candidate permutations on disk.
        cache_dir = tempfile.TemporaryDirectory()
        self.addCleanup(cache_dir.cleanup)
        env = mock.patch.dict(os.environ, {"APEX_ASP_CACHE_DIR": cache_dir.name})
        env.start()
        self.addCleanup(env.stop)

    def check(self, permutation):
        matrix = self.matrix.numpy()

        self.assertEqual(sorted(permutation), list(range(16)))
        self.assertGreater(sum_after_2_to_4(matrix[:, permutation]), sum_after_2_to_4(matrix))

    def test_exhaustive(self):
        options = {"strategy": "exhaustive", "stripe_group_size": 8, "escape_attempts": 10}

        self.check(accelerated_search_for_good_permutation(self.matrix, options))

    def test_progressive_channel_swap(self):
        options = {"strategy": "progressive channel swap", "progressive_search_time_limit": 0.5}

        self.check(accelerated_search_for_good_permutation(self.matrix, options))

    def test_channel_swap(self):
        _, _, permutation = Channel_Swap(self.matrix.numpy().copy())

        self.check(permutation)


if __name__ == "__main__":
    unittest.main()
