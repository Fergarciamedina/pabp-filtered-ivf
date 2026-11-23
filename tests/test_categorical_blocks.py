"""Verify category presence, predicate reuse, and the few-results edge case."""
import unittest

import faiss
import numpy as np

from pabp.categorical_blocks import build_categorical_blocks, category_lookup, search_categorical
from pabp.search import bitmap_selector, build_ivf, exact_prefilter, faiss_bitmap, ivf_postfilter, list_ids


class CategoricalBlocksTest(unittest.TestCase):
    def test_presence_bits_and_partial_block(self):
        lists = [np.array([0, 1, 2]), np.array([], dtype=np.int64)]
        categories = np.array([0, 63, 1], dtype=np.uint8)
        blocks = build_categorical_blocks(lists, categories, 2)
        self.assertEqual(blocks.presence[0].tolist(), [1 | (1 << 63), 2])
        self.assertEqual(blocks.summary_bytes, 16)

    def test_reuses_summaries_for_four_predicates_and_matches_faiss(self):
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(4)
        base = rng.normal(size=(256, 8)).astype(np.float32)
        query = rng.normal(size=8).astype(np.float32)
        categories = np.zeros(len(base), dtype=np.uint8)
        categories[0:3] = 63
        categories[4:64] = 1
        index = build_ivf(base, 4, 'l2')
        lists = list_ids(index)
        blocks = build_categorical_blocks(lists, categories, 8)
        saved = [x.copy() for x in blocks.presence]
        for allowed in (0, 1 << 63, 2, 2 | (1 << 63)):
            labels = category_lookup(allowed)[categories]
            truth = exact_prefilter(base, query, np.flatnonzero(labels), 10, 'l2')
            bitmap, selector = bitmap_selector(labels)
            result = search_categorical(index, base, query, categories, blocks, allowed, 10, 4, 'l2')
            self.assertEqual(result.ids, truth.ids)
            flat = faiss.IndexFlatL2(base.shape[1])
            flat.add(base)
            _, candidates = flat.search(query[None], 20)
            expected_postfilter = [int(i) for i in candidates[0] if labels[i]][:10]
            self.assertEqual(ivf_postfilter(index, query, labels, 10, 20, 4).ids, expected_postfilter)
            self.assertEqual(set(result.ids), set(faiss_bitmap(index, query, selector, 10, 4).ids))
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(saved, blocks.presence)))


if __name__ == '__main__':
    unittest.main()
