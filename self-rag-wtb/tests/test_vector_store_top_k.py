# ruff: noqa: E402 -- the child package path is installed below.

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SELF_WTB_ROOT = Path(__file__).resolve().parents[1]
if str(SELF_WTB_ROOT) not in sys.path:
    sys.path.insert(0, str(SELF_WTB_ROOT))

from selfrag.store.vector_store import VectorStore


class TestVectorStoreTopKBoundary(unittest.TestCase):
    def test_top_k_equal_to_collection_size_returns_every_ranked_item(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStore(store_dir=directory)
            store.upsert(
                ["near", "far"],
                np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            )

            results = store.search(np.asarray([1.0, 0.0]), top_k=2)

        self.assertEqual([item_id for item_id, _ in results], ["near", "far"])

    def test_zero_top_k_is_an_explicit_empty_query(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStore(store_dir=directory)
            store.upsert(["item"], np.asarray([[1.0, 0.0]], dtype=np.float32))

            results = store.search(np.asarray([1.0, 0.0]), top_k=0)

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
