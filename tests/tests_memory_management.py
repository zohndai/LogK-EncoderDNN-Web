"""Tests for two-phase, streaming Excel similarity (no training memmap)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predict_logk import cosine_topk, cosine_topk_from_excel_streaming  # noqa: E402


def main():
    with tempfile.TemporaryDirectory(prefix="logk_streaming_similarity_") as tmp:
        tmp = Path(tmp)
        rng = np.random.default_rng(321)
        train_matrix = rng.normal(size=(53, 17)).astype(np.float32)
        query_matrix = rng.normal(size=(11, 17)).astype(np.float32)
        train_df = pd.DataFrame({
            "sample_id": ["train_{}".format(i) for i in range(len(train_matrix))],
            "src": ["C C . [O]" for _ in range(len(train_matrix))],
            "embedding": [str(row.tolist()) for row in train_matrix],
        })
        xlsx = tmp / "train_fold.xlsx"
        train_df.to_excel(xlsx, index=False)

        query_path = tmp / "query_embeddings.npy"
        query_writer = np.lib.format.open_memmap(
            str(query_path), mode="w+", dtype=np.float32, shape=query_matrix.shape
        )
        query_writer[:] = query_matrix
        query_writer.flush()
        mmap_handle = getattr(query_writer, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
        del query_writer

        query_map = np.load(str(query_path), mmap_mode="r")
        indices, scores, neighbor_meta, n_train, dim = cosine_topk_from_excel_streaming(
            query_map, xlsx, top_k=4, chunk_size=7, query_batch_size=3
        )
        assert n_train == len(train_matrix)
        assert dim == train_matrix.shape[1]
        for q_idx in range(len(query_matrix)):
            expected_idx, expected_scores = cosine_topk(query_matrix[q_idx], train_matrix, top_k=4)
            np.testing.assert_array_equal(indices[q_idx], expected_idx)
            np.testing.assert_allclose(scores[q_idx], expected_scores, rtol=1e-6, atol=1e-6)
            assert [x["sample_id"] for x in neighbor_meta[q_idx]] == [
                "train_{}".format(i) for i in expected_idx
            ]
        mmap_handle = getattr(query_map, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
        del query_map

    print("streaming Excel similarity matches brute-force cosine Top-4")


if __name__ == "__main__":
    main()
