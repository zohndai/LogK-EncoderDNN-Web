"""Isolated, PyTorch-free cosine-similarity worker for Windows compatibility.

This process deliberately imports only NumPy and openpyxl. Keeping MKL/BLAS
out of the PyTorch prediction process avoids duplicate libiomp5md.dll loading
(OMP Error #15) on some Windows environments.
"""
import argparse
import ast
import json
import re
import gc
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


def parse_embedding(value):
    if value is None:
        raise ValueError("Empty embedding cell")
    if isinstance(value, (int, float, np.number)):
        raise ValueError("Embedding cell is scalar, not a vector")
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Empty embedding cell")
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, (list, tuple)):
            vector = np.asarray(parsed, dtype=np.float32).reshape(-1)
        else:
            pattern = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
            numbers = re.findall(pattern, raw)
            if not numbers:
                raise ValueError("Could not parse embedding cell: {!r}".format(raw[:120]))
            vector = np.asarray([float(item) for item in numbers], dtype=np.float32)
    elif isinstance(value, (list, tuple, np.ndarray)):
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    else:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Embedding must be a non-empty 1D vector")
    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains NaN or infinite values")
    return vector


def open_training_sheet(path):
    """Open an XLSX workbook by file handle, not by its cache filename.

    huggingface_hub stores downloaded files under extensionless blob hashes
    (for example ``.../blobs/<sha256>``). openpyxl rejects such path strings
    because it validates the filename suffix, even when the bytes are a valid
    XLSX archive. Passing an already-open binary handle bypasses only that
    suffix check while retaining read_only streaming and low memory use.
    Keep the handle alive until workbook.close().
    """
    file_handle = open(str(path), "rb")
    try:
        workbook = load_workbook(file_handle, read_only=True, data_only=True)
        if not workbook.worksheets:
            workbook.close()
            raise ValueError("No worksheets found in {}".format(path))
        worksheet = workbook.worksheets[0]
        rows = worksheet.iter_rows(values_only=True)
        try:
            headers = next(rows)
        except StopIteration:
            workbook.close()
            raise ValueError("Training workbook is empty: {}".format(path))
        headers = [str(value).strip() if value is not None else "" for value in headers]
        return workbook, rows, headers, file_handle
    except Exception:
        file_handle.close()
        raise


def compute_topk(query_path, train_xlsx, result_path, metadata_path,
                 embedding_col="embedding", top_k=4, chunk_size=512,
                 query_batch_size=8):
    query = np.load(str(query_path), mmap_mode="r")
    if query.ndim != 2 or query.shape[0] == 0 or query.shape[1] == 0:
        raise ValueError("Query embedding file must contain a non-empty 2D matrix")
    n_queries, embedding_dim = query.shape
    top_k = int(top_k)
    chunk_size = int(chunk_size)
    query_batch_size = int(query_batch_size)
    if top_k < 1 or chunk_size < 1 or query_batch_size < 1:
        raise ValueError("top_k, chunk_size and query_batch_size must be >= 1")

    query_norms = np.empty(n_queries, dtype=np.float32)
    for start in range(0, n_queries, query_batch_size):
        end = min(start + query_batch_size, n_queries)
        q = np.asarray(query[start:end], dtype=np.float32)
        query_norms[start:end] = np.sqrt(np.sum(q * q, axis=1))
        del q
    if np.any(query_norms <= 0) or not np.isfinite(query_norms).all():
        raise ValueError("Query embeddings contain zero or invalid norms")

    best_scores = np.full((n_queries, top_k), -np.inf, dtype=np.float32)
    best_indices = np.full((n_queries, top_k), -1, dtype=np.int64)
    best_metadata = [[None] * top_k for _ in range(n_queries)]
    chunk_matrix = np.empty((chunk_size, embedding_dim), dtype=np.float32)
    chunk_metadata = []
    chunk_count = 0
    chunk_start = 0
    n_train = 0

    workbook, rows, headers, workbook_handle = open_training_sheet(train_xlsx)
    try:
        if embedding_col not in headers:
            raise KeyError("{} is missing column {!r}".format(train_xlsx, embedding_col))
        emb_idx = headers.index(embedding_col)
        id_idx = headers.index("sample_id") if "sample_id" in headers else None
        src_idx = headers.index("src") if "src" in headers else None

        def process_chunk(count, global_start):
            if count <= 0:
                return
            train_chunk = chunk_matrix[:count]
            train_norms = np.sqrt(np.sum(train_chunk * train_chunk, axis=1))
            if np.any(train_norms <= 0) or not np.isfinite(train_norms).all():
                raise ValueError("Training embedding contains zero/invalid norm at rows {}:{}".format(
                    global_start, global_start + count))
            local_k = min(top_k, count)
            for q_start in range(0, n_queries, query_batch_size):
                q_end = min(q_start + query_batch_size, n_queries)
                q_batch = np.asarray(query[q_start:q_end], dtype=np.float32)
                # BLAS/MKL is safe here because this worker is a fresh process
                # that has not imported PyTorch or another OpenMP runtime.
                similarities = q_batch.dot(train_chunk.T)
                similarities /= query_norms[q_start:q_end, None]
                similarities /= train_norms[None, :]

                for local_q in range(q_end - q_start):
                    global_q = q_start + local_q
                    sim_row = similarities[local_q]
                    local_positions = np.argpartition(-sim_row, local_k - 1)[:local_k]
                    candidate_scores = np.concatenate((
                        best_scores[global_q], sim_row[local_positions]))
                    candidate_indices = np.concatenate((
                        best_indices[global_q],
                        local_positions.astype(np.int64, copy=False) + global_start))
                    candidate_meta = list(best_metadata[global_q])
                    for pos in local_positions:
                        meta = chunk_metadata[int(pos)]
                        candidate_meta.append(meta)
                    valid = candidate_indices >= 0
                    candidate_scores = candidate_scores[valid]
                    candidate_indices = candidate_indices[valid]
                    # Metadata entries are kept in the same order as candidates.
                    candidate_meta = [m for m, keep in zip(candidate_meta, valid) if keep]
                    keep_k = min(top_k, candidate_scores.size)
                    selected = np.argpartition(-candidate_scores, keep_k - 1)[:keep_k]
                    selected = selected[np.argsort(-candidate_scores[selected])]
                    best_scores[global_q].fill(-np.inf)
                    best_indices[global_q].fill(-1)
                    best_scores[global_q, :keep_k] = candidate_scores[selected]
                    best_indices[global_q, :keep_k] = candidate_indices[selected]
                    best_metadata[global_q] = [candidate_meta[int(i)] for i in selected]
                    del sim_row, local_positions, candidate_scores, candidate_indices
                    del candidate_meta, valid, selected
                del q_batch, similarities
            del train_norms

        for excel_row, row in enumerate(rows, start=2):
            if row is None or all(value is None for value in row):
                continue
            vector = parse_embedding(row[emb_idx] if emb_idx < len(row) else None)
            if vector.size != embedding_dim:
                raise ValueError("Embedding dimension mismatch at Excel row {}: {} != {}".format(
                    excel_row, vector.size, embedding_dim))
            chunk_matrix[chunk_count] = vector
            sample_id = row[id_idx] if id_idx is not None and id_idx < len(row) else None
            src = row[src_idx] if src_idx is not None and src_idx < len(row) else None
            chunk_metadata.append({
                "sample_id": str(sample_id) if sample_id is not None else "train_row_{}".format(n_train + 1),
                "src": str(src) if src is not None else None,
            })
            chunk_count += 1
            n_train += 1
            del vector
            if chunk_count == chunk_size:
                process_chunk(chunk_count, chunk_start)
                chunk_start += chunk_count
                chunk_count = 0
                chunk_metadata = []
                gc.collect()
        if chunk_count:
            process_chunk(chunk_count, chunk_start)
        if n_train < top_k:
            raise ValueError("{} has {} valid embeddings; Top-{} requires at least {}".format(
                train_xlsx, n_train, top_k, top_k))
    finally:
        workbook.close()
        workbook_handle.close()
        del chunk_matrix, chunk_metadata
        gc.collect()

    with open(str(result_path), "wb") as stream:
        np.savez(stream, indices=best_indices, scores=best_scores,
                 n_train=np.asarray(n_train), embedding_dim=np.asarray(embedding_dim),
                 torch_imported=np.asarray("torch" in sys.modules))
    with open(str(metadata_path), "w", encoding="utf-8") as stream:
        json.dump(best_metadata, stream, ensure_ascii=False)

    # Explicitly close the disk-backed query array before the caller deletes it.
    mmap_handle = getattr(query, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()
    del query, query_norms, best_scores, best_indices, best_metadata
    gc.collect()
    print("[Similarity worker] scanned {} training embeddings; torch imported: False".format(n_train))


def main():
    parser = argparse.ArgumentParser(description="PyTorch-free Excel cosine similarity worker")
    parser.add_argument("--query-path", required=True)
    parser.add_argument("--train-xlsx", required=True)
    parser.add_argument("--result-path", required=True)
    parser.add_argument("--metadata-path", required=True)
    parser.add_argument("--embedding-col", default="embedding")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--query-batch-size", type=int, default=8)
    args = parser.parse_args()
    compute_topk(
        args.query_path, args.train_xlsx, args.result_path, args.metadata_path,
        embedding_col=args.embedding_col, top_k=args.top_k,
        chunk_size=args.chunk_size, query_batch_size=args.query_batch_size)


if __name__ == "__main__":
    main()
