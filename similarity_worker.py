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
