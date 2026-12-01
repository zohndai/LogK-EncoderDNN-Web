"""Nine-fold ensemble prediction for the legacy Encoder-DNN log-k model.

Input rows require a whitespace-tokenized `src` string and raw numeric `ph`.
Each fold is loaded from models/fold-1 ... models/fold-9 (fold1 is also accepted).
"""

import argparse
import ast
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

from openpyxl import load_workbook

import numpy as np
import pandas as pd
import torch


from ig_visualization import atom_level_ig, draw_atom_ig, pollutant_tokens_and_smiles
from logk_model import LogKFoldModel, _load_torch_checkpoint


DEFAULT_N_FOLDS = 9
DEFAULT_TOP_K = 4
DEFAULT_AD_THRESHOLD = 0.937
DEFAULT_AD_THRESHOLD_RULE = "mean_top4"
DEFAULT_CHECKPOINT_GLOB = "dnn*-best_*.pt"
DEFAULT_TRAIN_EMBEDDING_GLOB = "train*.xlsx"


def _is_missing_scalar(value):
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return not np.isfinite(value)
    return False


def parse_embedding(value):
    """Parse list/array/tensor-like values stored in an Excel embedding cell."""
    if _is_missing_scalar(value):
        raise ValueError("Empty embedding cell")
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy().reshape(-1)
    elif isinstance(value, np.ndarray):
        arr = value.astype(np.float64, copy=False).reshape(-1)
    elif isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Empty embedding string")
        parsed = None
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, (list, tuple)):
            arr = np.asarray(parsed, dtype=np.float64).reshape(-1)
        else:
            # Handles strings such as '[0.1 0.2]', 'tensor([..])', and 'array([..])'.
            number_pattern = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
            numbers = re.findall(number_pattern, raw)
            if not numbers:
                raise ValueError("Could not parse embedding cell: {!r}".format(raw[:120]))
            arr = np.asarray([float(x) for x in numbers], dtype=np.float64)
    else:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)

    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Embedding must be a non-empty 1D vector")
    if not np.isfinite(arr).all():
        raise ValueError("Embedding contains NaN or infinite values")
    return arr.astype(np.float32, copy=False)



def _open_training_sheet(xlsx_path):
    """Open the first worksheet in streaming/read-only mode."""
    workbook = load_workbook(str(xlsx_path), read_only=True, data_only=True)
    if not workbook.worksheets:
        workbook.close()
        raise ValueError("No worksheets found in {}".format(xlsx_path))
    worksheet = workbook.worksheets[0]
    rows = worksheet.iter_rows(values_only=True)
    try:
        headers = next(rows)
    except StopIteration:
        workbook.close()
        raise ValueError("Training workbook is empty: {}".format(xlsx_path))
    headers = [str(value).strip() if value is not None else "" for value in headers]
    return workbook, rows, headers




def cosine_topk_from_excel_streaming(query_memmap, xlsx_path, embedding_col="embedding",
                                     top_k=DEFAULT_TOP_K, chunk_size=512,
                                     query_batch_size=8):
    """Run Excel similarity in an isolated process that never imports PyTorch.

    The prediction process has already imported PyTorch, which may initialize
    Intel OpenMP. On Windows, calling NumPy/MKL BLAS in that same process can
    attempt to initialize a second libiomp5md.dll and raise OMP Error #15.
    A fresh Python subprocess isolates the BLAS/OpenMP runtime from PyTorch.
    """
    if int(chunk_size) < 1 or int(query_batch_size) < 1:
        raise ValueError("chunk_size and query_batch_size must be >= 1")
    temporary_query_dir = None
    if isinstance(query_memmap, (str, Path)):
        # Preferred path: pass the on-disk .npy filename directly so the
        # PyTorch parent process does not open a second memmap handle.
        query_path = Path(query_memmap)
    else:
        if getattr(query_memmap, "ndim", None) != 2:
            raise ValueError("query_memmap must be a 2D array or a .npy path")
        query_path = getattr(query_memmap, "filename", None)
        if query_path is None:
            temporary_query_dir = tempfile.mkdtemp(prefix="logk_query_for_similarity_")
            query_path = Path(temporary_query_dir) / "query_embeddings.npy"
            np.save(str(query_path), np.asarray(query_memmap, dtype=np.float32))
    query_path = Path(query_path).resolve()
    xlsx_path = Path(xlsx_path).resolve()
    worker_path = Path(__file__).resolve().with_name("similarity_worker.py")
    if not worker_path.is_file():
        raise FileNotFoundError("Similarity worker not found: {}".format(worker_path))
    if not xlsx_path.is_file():
        raise FileNotFoundError("Training embedding workbook not found: {}".format(xlsx_path))

    temporary_output_dir = tempfile.mkdtemp(prefix="logk_similarity_worker_")
    result_path = Path(temporary_output_dir) / "similarity_result.npz"
    metadata_path = Path(temporary_output_dir) / "neighbor_metadata.json"

    # The child process imports NumPy + openpyxl only; it does not import
    # torch, torchtext, RDKit, pandas, or this prediction module.
    child_env = os.environ.copy()
    child_env.pop("KMP_DUPLICATE_LIB_OK", None)  # do not use Intel's unsafe workaround
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["OMP_DYNAMIC"] = "FALSE"

    command = [
        sys.executable, str(worker_path),
        "--query-path", str(query_path),
        "--train-xlsx", str(xlsx_path),
        "--result-path", str(result_path),
        "--metadata-path", str(metadata_path),
        "--embedding-col", str(embedding_col),
        "--top-k", str(int(top_k)),
        "--chunk-size", str(int(chunk_size)),
        "--query-batch-size", str(int(query_batch_size)),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(worker_path.parent),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=False,
        )
        if completed.returncode != 0:
            stdout_text = (completed.stdout or "").strip()
            stderr_text = (completed.stderr or "").strip()
            details = stderr_text or stdout_text or "No stdout/stderr was returned by the similarity worker."
            # Keep the web error useful without rendering an unbounded traceback.
            if len(details) > 6000:
                details = details[-6000:]
            raise RuntimeError(
                "Similarity worker failed with exit code {}. Details:\n{}".format(
                    completed.returncode, details
                )
            )
        if completed.stdout:
            print(completed.stdout.strip())
        with np.load(str(result_path), allow_pickle=False) as result:
            best_indices = result["indices"].copy()
            best_scores = result["scores"].copy()
            n_train = int(result["n_train"])
            embedding_dim = int(result["embedding_dim"])
            worker_imported_torch = bool(result["torch_imported"])
        if worker_imported_torch:
            raise RuntimeError("Similarity subprocess unexpectedly imported PyTorch; OpenMP isolation failed")
        import json as _json
        with metadata_path.open("r", encoding="utf-8") as stream:
            neighbor_metadata = _json.load(stream)
        return best_indices, best_scores, neighbor_metadata, n_train, embedding_dim
    finally:
        shutil.rmtree(temporary_output_dir, ignore_errors=True)
        if temporary_query_dir is not None:
            shutil.rmtree(temporary_query_dir, ignore_errors=True)
        gc.collect()


def _close_memmap(array):
    if array is not None:
        try:
            array.flush()
        except Exception:
            pass
        try:
            mmap_handle = getattr(array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
        except Exception:
            pass


def _neighbor_metadata_to_record(neighbor_metadata):
    result = {}
    for rank, row in enumerate(neighbor_metadata, start=1):
        result["top4_neighbor_{}_id".format(rank)] = row.get("sample_id")
        if row.get("src") is not None:
            result["top4_neighbor_{}_src".format(rank)] = row.get("src")
    return result


def _release_fold_resources(model=None):
    """Release fold-owned CPU/GPU model resources before similarity or next fold."""
    if model is not None:
        # Drop all references to the module and its device-resident parameters.
        try:
            model.model = None
        except Exception:
            pass
        try:
            model.encoder = None
            model.src_embeddings = None
            model.src_vocab = None
            model.fields = None
        except Exception:
            pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def cosine_topk(query_embedding, train_matrix, top_k=DEFAULT_TOP_K):
    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    matrix = np.asarray(train_matrix, dtype=np.float32)
    if matrix.ndim != 2 or query.size != matrix.shape[1]:
        raise ValueError(
            "Embedding dimension mismatch: query {}, training matrix {}".format(
                query.shape, matrix.shape
            )
        )
    qnorm = float(np.linalg.norm(query))
    norms = np.linalg.norm(matrix, axis=1)
    if qnorm == 0 or np.any(norms == 0):
        raise ValueError("Zero-norm embedding encountered in cosine similarity")
    similarities = np.sum(matrix * query[None, :], axis=1) / (norms * qnorm)
    k = min(int(top_k), len(similarities))
    indices = np.argpartition(-similarities, k - 1)[:k]
    indices = indices[np.argsort(-similarities[indices])]
    return indices, similarities[indices]


def similarity_score_pass(top4, threshold=DEFAULT_AD_THRESHOLD, rule=DEFAULT_AD_THRESHOLD_RULE):
    values = np.asarray(top4, dtype=float).reshape(-1)
    if values.size == 0:
        return float("nan"), False
    if rule == "mean_top4":
        score = float(values.mean())
    elif rule == "min_top4":
        score = float(values.min())
    elif rule == "top1":
        score = float(values.max())
    else:
        raise ValueError("Unknown AD threshold rule: {}".format(rule))
    return score, bool(score >= float(threshold))


def read_input_table(input_path):
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError("Input file not found: {}".format(input_path))
    suffix = input_path.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(input_path)
    elif suffix == ".csv":
        df = pd.read_csv(input_path)
    else:
        raise ValueError("Input must be .xlsx, .xls or .csv")
    required = {"src", "ph"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError("Input table is missing required columns: {}".format(sorted(missing)))
    if df.empty:
        raise ValueError("Input table contains no prediction samples")

    df = df.copy().reset_index(drop=True)
    if "sample_id" not in df.columns:
        df.insert(0, "sample_id", ["sample_{:05d}".format(i + 1) for i in range(len(df))])
    else:
        df["sample_id"] = df["sample_id"].astype(str)
        duplicated = df["sample_id"].duplicated(keep=False)
        if duplicated.any():
            warnings.warn("Duplicate sample_id values found; row indices will be appended to make IDs unique")
            df.loc[duplicated, "sample_id"] = [
                "{}_row{}".format(value, idx + 1)
                for idx, value in zip(df.index[duplicated], df.loc[duplicated, "sample_id"])
            ]
    df["src"] = df["src"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df["ph"] = pd.to_numeric(df["ph"], errors="raise")
    if df["src"].str.len().eq(0).any():
        raise ValueError("Input contains empty src values")
    return df


def read_fold_ph_scale(ph_values_path, fold):
    df = pd.read_csv(ph_values_path)
    required = {"ph_mean", "ph_std"}
    if not required.issubset(df.columns):
        raise KeyError("{} must contain ph_mean and ph_std columns".format(ph_values_path))
    if "fold" in df.columns:
        matches = df.loc[pd.to_numeric(df["fold"], errors="coerce") == int(fold)]
        if len(matches) != 1:
            raise ValueError("Expected one pH scaling row for fold {}, found {}".format(fold, len(matches)))
        row = matches.iloc[0]
    else:
        if len(df) == DEFAULT_N_FOLDS:
            # The supplied ph_values.csv contains nine rows, one per fold, in fold 1..9 order.
            row = df.iloc[int(fold) - 1]
        elif len(df) == DEFAULT_N_FOLDS + 1:
            # Support legacy files whose row 0 is a placeholder and rows 1..9 are folds.
            row = df.iloc[int(fold)]
        else:
            raise ValueError(
                "Cannot map fold {} to {} rows in {}. Add an explicit 'fold' column.".format(
                    fold, len(df), ph_values_path
                )
            )
    mean = float(row["ph_mean"])
    std = float(row["ph_std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std < 0:
        raise ValueError("Invalid pH scaling values for fold {}".format(fold))
    return mean, std


def resolve_fold_dir(models_dir, fold):
    root = Path(models_dir)
    candidates = [
        root / "fold-{}".format(fold),
        root / "fold{}".format(fold),
        root / "fold_{}".format(fold),
        root / "fold-{:02d}".format(fold),
        root / "fold_{:02d}".format(fold),
    ]
    existing = [p for p in candidates if p.is_dir()]
    if not existing:
        raise FileNotFoundError(
            "Fold {} directory not found. Tried: {}".format(
                fold, [str(p) for p in candidates]
            )
        )
    if len(existing) > 1:
        usable = []
        for folder in existing:
            has_ckpt = bool(list(folder.glob(DEFAULT_CHECKPOINT_GLOB)))
            has_train = bool(list(folder.glob(DEFAULT_TRAIN_EMBEDDING_GLOB)))
            if has_ckpt and has_train:
                usable.append(folder)
        if len(usable) == 1:
            return usable[0]
        raise RuntimeError("Multiple candidate directories for fold {}: {}".format(fold, existing))
    return existing[0]


def resolve_checkpoint(fold_dir, checkpoint_glob=DEFAULT_CHECKPOINT_GLOB):
    candidates = sorted(Path(fold_dir).glob(checkpoint_glob))
    if not candidates:
        # A slightly broader fallback for naming variations.
        candidates = sorted(Path(fold_dir).glob("dnn*best*.pt"))
    if not candidates:
        raise FileNotFoundError("No best DNN checkpoint found in {}".format(fold_dir))
    if len(candidates) == 1:
        return candidates[0]

    log_path = Path(fold_dir) / "log.csv"
    if log_path.is_file():
        log_df = pd.read_csv(log_path)
        if {"step", "val_rmse"}.issubset(log_df.columns):
            valid = log_df.dropna(subset=["val_rmse"])
            if not valid.empty:
                best_step = int(valid.loc[valid["val_rmse"].idxmin(), "step"])
                matched = [p for p in candidates if re.search(r"best[_-]{}(?:\.pt)?$".format(best_step), p.name)]
                if len(matched) == 1:
                    return matched[0]
    raise RuntimeError(
        "Multiple best checkpoints found in {} and no unambiguous log.csv selection: {}".format(
            fold_dir, [p.name for p in candidates]
        )
    )


def resolve_training_xlsx(fold_dir, train_glob=DEFAULT_TRAIN_EMBEDDING_GLOB):
    candidates = sorted(Path(fold_dir).glob(train_glob))
    if not candidates:
        raise FileNotFoundError("No training embedding workbook matching {!r} in {}".format(train_glob, fold_dir))
    if len(candidates) > 1:
        raise RuntimeError(
            "Multiple training workbooks found in {}: {}. Set TRAIN_EMBEDDING_GLOB more specifically.".format(
                fold_dir, [p.name for p in candidates]
            )
        )
    return candidates[0]


def _safe_name(value):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return name or "sample"



def run_prediction(
    input_path,
    models_dir="models",
    output_dir="prediction_output",
    n_folds=DEFAULT_N_FOLDS,
    use_ema=True,
    device="auto",
    top_k=DEFAULT_TOP_K,
    ad_threshold=DEFAULT_AD_THRESHOLD,
    ad_threshold_rule=DEFAULT_AD_THRESHOLD_RULE,
    calculate_ig=False,
    ig_steps=100,
    embedding_col="embedding",
    checkpoint_glob=DEFAULT_CHECKPOINT_GLOB,
    train_embedding_glob=DEFAULT_TRAIN_EMBEDDING_GLOB,
    dnn_dropout=0.2,
    similarity_chunk_size=512,
    similarity_query_batch_size=8,
    fold_asset_resolver=None,
):
    """Run nine-fold inference in two strictly separated phases per fold.

    Phase A: load the fold model, predict every query, and write predictions,
    query embeddings and optional atom IG arrays to disk. No train*.xlsx file
    is opened in this phase.

    Phase B: after the model has been unloaded, launch a fresh Python subprocess
    that imports NumPy + openpyxl only, streams the fold train*.xlsx, and computes
    exact Top-k cosine similarities. PyTorch is not imported in that process,
    avoiding duplicate Intel OpenMP runtime initialization on Windows.
    """
    if int(n_folds) != DEFAULT_N_FOLDS:
        raise ValueError("This workflow is configured for the nine supplied fold models; n_folds must be 9")
    if top_k != DEFAULT_TOP_K:
        warnings.warn("The requested top_k differs from 4; output fields will follow this value")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    input_df = read_input_table(input_path)
    models_dir = Path(models_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Prevent stale attribution files from a previous run being mistaken for
    # outputs of the current run when IG is disabled or enabled selectively.
    stale_ig_dir = output_dir / "ig_plots"
    if stale_ig_dir.exists():
        shutil.rmtree(str(stale_ig_dir), ignore_errors=True)
    stale_ig_csv = output_dir / "atom_ig_values.csv"
    if stale_ig_csv.exists():
        try:
            stale_ig_csv.unlink()
        except OSError:
            pass
    ph_values_path = models_dir / "ph_values.csv"
    if not ph_values_path.is_file():
        raise FileNotFoundError("Fold-specific pH scaling file not found: {}".format(ph_values_path))

    source_tokens = {}
    pollutant_info = {}
    for row_idx, row in input_df.iterrows():
        tokens = row["src"].split()
        pollutant_tokens, pollutant_smiles, dot_idx = pollutant_tokens_and_smiles(tokens)
        source_tokens[row_idx] = tokens
        pollutant_info[row_idx] = {
            "tokens": pollutant_tokens,
            "smiles": pollutant_smiles,
            "dot_idx": dot_idx,
        }

    fold_results = {idx: {} for idx in input_df.index}
    fold_artifacts = []
    atom_symbols_by_row = {}
    ig_cache_root = None
    if calculate_ig:
        ig_cache_root = Path(tempfile.mkdtemp(prefix=".ig_cache_", dir=str(output_dir)))

    try:
        for fold in range(1, n_folds + 1):
            model = None
            query_writer = None
            query_memmap = None
            fold_tmp_dir = Path(tempfile.mkdtemp(prefix=".fold{}_".format(fold), dir=str(output_dir)))
            query_embedding_path = fold_tmp_dir / "query_embeddings.npy"
            try:
                if fold_asset_resolver is None:
                    fold_dir = resolve_fold_dir(models_dir, fold)
                    checkpoint_path = resolve_checkpoint(fold_dir, checkpoint_glob=checkpoint_glob)
                    train_xlsx = resolve_training_xlsx(fold_dir, train_glob=train_embedding_glob)
                    checkpoint_source = str(checkpoint_path)
                    train_embedding_source = str(train_xlsx)
                else:
                    # Remote assets are downloaded only for the current fold
                    # into fold_tmp_dir. The directory is removed in finally.
                    fold_assets = fold_asset_resolver(fold, fold_tmp_dir)
                    fold_dir = Path(fold_assets.get("fold_dir", fold_tmp_dir))
                    checkpoint_path = Path(fold_assets["checkpoint_path"])
                    train_xlsx = Path(fold_assets["train_xlsx_path"])
                    if not checkpoint_path.is_file():
                        raise FileNotFoundError("Fold {} checkpoint download is missing: {}".format(fold, checkpoint_path))
                    if not train_xlsx.is_file():
                        raise FileNotFoundError("Fold {} training workbook download is missing: {}".format(fold, train_xlsx))
                    checkpoint_source = str(fold_assets.get("checkpoint_source", checkpoint_path.name))
                    train_embedding_source = str(fold_assets.get("train_embedding_source", train_xlsx.name))
                ph_mean, ph_std = read_fold_ph_scale(ph_values_path, fold)

                # ---------------------------------------------------------
                # Phase A: model prediction + optional IG. No train Excel IO.
                # ---------------------------------------------------------
                print("[Fold {}/{}][Phase A] loading model: {}".format(
                    fold, n_folds, checkpoint_path.name
                ))
                model = LogKFoldModel(
                    checkpoint_path=checkpoint_path,
                    device=device,
                    use_ema=use_ema,
                    poolenc="mean",
                    film=True,
                    numeric_ph=True,
                    concatenate_ph=False,
                    dnn_dropout=dnn_dropout,
                )
                embedding_dim = int(model.embedding_dim)
                query_writer = np.lib.format.open_memmap(
                    str(query_embedding_path), mode="w+", dtype=np.float32,
                    shape=(len(input_df), embedding_dim)
                )

                for row_idx, row in input_df.iterrows():
                    tokens = source_tokens[row_idx]
                    ph_scaled = (float(row["ph"]) - ph_mean) / (ph_std + 1e-5)
                    result = model.predict(tokens, ph_scaled)
                    query_embedding = result["embedding"]
                    if query_embedding.size != embedding_dim:
                        raise ValueError(
                            "Fold {} query embedding dimension {} != checkpoint dimension {}".format(
                                fold, query_embedding.size, embedding_dim
                            )
                        )
                    query_writer[row_idx] = query_embedding
                    fold_results[row_idx][fold] = {
                        "prediction": float(result["prediction"]),
                        "ph_scaled": float(ph_scaled),
                        "unknown_tokens": ";".join(result["unknown_tokens"]),
                        # "checkpoint": checkpoint_source,
                        # "training_embedding_file": train_embedding_source,
                    }
                    del query_embedding, result

                    if calculate_ig:
                        token_ig, ig_unknown = model.integrated_gradients(
                            tokens,
                            ph_scaled,
                            pollutant_token_count=pollutant_info[row_idx]["dot_idx"],
                            steps=ig_steps,
                        )
                        smiles, mol, atom_ig, atom_positions = atom_level_ig(tokens, token_ig)
                        if smiles != pollutant_info[row_idx]["smiles"]:
                            raise RuntimeError("Pollutant SMILES changed during IG token-to-atom mapping")
                        atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
                        if row_idx in atom_symbols_by_row and atom_symbols_by_row[row_idx] != atom_symbols:
                            raise RuntimeError(
                                "Atom order changed between folds for sample {}".format(row["sample_id"])
                            )
                        atom_symbols_by_row[row_idx] = atom_symbols
                        ig_path = ig_cache_root / "sample_{}_fold_{}.npy".format(row_idx, fold)
                        np.save(str(ig_path), np.asarray(atom_ig, dtype=np.float32))
                        del token_ig, ig_unknown, mol, atom_ig, atom_positions, atom_symbols

                    # Keep the model resident for Phase A, but release per-query
                    # arrays and transient autograd allocations before next row.
                    gc.collect()

                query_writer.flush()
                _close_memmap(query_writer)
                query_writer = None
                gc.collect()

                fold_ema_loaded = bool(model.ema_loaded)
                # Strict phase boundary: unload model before opening train*.xlsx.
                _release_fold_resources(model=model)
                model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    try:
                        torch.cuda.ipc_collect()
                    except Exception:
                        pass

                print("[Fold {}/{}][Phase A] predictions saved; model released. Starting isolated similarity subprocess.".format(
                    fold, n_folds
                ))

                # ---------------------------------------------------------
                # Phase B: stream train Excel, no model/checkpoint in memory.
                # ---------------------------------------------------------
                # Pass the query .npy path directly. The parent process does
                # not open a memmap; only the isolated worker maps the file.
                best_indices, best_scores, neighbor_metadata_by_query, n_train, train_dim = (
                    cosine_topk_from_excel_streaming(
                        query_embedding_path,
                        train_xlsx,
                        embedding_col=embedding_col,
                        top_k=top_k,
                        chunk_size=similarity_chunk_size,
                        query_batch_size=similarity_query_batch_size,
                    )
                )
                if train_dim != embedding_dim:
                    raise ValueError(
                        "Fold {} training embedding dimension {} does not match query embedding dimension {}. "
                        "Use the original save_results()['embedding'] (dec_in), not enc_embedding.".format(
                            fold, train_dim, embedding_dim
                        )
                    )

                for query_idx, row_idx in enumerate(input_df.index):
                    top_sims = best_scores[query_idx]
                    neighbor_metadata = neighbor_metadata_by_query[query_idx]
                    ad_score, ad_pass = similarity_score_pass(
                        top_sims, threshold=ad_threshold, rule=ad_threshold_rule
                    )
                    record = fold_results[row_idx][fold]
                    record.update({
                        "top4_mean_cosine": float(np.mean(top_sims)),
                        "top4_min_cosine": float(np.min(top_sims)),
                        "ad_score": float(ad_score),
                        "ad_pass": bool(ad_pass),
                    })
                    for rank in range(top_k):
                        record["top4_cosine_{}".format(rank + 1)] = float(top_sims[rank])
                    record.update(_neighbor_metadata_to_record(neighbor_metadata))

                fold_artifacts.append({
                    "fold": fold,
                    "fold_dir": str(fold_dir),
                    "checkpoint": checkpoint_source,
                    "train_embedding_file": train_embedding_source,
                    "ph_mean": ph_mean,
                    "ph_std": ph_std,
                    "n_train_embeddings": int(n_train),
                    "embedding_dim": int(train_dim),
                    "ema_loaded": fold_ema_loaded,
                    "similarity_chunk_size": int(similarity_chunk_size),
                    "similarity_query_batch_size": int(similarity_query_batch_size),
                    "similarity_storage": "single-pass streaming from Excel in a separate process; no full training matrix",
                    "similarity_execution": "fresh Python subprocess importing NumPy and openpyxl only; PyTorch is not imported",
                    "phase_separation": "model prediction/IG completed and model unloaded before launching similarity subprocess",
                })
                print("[Fold {}/{}][Phase B] similarity completed; releasing query and fold cache.".format(
                    fold, n_folds
                ))

                # Release query embedding map and its backing file before next fold.
                _close_memmap(query_memmap)
                query_memmap = None
                del best_indices, best_scores, neighbor_metadata_by_query
                gc.collect()
                try:
                    query_embedding_path.unlink()
                except OSError:
                    pass

            finally:
                _close_memmap(query_writer)
                _close_memmap(query_memmap)
                query_writer = None
                query_memmap = None
                _release_fold_resources(model=model)
                model = None
                shutil.rmtree(str(fold_tmp_dir), ignore_errors=True)
                gc.collect()
                if torch.cuda.is_available():
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    torch.cuda.empty_cache()
                    try:
                        torch.cuda.ipc_collect()
                    except Exception:
                        pass

        # -------------------------------------------------------------
        # Aggregate fold predictions and optional IG after all folds.
        # -------------------------------------------------------------
        prediction_records = []
        fold_detail_records = []
        ig_records = []
        for row_idx, row in input_df.iterrows():
            record = row.to_dict()
            predictions = []
            ad_passes = []
            for fold in range(1, n_folds + 1):
                fold_record = fold_results[row_idx][fold]
                predictions.append(float(fold_record["prediction"]))
                ad_passes.append(bool(fold_record["ad_pass"]))
                detail = {
                    "sample_id": row["sample_id"],
                    "fold": fold,
                    "pred_logk": fold_record["prediction"],
                    "ph_scaled": fold_record["ph_scaled"],
                    "top4_mean_cosine": fold_record["top4_mean_cosine"],
                    "top4_min_cosine": fold_record["top4_min_cosine"],
                    "ad_score": fold_record["ad_score"],
                    "ad_pass": fold_record["ad_pass"],
                    # "checkpoint": fold_record["checkpoint"],
                    # "training_embedding_file": fold_record["training_embedding_file"],
                }
                for rank in range(top_k):
                    detail["top4_cosine_{}".format(rank + 1)] = fold_record["top4_cosine_{}".format(rank + 1)]
                fold_detail_records.append(detail)
                prefix = "fold{}_".format(fold)
                record[prefix + "pred_logk"] = fold_record["prediction"]
                record[prefix + "ph_scaled"] = fold_record["ph_scaled"]
                record[prefix + "top4_mean_cosine"] = fold_record["top4_mean_cosine"]
                record[prefix + "top4_min_cosine"] = fold_record["top4_min_cosine"]
                record[prefix + "ad_score"] = fold_record["ad_score"]
                record[prefix + "ad_pass"] = fold_record["ad_pass"]
                record[prefix + "unknown_tokens"] = fold_record["unknown_tokens"]
                for rank in range(top_k):
                    record[prefix + "top4_cosine_{}".format(rank + 1)] = fold_record["top4_cosine_{}".format(rank + 1)]
                for key, value in fold_record.items():
                    if key.startswith("top4_neighbor_"):
                        record[prefix + key] = value

            prediction_array = np.asarray(predictions, dtype=float)
            record["ensemble_pred_logk"] = float(prediction_array.mean())
            record["ensemble_std_logk"] = float(prediction_array.std(ddof=1))
            record["ensemble_median_logk"] = float(np.median(prediction_array))
            record["n_folds_ad_pass"] = int(np.sum(ad_passes))
            record["all_folds_ad_pass"] = bool(all(ad_passes))
            if "label" in input_df.columns and pd.notna(row.get("label")):
                record["ensemble_error"] = float(row["label"]) - record["ensemble_pred_logk"]
            prediction_records.append(record)

            if calculate_ig:
                expected_atoms = len(atom_symbols_by_row[row_idx])
                max_abs = 0.0
                for fold in range(1, n_folds + 1):
                    ig_path = ig_cache_root / "sample_{}_fold_{}.npy".format(row_idx, fold)
                    values = np.load(str(ig_path), mmap_mode="r")
                    if values.size != expected_atoms:
                        _close_memmap(values)
                        raise ValueError(
                            "Fold IG atom counts differ for sample {}: expected {}, got {} in fold {}".format(
                                row["sample_id"], expected_atoms, values.size, fold
                            )
                        )
                    max_abs = max(max_abs, float(np.max(np.abs(values))))
                    _close_memmap(values)
                    del values
                if max_abs <= 0 or not np.isfinite(max_abs):
                    max_abs = 1.0

                sample_folder = output_dir / "ig_plots" / _safe_name(row["sample_id"])
                sample_folder.mkdir(parents=True, exist_ok=True)
                smiles = pollutant_info[row_idx]["smiles"]
                mean_atom_ig = np.zeros(expected_atoms, dtype=np.float64)
                sample_ig_rows = [
                    {"sample_id": row["sample_id"], "atom_index": atom_idx,
                     "atom_symbol": atom_symbols_by_row[row_idx][atom_idx]}
                    for atom_idx in range(expected_atoms)
                ]
                for fold in range(1, n_folds + 1):
                    ig_path = ig_cache_root / "sample_{}_fold_{}.npy".format(row_idx, fold)
                    atom_values = np.load(str(ig_path), mmap_mode="r")
                    draw_atom_ig(
                        smiles, atom_values,
                        sample_folder / "ig_fold_{}.svg".format(fold),
                        global_scale=max_abs,
                    )
                    mean_atom_ig += np.asarray(atom_values, dtype=np.float64) / float(n_folds)
                    for atom_idx, value in enumerate(atom_values):
                        sample_ig_rows[atom_idx]["ig_fold_{}".format(fold)] = float(value)
                    _close_memmap(atom_values)
                    del atom_values
                draw_atom_ig(
                    smiles, mean_atom_ig,
                    sample_folder / "ig_mean_9fold.svg",
                    global_scale=max_abs,
                )
                for atom_idx, value in enumerate(mean_atom_ig):
                    sample_ig_rows[atom_idx]["ig_mean_9fold"] = float(value)
                ig_records.extend(sample_ig_rows)
                del mean_atom_ig, sample_ig_rows
                gc.collect()

        prediction_df = pd.DataFrame(prediction_records)
        prediction_path = output_dir / "prediction_results.xlsx"
        fold_details_df = pd.DataFrame(fold_detail_records)
        with pd.ExcelWriter(prediction_path, engine="openpyxl") as writer:
            prediction_df.to_excel(writer, sheet_name="predictions", index=False)
            fold_details_df.to_excel(writer, sheet_name="fold_predictions", index=False)
            pd.DataFrame(fold_artifacts).to_excel(writer, sheet_name="fold_metadata", index=False)
            if ig_records:
                pd.DataFrame(ig_records).to_excel(writer, sheet_name="atom_ig", index=False)

        prediction_df.to_csv(output_dir / "prediction_results.csv", index=False)
        fold_details_df.to_csv(output_dir / "fold_predictions.csv", index=False)
        if ig_records:
            pd.DataFrame(ig_records).to_csv(output_dir / "atom_ig_values.csv", index=False)

        metadata = {
            "input_file": str(Path(input_path).resolve()),
            "models_dir": str(models_dir.resolve()),
            "model_asset_source": "Hugging Face private repository" if fold_asset_resolver is not None else "local filesystem",
            "output_dir": str(output_dir.resolve()),
            "n_folds": n_folds,
            "use_ema": bool(use_ema),
            "device": str(device),
            "top_k": int(top_k),
            "ad_threshold": float(ad_threshold),
            "ad_threshold_rule": ad_threshold_rule,
            "calculate_ig": bool(calculate_ig),
            "ig_steps": int(ig_steps) if calculate_ig else None,
            "similarity_chunk_size": int(similarity_chunk_size),
            "similarity_query_batch_size": int(similarity_query_batch_size),
            "similarity_memory_strategy": "single-pass streaming from train Excel in an isolated subprocess; query embeddings disk-backed; no full training matrix",
            "similarity_process_isolation": "similarity_worker.py imports NumPy and openpyxl only; PyTorch/OpenMP runtime is isolated in a separate OS process",
            "phase_separation": "all fold predictions and optional IG are completed before launching similarity subprocess; model is released before similarity phase",
            "fold_memory_strategy": "one fold model at a time; model unloaded before similarity; query memmap closed and deleted after similarity",
            "ig_storage_strategy": "optional per-fold atom IG saved to temporary .npy files and aggregated one sample at a time",
            "query_similarity_embedding": "dec_in (FiLM-conditioned pooled encoder vector)",
            "training_similarity_embedding_column": embedding_col,
            "ensemble": "arithmetic mean of nine fold predictions; sample SD reported",
            "folds": fold_artifacts,
        }
        (output_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("Saved predictions: {}".format(prediction_path))
        if calculate_ig:
            print("Saved atom-level IG figures under: {}".format(output_dir / "ig_plots"))
        else:
            print("IG calculation disabled; no IG arrays or figures were generated.")
        return prediction_df
    finally:
        if ig_cache_root is not None:
            shutil.rmtree(str(ig_cache_root), ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="Nine-fold Encoder-DNN log-k ensemble prediction")
    parser.add_argument("--input", required=True, help="Input .xlsx/.xls/.csv with src and ph columns")
    parser.add_argument("--models-dir", default="models", help="Directory containing fold-1..fold-9 and ph_values.csv")
    parser.add_argument("--output-dir", default="prediction_output")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-ema", action="store_true")
    ig_group = parser.add_mutually_exclusive_group()
    ig_group.add_argument("--calculate-ig", dest="calculate_ig", action="store_true",
                          help="Calculate atom-level IG and write SVG plots")
    ig_group.add_argument("--no-ig", dest="calculate_ig", action="store_false",
                          help="Skip IG calculation (default)")
    parser.set_defaults(calculate_ig=False)
    parser.add_argument("--ig-steps", type=int, default=100)
    parser.add_argument("--ad-threshold", type=float, default=DEFAULT_AD_THRESHOLD)
    parser.add_argument("--ad-rule", default=DEFAULT_AD_THRESHOLD_RULE,
                        choices=["mean_top4", "min_top4", "top1"])
    parser.add_argument("--checkpoint-glob", default=DEFAULT_CHECKPOINT_GLOB)
    parser.add_argument("--train-embedding-glob", default=DEFAULT_TRAIN_EMBEDDING_GLOB)
    parser.add_argument("--similarity-chunk-size", type=int, default=512,
                        help="Training Excel rows per similarity chunk")
    parser.add_argument("--similarity-query-batch-size", type=int, default=8,
                        help="Query embeddings per similarity matrix multiplication")
    args = parser.parse_args()
    run_prediction(
        input_path=args.input,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        use_ema=not args.no_ema,
        device=args.device,
        ad_threshold=args.ad_threshold,
        ad_threshold_rule=args.ad_rule,
        calculate_ig=args.calculate_ig,
        ig_steps=args.ig_steps,
        checkpoint_glob=args.checkpoint_glob,
        train_embedding_glob=args.train_embedding_glob,
        similarity_chunk_size=args.similarity_chunk_size,
        similarity_query_batch_size=args.similarity_query_batch_size,
    )


if __name__ == "__main__":
    main()
