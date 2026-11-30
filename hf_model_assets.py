# -*- coding: utf-8 -*-
"""Download private nine-fold model assets from Hugging Face Hub on demand."""
from __future__ import print_function

import json
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download

MANIFEST_FILENAME = "manifest.json"
EXPECTED_FOLDS = tuple(str(i) for i in range(1, 10))


def _validate_repo_path(value, field_name):
    value = str(value or "").strip()
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts:
        raise ValueError("Invalid Hugging Face manifest path for {}: {!r}".format(field_name, value))
    return value


def download_shared_assets(repo_id, token, revision="main", cache_dir=None):
    """Download only the small manifest and shared pH scaler for this request."""
    if not repo_id:
        raise ValueError("HF_REPO_ID is missing from Streamlit Secrets")
    if not token:
        raise ValueError("HF_TOKEN is missing from Streamlit Secrets")
    cache_dir = Path(cache_dir or ".hf_shared_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = hf_hub_download(
        repo_id=repo_id,
        filename=MANIFEST_FILENAME,
        repo_type="model",
        revision=revision,
        token=token,
        cache_dir=str(cache_dir),
    )
    with open(manifest_path, "r", encoding="utf-8") as stream:
        manifest = json.load(stream)

    if int(manifest.get("schema_version", 0)) != 1:
        raise ValueError("Unsupported model repository manifest schema_version")
    checkpoint_format = manifest.get("checkpoint_format")
    if checkpoint_format != "logk_encoder_dnn_web_v1":
        raise ValueError(
            "Unsupported checkpoint format {!r}; prepare the model bundle with tools/prepare_hf_model_repo.py".format(
                checkpoint_format
            )
        )

    shared = manifest.get("shared") or {}
    ph_filename = _validate_repo_path(shared.get("ph_values"), "shared.ph_values")
    ph_values_path = hf_hub_download(
        repo_id=repo_id,
        filename=ph_filename,
        repo_type="model",
        revision=revision,
        token=token,
        cache_dir=str(cache_dir),
    )

    folds = manifest.get("folds") or {}
    missing = [fold for fold in EXPECTED_FOLDS if fold not in folds]
    if missing:
        raise ValueError("Model repository manifest is missing folds: {}".format(", ".join(missing)))

    normalized = {}
    for fold in EXPECTED_FOLDS:
        entry = folds[fold]
        if not isinstance(entry, dict):
            raise ValueError("Manifest entry for fold {} must be an object".format(fold))
        normalized[fold] = {
            "checkpoint": _validate_repo_path(entry.get("checkpoint"), "folds.{}.checkpoint".format(fold)),
            "train_embeddings": _validate_repo_path(
                entry.get("train_embeddings"), "folds.{}.train_embeddings".format(fold)
            ),
        }
    manifest["folds"] = normalized
    return manifest, ph_values_path


def make_fold_asset_resolver(repo_id, token, revision, manifest):
    """Build a callback used by run_prediction to fetch one fold at a time.

    Both files are cached below the fold's temporary directory. The caller
    removes that directory after the fold, so the private checkpoint and Excel
    workbook do not accumulate in the Community Cloud filesystem.
    """
    folds = manifest["folds"]

    def resolve_fold_assets(fold, fold_tmp_dir):
        fold_key = str(int(fold))
        if fold_key not in folds:
            raise KeyError("Fold {} is absent from the Hugging Face manifest".format(fold_key))
        entry = folds[fold_key]
        cache_dir = Path(fold_tmp_dir) / "hf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = hf_hub_download(
            repo_id=repo_id,
            filename=entry["checkpoint"],
            repo_type="model",
            revision=revision,
            token=token,
            cache_dir=str(cache_dir),
        )
        train_xlsx_path = hf_hub_download(
            repo_id=repo_id,
            filename=entry["train_embeddings"],
            repo_type="model",
            revision=revision,
            token=token,
            cache_dir=str(cache_dir),
        )
        return {
            "fold_dir": str(fold_tmp_dir),
            "checkpoint_path": checkpoint_path,
            "train_xlsx_path": train_xlsx_path,
            "checkpoint_source": "hf://{}/{}@{}".format(repo_id, entry["checkpoint"], revision),
            "train_embedding_source": "hf://{}/{}@{}".format(repo_id, entry["train_embeddings"], revision),
        }

    return resolve_fold_assets
