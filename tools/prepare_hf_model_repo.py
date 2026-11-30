# -*- coding: utf-8 -*-
"""Convert local legacy nine-fold checkpoints and optionally upload a private HF model repo.

Run this script in the original model environment (Python 3.8 / PyTorch 1.8.2 /
torchtext 0.4.0), where the original checkpoint pickle dependencies are installed.
The resulting web checkpoints contain only a plain options dict, token strings,
state_dict tensors, and EMA tensors; the deployed app does not need torchtext.
"""
from __future__ import print_function

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path

import torch
from openpyxl import load_workbook


FOLD_NAMES = ["fold-{}".format(i) for i in range(1, 10)]


def load_checkpoint(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def find_fold_dir(root, fold):
    names = ["fold-{}".format(fold), "fold{}".format(fold), "fold_{}".format(fold),
             "fold-{:02d}".format(fold), "fold_{:02d}".format(fold)]
    matches = [root / name for name in names if (root / name).is_dir()]
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one directory for fold {} under {}; found {}".format(fold, root, matches))
    return matches[0]


def find_checkpoint(fold_dir):
    candidates = sorted(fold_dir.glob("dnn*-best_*.pt"))
    if not candidates:
        candidates = sorted(fold_dir.glob("dnn*best*.pt"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError("No best DNN checkpoint in {}".format(fold_dir))

    log_path = fold_dir / "log.csv"
    if log_path.is_file():
        import pandas as pd
        log_df = pd.read_csv(str(log_path))
        if {"step", "val_rmse"}.issubset(log_df.columns):
            valid = log_df.dropna(subset=["val_rmse"])
            if not valid.empty:
                best_step = int(valid.loc[valid["val_rmse"].idxmin(), "step"])
                matched = [p for p in candidates if re.search(r"best[_-]{}(?:\.pt)?$".format(best_step), p.name)]
                if len(matched) == 1:
                    return matched[0]
    raise RuntimeError("Ambiguous best checkpoints in {}: {}".format(fold_dir, [p.name for p in candidates]))


def find_training_workbook(fold_dir):
    candidates = sorted(fold_dir.glob("train*.xlsx"))
    if len(candidates) != 1:
        raise RuntimeError("Expected exactly one train*.xlsx in {}; found {}".format(fold_dir, candidates))
    return candidates[0]


def extract_vocab(checkpoint):
    vocab_data = checkpoint.get("vocab", checkpoint.get("fields"))
    if vocab_data is None:
        raise KeyError("Checkpoint has neither 'vocab' nor 'fields'")

    # Already converted or newer plain-dict format.
    if isinstance(vocab_data, dict) and "itos" in vocab_data:
        source = vocab_data
        itos = source["itos"]
        unk_token = source.get("unk_token", "<unk>")
        pad_token = source.get("pad_token", "<blank>")
    elif isinstance(vocab_data, dict) and isinstance(vocab_data.get("src"), dict) and "itos" in vocab_data["src"]:
        source = vocab_data["src"]
        itos = source["itos"]
        unk_token = source.get("unk_token", "<unk>")
        pad_token = source.get("pad_token", "<blank>")
    else:
        src_field = vocab_data["src"]
        base_field = src_field.base_field
        vocab = base_field.vocab
        itos = vocab.itos
        unk_token = base_field.unk_token
        pad_token = base_field.pad_token

    itos = [str(token) for token in list(itos)]
    if not itos:
        raise ValueError("Source vocabulary is empty")
    if str(unk_token) not in itos or str(pad_token) not in itos:
        raise ValueError("Vocabulary is missing unk_token or pad_token")
    return {"itos": itos, "unk_token": str(unk_token), "pad_token": str(pad_token)}


def to_plain(value):
    """Convert argparse/simple namespaces and common containers to pickle-safe values."""
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return {str(k): to_plain(v) for k, v in vars(value).items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def cpu_state_dict(state):
    return {key: tensor.detach().cpu() if hasattr(tensor, "detach") else tensor
            for key, tensor in state.items()}


def validate_training_workbook(path):
    workbook = load_workbook(str(path), read_only=True, data_only=True)
    try:
        if not workbook.worksheets:
            raise ValueError("No worksheets found in {}".format(path))
        rows = workbook.worksheets[0].iter_rows(values_only=True)
        try:
            header = next(rows)
        except StopIteration:
            raise ValueError("Training workbook is empty: {}".format(path))
        columns = [str(value).strip() if value is not None else "" for value in header]
        if "embedding" not in columns:
            raise ValueError("{} does not contain the required 'embedding' column".format(path))
    finally:
        workbook.close()


def validate_ph_scaler(path):
    with open(str(path), "r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"ph_mean", "ph_std"}.issubset(set(reader.fieldnames)):
            raise ValueError("ph_values.csv must contain ph_mean and ph_std columns")
        rows = list(reader)
    if len(rows) not in (9, 10):
        raise ValueError("Expected 9 fold rows (or 10 rows with a legacy placeholder), found {}".format(len(rows)))


def convert_one_fold(source_root, output_root, fold):
    source_fold = find_fold_dir(source_root, fold)
    checkpoint_path = find_checkpoint(source_fold)
    train_xlsx = find_training_workbook(source_fold)
    validate_training_workbook(train_xlsx)
    checkpoint = load_checkpoint(checkpoint_path)

    if "opt" not in checkpoint or "model" not in checkpoint:
        raise KeyError("Checkpoint must contain 'opt' and 'model': {}".format(checkpoint_path))
    vocab = extract_vocab(checkpoint)
    model_state = cpu_state_dict(checkpoint["model"])
    ema_state = checkpoint.get("ema")
    if ema_state:
        ema_state = cpu_state_dict(ema_state)

    web_checkpoint = {
        "format": "logk_encoder_dnn_web_v1",
        "opt": to_plain(checkpoint["opt"]),
        "vocab": vocab,
        "model": model_state,
        "ema": ema_state,
    }

    target_fold = output_root / "fold-{}".format(fold)
    target_fold.mkdir(parents=True, exist_ok=True)
    target_checkpoint = target_fold / "checkpoint.pt"
    torch.save(web_checkpoint, str(target_checkpoint))
    target_train = target_fold / "train_embeddings.xlsx"
    shutil.copy2(str(train_xlsx), str(target_train))
    del checkpoint, web_checkpoint, model_state, ema_state

    return {
        "checkpoint": "fold-{}/checkpoint.pt".format(fold),
        "train_embeddings": "fold-{}/train_embeddings.xlsx".format(fold),
        "source_checkpoint": checkpoint_path.name,
        "source_training_workbook": train_xlsx.name,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare and optionally upload the private nine-fold Log-k model bundle")
    parser.add_argument("--models-dir", required=True, help="Local directory containing fold-1..fold-9 and ph_values.csv")
    parser.add_argument("--output-dir", default="hf_model_bundle", help="Staging directory for the Hugging Face repository")
    parser.add_argument("--repo-id", default="", help="Hugging Face model repo id, e.g. account/logk-encoder-dnn-9fold")
    parser.add_argument("--upload", action="store_true", help="Upload the staged bundle to a private Hugging Face model repo")
    parser.add_argument("--token-env", default="HF_WRITE_TOKEN", help="Environment variable containing a write token")
    args = parser.parse_args()

    source_root = Path(args.models_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    ph_values = source_root / "ph_values.csv"
    if not ph_values.is_file():
        raise FileNotFoundError("Missing fold-specific pH scaler: {}".format(ph_values))
    validate_ph_scaler(ph_values)
    if output_root.exists():
        shutil.rmtree(str(output_root))
    (output_root / "shared").mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(ph_values), str(output_root / "shared" / "ph_values.csv"))

    folds = {}
    for fold in range(1, 10):
        print("Converting fold {}/9".format(fold))
        folds[str(fold)] = convert_one_fold(source_root, output_root, fold)

    manifest = {
        "schema_version": 1,
        "checkpoint_format": "logk_encoder_dnn_web_v1",
        "shared": {"ph_values": "shared/ph_values.csv"},
        "folds": {
            key: {"checkpoint": value["checkpoint"], "train_embeddings": value["train_embeddings"]}
            for key, value in folds.items()
        },
    }
    with open(str(output_root / "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    with open(str(output_root / "SOURCE_FILES.json"), "w", encoding="utf-8") as stream:
        json.dump(folds, stream, indent=2, ensure_ascii=False)

    print("Prepared private model bundle: {}".format(output_root))
    if args.upload:
        if not args.repo_id:
            raise ValueError("--repo-id is required with --upload")
        token = os.environ.get(args.token_env, "").strip()
        if not token:
            raise ValueError("Set {} to a Hugging Face write token before uploading".format(args.token_env))
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=True, exist_ok=True)
        # create_repo(private=True) does not change visibility when the repo
        # already exists, so explicitly enforce the user's private-repo choice.
        api.update_repo_settings(repo_id=args.repo_id, private=True, token=token, repo_type="model")
        commit = api.upload_folder(
            folder_path=str(output_root),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload converted nine-fold Encoder-DNN log-k model bundle",
        )
        print("Uploaded model bundle to private repo: {}".format(args.repo_id))
        if getattr(commit, "oid", None):
            print("Commit: {}".format(commit.oid))


if __name__ == "__main__":
    main()
