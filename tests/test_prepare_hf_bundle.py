# -*- coding: utf-8 -*-
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from tools.prepare_hf_model_repo import main as unused_main, to_plain, extract_vocab, convert_one_fold, validate_ph_scaler


def test_plain_opt_and_vocab_extraction():
    opt = SimpleNamespace(rnn_size=128, dropout=[0.1], position_encoding=True)
    assert to_plain(opt) == {"rnn_size": 128, "dropout": [0.1], "position_encoding": True}
    vocab = extract_vocab({"vocab": {"itos": ["<unk>", "<blank>", "C"], "unk_token": "<unk>", "pad_token": "<blank>"}})
    assert vocab["itos"] == ["<unk>", "<blank>", "C"]


def test_convert_one_fold_to_web_safe_checkpoint(tmp_path):
    source = tmp_path / "source"
    fold_dir = source / "fold-1"
    fold_dir.mkdir(parents=True)
    output = tmp_path / "output"
    output.mkdir()

    checkpoint = {
        "opt": {"rnn_size": 8, "dropout": [0.0]},
        "vocab": {"itos": ["<unk>", "<blank>", "C"], "unk_token": "<unk>", "pad_token": "<blank>"},
        "model": {"weight": torch.ones(2, 2)},
        "ema": {"weight": torch.ones(2, 2)},
    }
    torch.save(checkpoint, fold_dir / "dnncheckpoint_step-best_10.pt")
    pd.DataFrame({"sample_id": ["a"], "embedding": ["[0.1, 0.2]"]}).to_excel(
        fold_dir / "train_ema_clean.xlsx", index=False
    )

    entry = convert_one_fold(source, output, 1)
    converted = torch.load(output / "fold-1" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert converted["format"] == "logk_encoder_dnn_web_v1"
    assert converted["vocab"]["itos"][-1] == "C"
    assert "weight" in converted["model"]
    assert Path(output / entry["train_embeddings"]).is_file()
