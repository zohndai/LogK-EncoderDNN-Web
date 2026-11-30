# -*- coding: utf-8 -*-
import json
from pathlib import Path

import hf_model_assets


def _manifest():
    return {
        "schema_version": 1,
        "checkpoint_format": "logk_encoder_dnn_web_v1",
        "shared": {"ph_values": "shared/ph_values.csv"},
        "folds": {
            str(i): {
                "checkpoint": "fold-{}/checkpoint.pt".format(i),
                "train_embeddings": "fold-{}/train_embeddings.xlsx".format(i),
            }
            for i in range(1, 10)
        },
    }


def test_download_shared_assets_and_fold_resolver(tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifest.json"
    ph_path = tmp_path / "ph_values.csv"
    manifest_path.write_text(json.dumps(_manifest()), encoding="utf-8")
    ph_path.write_text("ph_mean,ph_std\n0,1\n", encoding="utf-8")

    def fake_download(repo_id, filename, repo_type, revision, token, cache_dir):
        assert repo_id == "test/private-model"
        assert token == "read-token"
        if filename == "manifest.json":
            return str(manifest_path)
        if filename == "shared/ph_values.csv":
            return str(ph_path)
        target = Path(cache_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic")
        return str(target)

    monkeypatch.setattr(hf_model_assets, "hf_hub_download", fake_download)
    manifest, downloaded_ph = hf_model_assets.download_shared_assets(
        "test/private-model", "read-token", revision="abc123", cache_dir=tmp_path / "shared"
    )
    assert manifest["folds"]["9"]["checkpoint"] == "fold-9/checkpoint.pt"
    assert Path(downloaded_ph).read_text(encoding="utf-8").startswith("ph_mean")

    resolver = hf_model_assets.make_fold_asset_resolver(
        "test/private-model", "read-token", "abc123", manifest
    )
    fold_tmp = tmp_path / "fold_tmp"
    fold_tmp.mkdir()
    assets = resolver(1, fold_tmp)
    assert Path(assets["checkpoint_path"]).is_file()
    assert Path(assets["train_xlsx_path"]).is_file()
    assert assets["checkpoint_source"].startswith("hf://test/private-model/")


def test_reject_unsafe_manifest_path():
    manifest = _manifest()
    manifest["shared"]["ph_values"] = "../outside.csv"
    path = Path("unused")
    # Validate the same path guard used for shared and fold assets.
    try:
        hf_model_assets._validate_repo_path(manifest["shared"]["ph_values"], "shared.ph_values")
    except ValueError:
        pass
    else:
        raise AssertionError("Path traversal should be rejected")
