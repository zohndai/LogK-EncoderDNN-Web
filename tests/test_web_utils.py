# -*- coding: utf-8 -*-
import pandas as pd
import pytest

from web_utils import (
    load_ros_mapping,
    build_model_input,
    prepare_prediction_rows,
    apply_ad_filtered_ensemble,
)

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_ros_mapping_and_source_format():
    mapping = load_ros_mapping(ROOT / "config" / "ros_mapping.csv")
    assert set(mapping) == {"oh", "so4", "o3", "cl", "cl2-", "fe6"}
    item = build_model_input("CCO", 7.0, "oh", mapping)
    assert item["src"] == "C C O . [OH] > < _ 7 0 0"
    assert item["ph_token"] == "700"
    assert item["smiles"] == "CCO"


def test_so4_and_pH_tokenization_matches_training_convention():
    mapping = load_ros_mapping(ROOT / "config" / "ros_mapping.csv")
    item = build_model_input("c1ccccc1", 5.0, "so4", mapping)
    assert item["src"].startswith("c 1 c c c c c 1 . [O] S ( = O ) ( = O ) [O-]")
    assert item["src"].endswith("> < _ 5 0 0")


def test_batch_aliases_and_validation():
    mapping = load_ros_mapping(ROOT / "config" / "ros_mapping.csv")
    df = pd.DataFrame([{"sample_id": "a", "cano_oc": "CCO", "pH": 7, "ROS": "oh"}])
    out = prepare_prediction_rows(df, mapping)
    assert len(out) == 1
    assert out.loc[0, "sample_id"] == "a"
    assert out.loc[0, "ros"] == "oh"


def test_ad_filtered_ensemble_uses_only_passing_folds():
    data = {"sample_id": ["x"]}
    for fold in range(1, 10):
        data["fold{}_pred_logk".format(fold)] = [float(fold)]
        data["fold{}_ad_pass".format(fold)] = [fold in (1, 2, 3, 4, 5)]
    df = pd.DataFrame(data)
    accepted = apply_ad_filtered_ensemble(df, min_ad_models=5)
    assert bool(accepted.loc[0, "ad_in_domain"])
    assert accepted.loc[0, "n_ad_pass_models"] == 5
    assert accepted.loc[0, "ad_accepted_folds"] == "1,2,3,4,5"
    assert accepted.loc[0, "ensemble_pred_logk"] == 3.0

    rejected = apply_ad_filtered_ensemble(df, min_ad_models=6)
    assert not bool(rejected.loc[0, "ad_in_domain"])
    assert pd.isna(rejected.loc[0, "ensemble_pred_logk"])
    assert rejected.loc[0, "ad_candidate_mean_logk"] == 3.0


def test_reject_multifragment_pollutant_for_current_ig_alignment():
    mapping = load_ros_mapping(ROOT / "config" / "ros_mapping.csv")
    with pytest.raises(ValueError, match="one connected pollutant molecule"):
        build_model_input("CCO.[Na+]", 7, "oh", mapping)
