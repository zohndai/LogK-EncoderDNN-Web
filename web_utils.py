# -*- coding: utf-8 -*-
"""Input preparation and AD-filtered ensemble utilities for the web app."""
from __future__ import print_function

import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

# Molecular-Transformer-style SMILES lexical pattern. Special source markers
# (>, <, _) and pH digits are appended explicitly after SMILES tokenization.
_SMILES_TOKEN_RE = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Al|Ca|Fe|Zn|Cu|Mn|Hg|Sn|Ag|Au|Pt|Pd|Co|Ni|Cr|As|"
    r"B|C|N|O|P|S|F|I|b|c|n|o|p|s|"
    r"\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|\*|\$|%[0-9]{2}|[0-9])"
)


def tokenize_smiles(smiles):
    text = str(smiles).strip()
    if not text:
        raise ValueError("SMILES is empty")
    tokens = _SMILES_TOKEN_RE.findall(text)
    if "".join(tokens) != text:
        # Locate the first unmatched character to make input errors actionable.
        cursor = 0
        for token in tokens:
            if not text.startswith(token, cursor):
                break
            cursor += len(token)
        raise ValueError("Unsupported SMILES character near position {}: {!r}".format(
            cursor, text[cursor:cursor + 12]))
    return tokens


def canonicalize_pollutant(smiles):
    raw = str(smiles).strip()
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        raise ValueError("RDKit cannot parse pollutant SMILES")
    fragments = Chem.GetMolFrags(mol)
    if len(fragments) != 1:
        raise ValueError(
            "The current model/IG token alignment expects one connected pollutant molecule; "
            "salt or multi-fragment pollutant SMILES are not supported in this web input."
        )
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if not canonical:
        raise ValueError("Could not canonicalize pollutant SMILES")
    return canonical


def load_ros_mapping(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("ROS mapping file not found: {}".format(path))
    df = pd.read_csv(path, dtype=str).fillna("")
    required = {"ros", "display_name", "oxidant_smiles", "enabled"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("ROS mapping is missing columns: {}".format(sorted(missing)))
    mapping = {}
    for _, row in df.iterrows():
        label = str(row["ros"]).strip().lower()
        oxidant = str(row["oxidant_smiles"]).strip()
        enabled = str(row["enabled"]).strip().lower() in ("1", "true", "yes", "y")
        if not label:
            continue
        if enabled and oxidant:
            # Preserve the exact training cano_ros spelling. Some radical
            # encodings are intentionally model-token sequences and may not be
            # accepted by the installed RDKit valence model; lexical coverage
            # is checked without rewriting or chemically normalizing them.
            tokenize_smiles(oxidant)
            mapping[label] = {
                "display_name": str(row["display_name"]).strip() or label,
                "oxidant_smiles": oxidant,
            }
    return mapping


def build_model_input(smiles, ph, ros, ros_mapping):
    """Build the exact whitespace-tokenized source expected by the legacy model.

    Source layout follows the existing training examples:
        pollutant . oxidant > < _ pH_token
    where pH_token = int(round(round(pH, 2) * 100)) and each digit is a token.
    """
    canonical = canonicalize_pollutant(smiles)
    try:
        ph_value = float(ph)
    except (TypeError, ValueError):
        raise ValueError("pH must be numeric")
    if not np.isfinite(ph_value) or ph_value < 0.0 or ph_value > 14.0:
        raise ValueError("pH must be a finite number between 0 and 14")

    ros_label = str(ros).strip().lower()
    if ros_label not in ros_mapping:
        raise ValueError("ROS {!r} has no verified cano_ros mapping. Configure config/ros_mapping.csv first.".format(ros_label))
    oxidant = ros_mapping[ros_label]["oxidant_smiles"]

    # Keep the configured cano_ros string exactly as stored in the training data;
    # validate token coverage, but do not RDKit-canonicalize radical encodings.
    ph_token = str(int(round(round(ph_value, 2) * 100)))
    tokens = tokenize_smiles(canonical)
    tokens += ["."] + tokenize_smiles(oxidant)
    tokens += [">", "<", "_"] + list(ph_token)
    return {
        "smiles": canonical,
        "ph": ph_value,
        "ros": ros_label,
        "oxidant_smiles": oxidant,
        "ph_token": ph_token,
        "src": " ".join(tokens),
    }


def normalize_batch_columns(df):
    """Normalize common input column aliases to smiles/ph/ros/sample_id."""
    if df is None or df.empty:
        raise ValueError("Uploaded batch file contains no rows")
    aliases = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        if key in ("smiles", "cano_oc", "canonical_smiles", "pollutant_smiles", "molecule_smiles"):
            aliases[col] = "smiles"
        elif key in ("ph", "p_h"):
            aliases[col] = "ph"
        elif key in ("ros", "oxidant", "oxidant_system", "oxidation_system"):
            aliases[col] = "ros"
        elif key in ("sample_id", "id", "name"):
            aliases[col] = "sample_id"
    out = df.rename(columns=aliases).copy()
    required = {"smiles", "ph", "ros"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError("Batch file must contain columns smiles, ph, ros; missing: {}".format(sorted(missing)))
    if "sample_id" not in out.columns:
        out.insert(0, "sample_id", ["sample_{:05d}".format(i + 1) for i in range(len(out))])
    else:
        out["sample_id"] = out["sample_id"].astype(str)
        blank = out["sample_id"].str.strip().eq("")
        out.loc[blank, "sample_id"] = ["sample_{:05d}".format(i + 1) for i in out.index[blank]]
    return out[["sample_id", "smiles", "ph", "ros"]].reset_index(drop=True)


def prepare_prediction_rows(df, ros_mapping):
    normalized = normalize_batch_columns(df)
    prepared = []
    errors = []
    for idx, row in normalized.iterrows():
        try:
            item = build_model_input(row["smiles"], row["ph"], row["ros"], ros_mapping)
            item["sample_id"] = str(row["sample_id"])
            prepared.append(item)
        except Exception as exc:
            errors.append("Row {} (sample_id={!r}): {}".format(idx + 2, row["sample_id"], exc))
    if errors:
        raise ValueError("Batch validation failed:\n" + "\n".join(errors[:30]))
    return pd.DataFrame(prepared)


def apply_ad_filtered_ensemble(prediction_df, min_ad_models=9, n_folds=9):
    """Use only AD-passing fold predictions; with too few folds, no final AD prediction."""
    if not 1 <= int(min_ad_models) <= int(n_folds):
        raise ValueError("min_ad_models must be between 1 and {}".format(n_folds))
    out = prediction_df.copy()
    final_values = []
    candidate_values = []
    final_stds = []
    accepted_counts = []
    accepted_fold_ids = []
    statuses = []
    all_fold_means = []

    for _, row in out.iterrows():
        accepted = []
        accepted_ids = []
        all_predictions = []
        for fold in range(1, int(n_folds) + 1):
            pred_col = "fold{}_pred_logk".format(fold)
            ad_col = "fold{}_ad_pass".format(fold)
            if pred_col not in out.columns or ad_col not in out.columns:
                raise KeyError("Missing required fold prediction/AD columns for fold {}".format(fold))
            value = float(row[pred_col])
            all_predictions.append(value)
            flag = row[ad_col]
            if isinstance(flag, str):
                flag = flag.strip().lower() in ("true", "1", "yes")
            if bool(flag):
                accepted.append(value)
                accepted_ids.append(fold)
        n_ok = len(accepted)
        meets = n_ok >= int(min_ad_models)
        candidate = float(np.mean(accepted)) if n_ok else np.nan
        final = candidate if meets else np.nan
        std = float(np.std(accepted, ddof=1)) if meets and n_ok >= 2 else np.nan
        candidate_values.append(candidate)
        final_values.append(final)
        final_stds.append(std)
        accepted_counts.append(n_ok)
        accepted_fold_ids.append(",".join(str(x) for x in accepted_ids))
        statuses.append(bool(meets))
        all_fold_means.append(float(np.mean(all_predictions)))

    out["n_ad_pass_models"] = accepted_counts
    out["min_ad_models_required"] = int(min_ad_models)
    out["ad_in_domain"] = statuses
    out["ad_status"] = ["IN_AD" if value else "OUT_OF_AD" for value in statuses]
    out["ad_accepted_folds"] = accepted_fold_ids
    out["ad_candidate_mean_logk"] = candidate_values
    out["all9_mean_logk_diagnostic"] = all_fold_means
    out["ensemble_pred_logk"] = final_values
    out["ensemble_std_logk"] = final_stds
    return out
