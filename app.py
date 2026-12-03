# -*- coding: utf-8 -*-
"""Public Streamlit web interface for the nine-fold Encoder-DNN log-k model."""
from __future__ import print_function

import io
import os
import shutil
import tempfile
import threading
import zipfile
from pathlib import Path

# Set conservative numerical-library thread limits before importing torch/numpy.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_ketcher import st_ketcher
import torch

from predict_logk import run_prediction, resolve_fold_dir, resolve_checkpoint, resolve_training_xlsx
from hf_model_assets import download_shared_assets, make_fold_asset_resolver
from web_utils import load_ros_mapping, prepare_prediction_rows, apply_ad_filtered_ensemble, tokenize_smiles

st.set_page_config(page_title="Oxidation Log-k Predictor", page_icon="⚗️", layout="wide")


def _setting_value(name, default=""):
    try:
        value = st.secrets.get(name, os.environ.get(name, default))
    except Exception:
        value = os.environ.get(name, default)
    if value is None:
        return default
    return str(value).strip()


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(_setting_value("LOGK_MODELS_DIR", str(BASE_DIR / "models")))
ROS_MAPPING_FILE = Path(_setting_value("LOGK_ROS_MAPPING", str(BASE_DIR / "config" / "ros_mapping.csv")))
DEVICE = _setting_value("LOGK_DEVICE", "cpu") or "cpu"
USE_EMA = _setting_value("LOGK_USE_EMA", "true").lower() in ("1", "true", "yes")
MAX_BATCH_ROWS = int(_setting_value("LOGK_MAX_BATCH_ROWS", "20"))
MAX_UPLOAD_MB = int(_setting_value("LOGK_MAX_UPLOAD_MB", "10"))
MAX_BATCH_IG_ROWS = int(_setting_value("LOGK_MAX_BATCH_IG_ROWS", "3"))
INFERENCE_LOCK = threading.Lock()

# Streamlit Community Cloud is CPU-only for this application. Keep BLAS/PyTorch
# thread counts low to reduce contention on the shared free-tier CPU allocation.
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    pass


def _secret_value(name, default=""):
    return _setting_value(name, default)


def _hf_settings():
    return {
        "repo_id": _secret_value("HF_REPO_ID"),
        "token": _secret_value("HF_TOKEN"),
        "revision": _secret_value("HF_REVISION", "main") or "main",
    }


def _model_source_status():
    settings = _hf_settings()
    if settings["repo_id"] or settings["token"]:
        missing = []
        if not settings["repo_id"]:
            missing.append("HF_REPO_ID")
        if not settings["token"]:
            missing.append("HF_TOKEN")
        return missing, "huggingface", settings
    # Local model mode is retained for development. Community Cloud deployment
    # should use the private Hugging Face repository configured in Secrets.
    missing = _models_status(MODELS_DIR)
    return missing, "local", settings


def _models_status(models_dir):
    missing = []
    if not (models_dir / "ph_values.csv").is_file():
        missing.append("models/ph_values.csv")
    for fold in range(1, 10):
        try:
            folder = resolve_fold_dir(models_dir, fold)
            resolve_checkpoint(folder)
            resolve_training_xlsx(folder)
        except Exception as exc:
            missing.append("Fold {}: {}".format(fold, exc))
    return missing


def _read_uploaded_table(uploaded):
    suffix = Path(uploaded.name).suffix.lower()
    payload = uploaded.getvalue()
    if len(payload) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError("Upload exceeds {} MB limit".format(MAX_UPLOAD_MB))
    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(payload))
    if suffix == ".xlsx":
        return pd.read_excel(io.BytesIO(payload), engine="openpyxl")
    raise ValueError("Only .csv and .xlsx batch files are supported")


def _validate_pollutant_smiles(smiles):
    """Validate and canonicalize a user-drawn or manually entered SMILES."""
    from rdkit import Chem

    candidate = str(smiles or "").strip()
    if not candidate:
        return False, "", "Draw a pollutant structure or enter a SMILES string."

    try:
        mol = Chem.MolFromSmiles(candidate, sanitize=True)
    except Exception as exc:
        return False, "", "RDKit could not parse this SMILES: {}".format(exc)

    if mol is None:
        return False, "", "Invalid SMILES or chemically invalid molecular structure. Please correct the drawing or SMILES."

    try:
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception as exc:
        return False, "", "RDKit could not canonicalize this structure: {}".format(exc)

    if not canonical:
        return False, "", "The molecular structure produced an empty SMILES string."
    return True, canonical, ""


def _run_request(prepared_df, threshold, min_ad_models, calculate_ig, ig_steps):
    """Run nine folds serially; download only the active fold from private HF."""
    if not INFERENCE_LOCK.acquire(False):
        raise RuntimeError("Another prediction job is running. Please wait and retry.")
    work_dir = Path(tempfile.mkdtemp(prefix="logk_web_request_"))
    try:
        input_path = work_dir / "input.csv"
        output_dir = work_dir / "output"
        local_models_dir = work_dir / "models"
        local_models_dir.mkdir(parents=True, exist_ok=True)
        model_input = prepared_df[["sample_id", "src", "ph", "smiles", "ros", "oxidant_smiles"]].copy()
        model_input.to_csv(input_path, index=False)

        settings = _hf_settings()
        if settings["repo_id"] or settings["token"]:
            if not settings["repo_id"] or not settings["token"]:
                raise RuntimeError("Both HF_REPO_ID and HF_TOKEN must be configured in Streamlit Secrets.")
            shared_cache = work_dir / "hf_shared_cache"
            manifest, ph_values_path = download_shared_assets(
                repo_id=settings["repo_id"],
                token=settings["token"],
                revision=settings["revision"],
                cache_dir=shared_cache,
            )
            shutil.copy2(str(ph_values_path), str(local_models_dir / "ph_values.csv"))
            fold_asset_resolver = make_fold_asset_resolver(
                repo_id=settings["repo_id"],
                token=settings["token"],
                revision=settings["revision"],
                manifest=manifest,
            )
        else:
            # Local development fallback; production Community Cloud should use HF.
            local_models_dir = MODELS_DIR
            fold_asset_resolver = None

        progress_text = io.StringIO()
        import contextlib
        with contextlib.redirect_stdout(progress_text):
            raw_predictions = run_prediction(
                input_path=str(input_path),
                models_dir=str(local_models_dir),
                output_dir=str(output_dir),
                n_folds=9,
                use_ema=USE_EMA,
                device=DEVICE,
                top_k=4,
                ad_threshold=float(threshold),
                ad_threshold_rule="mean_top4",
                calculate_ig=bool(calculate_ig),
                ig_steps=int(ig_steps),
                similarity_chunk_size=256,
                similarity_query_batch_size=2,
                fold_asset_resolver=fold_asset_resolver,
            )
        # Fail closed if the configured oxidant/pH source tokens are absent from
        # any fold vocabulary. Pollutant OOV tokens are retained as diagnostics,
        # but a missing ROS/condition token invalidates the requested system input.
        for row_idx, input_row in prepared_df.reset_index(drop=True).iterrows():
            required_tokens = set(tokenize_smiles(input_row["oxidant_smiles"]) + [">", "<", "_"] + list(str(input_row["ph_token"])))
            pred_row = raw_predictions.iloc[row_idx]
            for fold in range(1, 10):
                unknown_text = str(pred_row.get("fold{}_unknown_tokens".format(fold), "") or "")
                unknown_tokens = set(x for x in unknown_text.split(";") if x)
                missing_condition_tokens = sorted(required_tokens.intersection(unknown_tokens))
                if missing_condition_tokens:
                    raise ValueError(
                        "ROS/pH tokens are not present in Fold {} vocabulary for sample {!r}: {}. "
                        "Check config/ros_mapping.csv against the training cano_ros and source format.".format(
                            fold, input_row["sample_id"], missing_condition_tokens
                        )
                    )

        final_predictions = apply_ad_filtered_ensemble(raw_predictions, min_ad_models=min_ad_models, n_folds=9)
        final_predictions["ad_threshold"] = float(threshold)
        final_predictions["ad_threshold_rule"] = "mean_top4"
        fold_csv = output_dir / "fold_predictions.csv"
        original_workbook = output_dir / "prediction_results.xlsx"
        fold_metadata = pd.DataFrame()
        if original_workbook.is_file():
            try:
                fold_metadata = pd.read_excel(original_workbook, sheet_name="fold_metadata")
            except Exception:
                fold_metadata = pd.DataFrame()
        fold_details = pd.read_csv(fold_csv) if fold_csv.is_file() else pd.DataFrame()
        if not fold_details.empty:
            accepted_map = final_predictions.set_index("sample_id")["ad_accepted_folds"].to_dict()
            fold_details["accepted_for_ensemble"] = [
                str(row.fold) in str(accepted_map.get(str(row.sample_id), "")).split(",")
                for row in fold_details.itertuples()
            ]

        # Replace the unfiltered ensemble exported by the legacy CLI with the
        # AD-filtered ensemble used by this web application.
        final_predictions.to_csv(output_dir / "prediction_results.csv", index=False)
        with pd.ExcelWriter(output_dir / "prediction_results.xlsx", engine="openpyxl") as writer:
            final_predictions.to_excel(writer, sheet_name="predictions", index=False)
            fold_details.to_excel(writer, sheet_name="fold_predictions", index=False)
            if not fold_metadata.empty:
                fold_metadata.to_excel(writer, sheet_name="fold_metadata", index=False)
            if (output_dir / "atom_ig_values.csv").is_file():
                pd.read_csv(output_dir / "atom_ig_values.csv").to_excel(writer, sheet_name="atom_ig", index=False)
        metadata_path = output_dir / "run_metadata.json"
        if metadata_path.is_file():
            import json
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["ensemble"] = "mean of AD-passing fold predictions; final value emitted only when min_ad_models is met"
            metadata["web_ad_threshold"] = float(threshold)
            metadata["web_min_ad_models"] = int(min_ad_models)
            metadata["web_ad_threshold_rule"] = "mean_top4"
            metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ("prediction_results.csv",  "fold_predictions.csv"): #"prediction_results.xlsx", "atom_ig_values.csv", "run_metadata.json"
                file_path = output_dir / name
                if file_path.is_file():
                    archive.write(str(file_path), arcname=name)
            ig_root = output_dir / "ig_plots"
            if ig_root.is_dir():
                for file_path in ig_root.rglob("*.svg"):
                    archive.write(str(file_path), arcname=str(Path("ig_plots") / file_path.relative_to(ig_root)))
        zip_bytes = zip_buffer.getvalue()

        ig_svgs = {}
        ig_sample_map = {}
        ig_root = output_dir / "ig_plots"
        if calculate_ig and ig_root.is_dir():
            for sample_folder in ig_root.iterdir():
                if sample_folder.is_dir():
                    ig_sample_map[sample_folder.name] = sample_folder.name
            # A single prediction can display its ten SVGs immediately. For a batch,
            # keep figures only in the ZIP and load the selected sample on demand.
            if len(final_predictions) == 1 and ig_sample_map:
                folder_name = next(iter(ig_sample_map.keys()))
                ig_svgs[folder_name] = {}
                for svg_path in sorted((ig_root / folder_name).glob("*.svg")):
                    ig_svgs[folder_name][svg_path.name] = svg_path.read_text(encoding="utf-8")

        return {
            "predictions": final_predictions,
            "fold_details": fold_details,
            "ig_svgs": ig_svgs,
            "ig_sample_map": ig_sample_map,
            "zip_bytes": zip_bytes,
            "log": progress_text.getvalue(),
            "calculate_ig": bool(calculate_ig),
        }
    finally:
        shutil.rmtree(str(work_dir), ignore_errors=True)
        INFERENCE_LOCK.release()
        import gc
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


def _render_input_structure_box(pollutant_smiles, oxidant_name, oxidant_smiles):
    """Display the submitted pollutant and oxidant structures in one box."""
    from rdkit import Chem
    from rdkit.Chem import Draw

    st.subheader("Input molecular structures")
    with st.container(border=True):
        pollutant_col, oxidant_col = st.columns(2)
        with pollutant_col:
            st.markdown("**Pollutant**")
            pollutant_mol = Chem.MolFromSmiles(str(pollutant_smiles))
            if pollutant_mol is None:
                st.warning("The pollutant structure could not be rendered.")
            else:
                st.image(Draw.MolToImage(pollutant_mol, size=(480, 320)), use_container_width=True)
            st.caption("SMILES: {}".format(pollutant_smiles))

        with oxidant_col:
            st.markdown("**Oxidant: {}**".format(oxidant_name))
            oxidant_mol = Chem.MolFromSmiles(str(oxidant_smiles))
            unsanitized = False
            if oxidant_mol is None:
                # Some radical oxidant encodings are valid model inputs but fail
                # RDKit sanitization; try a display-only unsanitized parse.
                oxidant_mol = Chem.MolFromSmiles(str(oxidant_smiles), sanitize=False)
                unsanitized = oxidant_mol is not None
            if oxidant_mol is None:
                st.warning("RDKit could not render this oxidant SMILES; the configured SMILES is shown below.")
            else:
                st.image(Draw.MolToImage(oxidant_mol, size=(480, 320)), use_container_width=True)
                if unsanitized:
                    st.caption("Structure rendered without RDKit sanitization; the original model-input SMILES is retained.")
            st.caption("SMILES: {}".format(oxidant_smiles))


def _render_single_result(result, sample_id):
    predictions = result["predictions"]
    st.info("Reference temperature: 25 °C.")
    row = predictions.iloc[0]
    in_ad = bool(row["ad_in_domain"])
    accepted = int(row["n_ad_pass_models"])
    final_value = row["ensemble_pred_logk"]
    col1, col2, col3 = st.columns(3)
    with col1:
        if in_ad:
            st.metric("AD-filtered ensemble log k", "{:.5f}".format(float(final_value)))
        elif pd.notna(row["ad_candidate_mean_logk"]):
            st.metric("Candidate mean log k (not AD-qualified)", "{:.5f}".format(float(row["ad_candidate_mean_logk"])))
        else:
            st.metric("AD-filtered ensemble log k", "Unavailable")
    with col2:
        st.metric("AD-passing submodels", "{}/9".format(accepted))
    with col3:
        st.metric("Required minimum", "{} / 9".format(int(row["min_ad_models_required"])))
    if in_ad:
        st.success("In applicability domain: the minimum number of AD-passing submodels is satisfied.")
    else:
        st.warning("Outside the requested ensemble AD criterion: insufficient AD-passing submodels. The candidate mean is diagnostic only, not the final accepted prediction.")

    st.caption("AD score = mean of the four nearest training-embedding cosine similarities; threshold = {:.3f}.".format(float(row.get("ad_threshold", 0.937))))
    fold_cols = []
    for fold in range(1, 10):
        fold_cols.append({
            "Fold": fold,
            "Predicted log k": row.get("fold{}_pred_logk".format(fold)),
            "Top-4 mean cosine": row.get("fold{}_top4_mean_cosine".format(fold)),
            "Top-4 cosine values": ", ".join("{:.4f}".format(float(row.get("fold{}_top4_cosine_{}".format(fold, rank), float("nan")))) for rank in range(1, 5)),
            "AD score": row.get("fold{}_ad_score".format(fold)),
            "AD pass": bool(row.get("fold{}_ad_pass".format(fold))),
            "Used in ensemble": fold in [int(x) for x in str(row["ad_accepted_folds"]).split(",") if x],
            "Unknown tokens": row.get("fold{}_unknown_tokens".format(fold), ""),
        })
    st.subheader("Nine-fold model details")
    st.dataframe(pd.DataFrame(fold_cols), use_container_width=True, hide_index=True)
    st.download_button(
        "Download this prediction and IG bundle",
        data=result["zip_bytes"],
        file_name="logk_single_prediction_bundle.zip",
        mime="application/zip",
    )

    if result["calculate_ig"]:
        folder_key = next(iter(result["ig_svgs"].keys()), None)
        if folder_key:
            st.subheader("Atom-level Integrated Gradients")
            svgs = result["ig_svgs"][folder_key]
            fold_names = ["ig_fold_{}.svg".format(i) for i in range(1, 10)] + ["ig_mean_9fold.svg"]
            for start in range(0, len(fold_names), 2):
                cols = st.columns(2)
                for col, name in zip(cols, fold_names[start:start + 2]):
                    if name in svgs:
                        with col:
                            st.markdown("**{}**".format(name.replace(".svg", "").replace("_", " ")))
                            components.html(svgs[name], height=560, scrolling=False)


def _render_batch_results(result):
    pred = result["predictions"].copy()
    st.subheader("Batch prediction results")
    st.info("Reference temperature: 25 °C.")
    display_cols = [c for c in ["sample_id", "smiles", "ph", "ros", "ensemble_pred_logk", "ad_in_domain", "n_ad_pass_models", "ad_accepted_folds", "ad_candidate_mean_logk"] if c in pred.columns]
    st.dataframe(pred[display_cols], use_container_width=True, hide_index=True)
    st.download_button(
        "Download complete results (CSV)",
        data=pred.to_csv(index=False).encode("utf-8-sig"),
        file_name="logk_predictions_ad_filtered.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download complete results and IG figures (ZIP)",
        data=result["zip_bytes"],
        file_name="logk_prediction_bundle.zip",
        mime="application/zip",
    )
    if result["calculate_ig"] and result["ig_sample_map"]:
        st.subheader("Inspect atom-level IG for a batch sample")
        sample_options = pred["sample_id"].astype(str).tolist()
        selected = st.selectbox("Select sample", sample_options)
        safe = re_safe_sample_id(selected)
        fold_names = ["ig_fold_{}.svg".format(i) for i in range(1, 10)] + ["ig_mean_9fold.svg"]
        with zipfile.ZipFile(io.BytesIO(result["zip_bytes"]), "r") as archive:
            for start in range(0, len(fold_names), 2):
                cols = st.columns(2)
                for col, name in zip(cols, fold_names[start:start + 2]):
                    archive_name = "ig_plots/{}/{}".format(safe, name)
                    if archive_name in archive.namelist():
                        svg_text = archive.read(archive_name).decode("utf-8")
                        with col:
                            st.markdown("**{}**".format(name.replace(".svg", "").replace("_", " ")))
                            components.html(svg_text, height=560, scrolling=False)


def re_safe_sample_id(value):
    import re
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return name or "sample"


def _render_research_intro():
    """Render a concise research overview and practical instructions."""
    st.markdown(
        "This tool provides data-driven estimates of **second-order reaction rate constants (log k)** "
        "for organic micropollutants under supported oxidation systems and pH conditions. "
        "The underlying workflow combines molecular-structure and reaction-condition information "
        "with a nine-fold Encoder-DNN ensemble, then evaluates each fold against its own training-set "
        "embedding space before reporting an applicability-domain-filtered prediction."
    )
    with st.expander("Research overview and how to use this predictor", expanded=True):
        st.markdown("**Research overview**")
        st.write(
            "Nine independently trained Encoder-DNN models predict log k for the selected pollutant, "
            "oxidation system (ROS), and pH. For each fold, the query embedding is compared with "
            "embeddings from that fold's training set. This fold-specific comparison is used to assess "
            "whether the query is sufficiently represented by the model's training domain."
        )
        left, right = st.columns(2)
        with left:
            st.markdown("**Single prediction**")
            st.markdown("""1. Select an oxidation system (ROS).
2. Draw the pollutant in the Ketcher editor, or switch to the manual SMILES input as a backup. The structure is validated and canonicalized with RDKit before prediction. Enter the pH.
3. Set the AD cosine threshold and the minimum number of folds that must pass AD.
4. Optionally enable atom-level Integrated Gradients (IG) to inspect the nine fold-specific attribution maps and their mean.
5. Select **Predict log k**.
""")
        with right:
            st.markdown("**Batch prediction**")
            st.markdown("""1. Download the CSV template or prepare a CSV/XLSX file with `smiles`, `ph`, and `ros` columns.
2. Optionally include a `sample_id` column.
3. Upload the file and review the input preview.
4. Select **Run batch prediction** and download the prediction table and result bundle.
""")
        st.markdown("**How the AD-filtered ensemble is reported**")
        st.write(
            "For each fold, the AD score is the mean cosine similarity of the four nearest training-set "
            "embeddings. A fold passes when its score is greater than or equal to the selected threshold. "
            "The final log k is the arithmetic mean of predictions from AD-passing folds, and is reported "
            "as the accepted ensemble prediction only when the number of passing folds reaches the "
            "user-defined minimum. Otherwise, the sample is flagged as outside the requested AD criterion."
        )
        st.caption(
            "IG is optional and off by default. Model outputs are estimates, not experimental measurements; "
            "AD screening indicates similarity to the model's training representation, not proof of chemical validity."
        )


def main():
    st.title("Oxidation Log-k Predictor")
    _render_research_intro()

    # Optional password gate. Leave APP_ACCESS_PASSWORD unset for an open site.
    access_password = _secret_value("APP_ACCESS_PASSWORD", "")
    if access_password:
        supplied = st.sidebar.text_input("Access password", type="password")
        if supplied != access_password:
            st.info("Enter the site access password to continue.")
            st.stop()

    try:
        ros_mapping = load_ros_mapping(ROS_MAPPING_FILE)
    except Exception as exc:
        st.error("Cannot load ROS mapping: {}".format(exc))
        st.stop()
    if not ros_mapping:
        st.error("No ROS systems are enabled. Check config/ros_mapping.csv.")
        st.stop()

    with st.sidebar:
        st.header("Prediction settings")
        ad_threshold = st.number_input("AD cosine threshold", min_value=0.0, max_value=1.0, value=0.937, step=0.001, format="%.3f")
        min_ad_models = st.number_input("Minimum AD-passing submodels", min_value=1, max_value=9, value=9, step=1)
        calculate_ig = st.checkbox("Calculate atom-level IG", value=False)
        calculate_ig = False
        ig_steps = st.number_input("IG integration steps", min_value=10, max_value=500, value=100, step=10, disabled=not calculate_ig)
        calculate_ig = False
        st.caption("Final log-k is the mean of AD-passing fold models, only when their count reaches the minimum above.")
        st.caption("AD score rule: mean Top-4 cosine similarity. IG is off by default.")
        st.divider()
        st.header("Server model status")
        missing, model_source, hf_settings = _model_source_status()
        if missing:
            st.error("Model repository is not configured.")
            st.caption("Set HF_REPO_ID and HF_TOKEN in Streamlit Community Cloud Secrets.")
            with st.expander("Missing configuration"):
                for item in missing:
                    st.write(item)
        elif model_source == "huggingface":
            st.success("Private Hugging Face model repository configured.")
            # st.caption("Repository: {} | Revision: {}".format(hf_settings["repo_id"], hf_settings["revision"]))
        else:
            st.success("Local nine-fold model bundle detected (development mode).")
        st.caption("Device: {} ".format(DEVICE)) #USE_EMA
        st.caption("Maximum batch rows: {} | Maximum upload: {} MB".format(MAX_BATCH_ROWS, MAX_UPLOAD_MB))

    if missing:
        st.warning("The interface is available, but prediction is disabled until the private Hugging Face repository is configured in Streamlit Secrets.")

    tabs = st.tabs(["Single prediction", "Batch prediction"])
    with tabs[0]:
        st.subheader("Predict one pollutant")
        ros_labels = list(ros_mapping.keys())
        ros_choice = st.selectbox(
            "Oxidation system (ROS)", ros_labels,
            format_func=lambda x: "{} ({})".format(ros_mapping[x]["display_name"], x),
            key="single_ros",
        )
        input_mode = st.radio(
            "Pollutant input method",
            ["Draw molecule (recommended)", "Enter SMILES (backup)"],
            horizontal=True,
            key="pollutant_input_mode",
        )
        if input_mode == "Draw molecule (recommended)":
            st.caption("Draw the pollutant structure below, then click Apply in the editor.")
            ketcher_smiles = st_ketcher(
                value=st.session_state.get("pollutant_ketcher_smiles", ""),
                height=420,
                molecule_format="SMILES",
                key="pollutant_ketcher_editor",
            )
            if ketcher_smiles is not None:
                st.session_state["pollutant_ketcher_smiles"] = str(ketcher_smiles).strip()
            input_smiles = st.session_state.get("pollutant_ketcher_smiles", "")
        else:
            input_smiles = st.text_input(
                "Pollutant SMILES (backup input)",
                placeholder="e.g. CCO",
                key="pollutant_manual_smiles",
            )

        smiles_is_valid, canonical_smiles, smiles_error = _validate_pollutant_smiles(input_smiles)
        if smiles_is_valid:
            st.success("Valid molecular structure. Canonical SMILES:")
            st.code(canonical_smiles, language=None)
        elif str(input_smiles or "").strip():
            st.error(smiles_error)
        else:
            st.info("Draw a pollutant structure or switch to manual SMILES input.")

        with st.form("single_prediction_form"):
            ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
            submitted = st.form_submit_button(
                "Predict log k",
                disabled=bool(missing) or not smiles_is_valid,
            )
        if submitted:
            st.session_state.pop("single_input_structures", None)
            try:
                # Only the RDKit-validated canonical SMILES enters the prediction pipeline.
                prepared = prepare_prediction_rows(pd.DataFrame([{
                    "sample_id": "single_sample", "smiles": canonical_smiles, "ph": ph, "ros": ros_choice
                }]), ros_mapping)
                st.session_state["single_input_structures"] = {
                    "pollutant_smiles": prepared.iloc[0]["smiles"],
                    "oxidant_name": ros_mapping[ros_choice]["display_name"],
                    "oxidant_smiles": prepared.iloc[0]["oxidant_smiles"],
                }
                with st.spinner("Running nine-fold prediction and AD screening. This may take several minutes..."):
                    result = _run_request(prepared, ad_threshold, int(min_ad_models), calculate_ig, int(ig_steps))
                st.session_state["single_result"] = result
            except Exception as exc:
                st.error("Prediction failed: {}".format(exc))
        if "single_input_structures" in st.session_state:
            structure_info = st.session_state["single_input_structures"]
            _render_input_structure_box(
                structure_info["pollutant_smiles"],
                structure_info["oxidant_name"],
                structure_info["oxidant_smiles"],
            )
        if "single_result" in st.session_state:
            _render_single_result(st.session_state["single_result"], "single_sample")

    with tabs[1]:
        st.subheader("Batch prediction")
        template = pd.DataFrame([
            {"sample_id": "sample_001", "smiles": "CCO", "ph": 7.0, "ros": "oh"},
            {"sample_id": "sample_002", "smiles": "c1ccccc1", "ph": 6.5, "ros": "so4"},
        ])
        st.download_button("Download batch input template", template.to_csv(index=False).encode("utf-8-sig"), "logk_batch_template.csv", "text/csv")
        uploaded = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"], key="batch_upload")
        if uploaded is not None:
            try:
                batch_df = _read_uploaded_table(uploaded)
                st.write("Input preview")
                st.dataframe(batch_df.head(10), use_container_width=True, hide_index=True)
                if len(batch_df) > MAX_BATCH_ROWS:
                    st.error("This upload has {} rows; server limit is {}. Split the file into smaller batches.".format(len(batch_df), MAX_BATCH_ROWS))
                elif calculate_ig and len(batch_df) > MAX_BATCH_IG_ROWS:
                    st.warning("Batch IG is resource-intensive. When IG is enabled, limit each batch to {} rows or fewer.".format(MAX_BATCH_IG_ROWS))
                else:
                    if st.button("Run batch prediction", disabled=bool(missing)):
                        prepared = prepare_prediction_rows(batch_df, ros_mapping)
                        with st.spinner("Running nine-fold prediction for {} samples...".format(len(prepared))):
                            result = _run_request(prepared, ad_threshold, int(min_ad_models), calculate_ig, int(ig_steps))
                        st.session_state["batch_result"] = result
            except Exception as exc:
                st.error("Batch input error: {}".format(exc))
        if "batch_result" in st.session_state:
            _render_batch_results(st.session_state["batch_result"])

    st.divider()
    st.caption("Model outputs are data-driven estimates, not experimental measurements")


if __name__ == "__main__":
    main()
