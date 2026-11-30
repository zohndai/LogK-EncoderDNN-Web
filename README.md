# Encoder-DNN Log-k Predictor — Streamlit Community Cloud

A public Streamlit application for single and batch prediction using the nine-fold Encoder-DNN log-k ensemble. Application code is public on GitHub; model checkpoints, fold-specific training embedding workbooks, and pH scaling parameters are kept in a **private Hugging Face model repository**.

## 1. Architecture

- **GitHub (public):** application code, inference engine, ROS mapping, tests, and deployment instructions.
- **Streamlit Community Cloud:** runs the CPU-only web application.
- **Hugging Face Hub (private):** stores the nine converted checkpoints, nine `train*.xlsx` embedding workbooks, `ph_values.csv`, and `manifest.json`.
- **Streamlit Secrets:** stores the Hugging Face repository ID and a read-only Hugging Face token. No token or model binary belongs in GitHub.

The app downloads the shared manifest and pH scaler once per request. It then downloads only the current fold's checkpoint and training workbook, runs model prediction/optional IG, unloads the model, runs the isolated similarity worker, and deletes that fold's temporary Hugging Face cache before moving to the next fold.

## 2. Features

- Single pollutant prediction from SMILES, pH, and ROS.
- Batch prediction from CSV/XLSX.
- Configurable AD threshold (default `0.937`).
- Configurable minimum number of AD-passing fold models (default `9`).
- Final log-k is the arithmetic mean of **only AD-passing fold predictions**, and is emitted only if the number of passing folds meets the selected minimum.
- Optional atom-level Integrated Gradients (default off): nine fold-specific SVGs plus one nine-fold mean SVG.
- Top-4 cosine similarity is computed from each fold's query `dec_in` embedding and that fold's `train*.xlsx` `embedding` column.
- Similarity runs in a separate Python process that does not import PyTorch, avoiding the Windows duplicate OpenMP runtime problem and keeping model/similarity phases separate.
- One server-side inference lock prevents simultaneous requests from loading multiple fold models.

## 3. Important compatibility step: convert the original checkpoints

The original local checkpoints were created in the legacy Python 3.8 / PyTorch 1.8.2 / torchtext 0.4.0 environment. Streamlit Community Cloud should use a currently supported Python version; this repository targets **Python 3.11 + CPU PyTorch 2.3.0**.

Before uploading model assets, convert the original nine-fold bundle once in the original environment where the checkpoints can still be loaded:

```bash
python tools/prepare_hf_model_repo.py \
  --models-dir "D:/path/to/original/models" \
  --output-dir "./hf_model_bundle"
```

This creates a web-safe checkpoint format containing:

- model options as a plain dictionary;
- source vocabulary tokens and special-token names (no torchtext Field/Vocab pickle objects);
- the original model `state_dict`;
- the original EMA state;
- the original fold-specific training embedding workbook;
- the shared `ph_values.csv` and a nine-fold `manifest.json`.

The neural-network parameter names and tensor values are preserved; this conversion does **not** retrain the model. It only removes legacy Python object dependencies from the checkpoint container.

## 4. Create and upload the private Hugging Face model repository

1. Create a Hugging Face **Model** repository and set visibility to **Private**.
2. Create a Hugging Face write token locally. Do not put this token in GitHub or Streamlit Secrets.
3. In the original compatible local environment, install `huggingface_hub` if needed and set the write token as an environment variable.
4. Run:

```bash
# Windows PowerShell
$env:HF_WRITE_TOKEN = "hf_your_write_token"
python tools/prepare_hf_model_repo.py `
  --models-dir "D:/path/to/original/models" `
  --output-dir "./hf_model_bundle" `
  --repo-id "your-account/your-private-logk-model-repo" `
  --upload
```

Or prepare the bundle without uploading and upload `hf_model_bundle/` using the Hugging Face web interface.

Expected private repository structure:

```text
manifest.json
shared/
  ph_values.csv
fold-1/
  checkpoint.pt
  train_embeddings.xlsx
...
fold-9/
  checkpoint.pt
  train_embeddings.xlsx
```

Each `train_embeddings.xlsx` must be the matching fold's training workbook and contain the original `embedding` column (the `dec_in` embedding used by the existing AD calculation). Do not substitute `enc_embedding`.

After upload, copy the repository commit hash from Hugging Face. Pinning the app to this commit makes model versions reproducible.

## 5. Configure Streamlit Community Cloud Secrets

In Streamlit Community Cloud, open the deployed app's **Settings → Secrets** and add:

```toml
HF_REPO_ID = "your-account/your-private-logk-model-repo"
HF_TOKEN = "hf_your_read_only_token"
HF_REVISION = "the_huggingface_commit_hash"
LOGK_DEVICE = "cpu"
LOGK_USE_EMA = "true"
LOGK_MAX_BATCH_ROWS = "20"
LOGK_MAX_UPLOAD_MB = "10"
LOGK_MAX_BATCH_IG_ROWS = "3"
```

Use a separate Hugging Face token with **read-only access** to this private model repository. Do not use the write token used by the upload script. If your checkpoints do not contain EMA weights, set `LOGK_USE_EMA = "false"`. The example file `.streamlit/secrets.example.toml` is safe to commit because it contains placeholders only. Never commit `.streamlit/secrets.toml`.

Optional site password:

```toml
APP_ACCESS_PASSWORD = "a_long_random_password"
```

If omitted, the app is publicly accessible to anyone who has its Streamlit URL. The model files remain private, but public users can submit prediction requests.

## 6. Push this repository to public GitHub

Upload the **contents of this project directory** to the root of a new public GitHub repository. The root must contain `app.py` and `requirements.txt`:

```text
app.py
predict_logk.py
similarity_worker.py
hf_model_assets.py
logk_model.py
ig_visualization.py
web_utils.py
onmt/
config/
requirements.txt
.streamlit/config.toml
.streamlit/secrets.example.toml
```

The `.gitignore` excludes real checkpoints, training workbooks, pH scaler files, caches, outputs, and secrets. Review `git status` before pushing to ensure no private artifacts are staged.

## 7. Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ using GitHub.
2. Click **Create app** and select the public repository, branch, and `app.py` as the main file.
3. Open **Advanced settings** and select **Python 3.11**.
4. Deploy. The root `requirements.txt` installs CPU-only PyTorch and the web dependencies.
5. Open **App → Settings → Secrets** and add the Hugging Face values from section 5.
6. Reboot/redeploy the app after changing secrets if required.

Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## 8. Resource controls for the free Community Cloud instance

Community Cloud has shared resource limits, and apps can be stopped when they exceed the available allocation. The exact allocation is platform-managed and should not be treated as a guaranteed fixed RAM/CPU quota. The app therefore:

- forces CPU inference by default and limits PyTorch/BLAS threads to one;
- processes one request at a time;
- downloads one fold at a time;
- stores each fold's Hugging Face cache under that fold's temporary directory and removes it after similarity calculation;
- runs cosine similarity in a separate PyTorch-free subprocess;
- defaults to no IG;
- limits batch size to 20 rows and IG-enabled batch size to 3 rows by default;
- deletes request temporary directories after creating the download bundle.

These limits are conservative defaults, not proof that every model bundle will fit. The actual checkpoint sizes, training workbook sizes, CPU runtime, and peak RAM must be tested after the private model bundle is uploaded. If the app exceeds Community Cloud's resource limit, it may become slow or unavailable.

## 9. ROS mapping

`config/ros_mapping.csv` contains the enabled ROS-to-`cano_ros` strings currently verified in the existing project. Disabled entries must be filled using exact `cano_ros` strings from the training data before enabling them. Do not infer or canonicalize radical SMILES in the web app; the exact source tokens must match each fold's vocabulary.

## 10. Local development

For local development with the private Hugging Face repo, create `.streamlit/secrets.toml` from the example and use the same `HF_REPO_ID`, `HF_TOKEN`, and `HF_REVISION` keys. Then install `requirements.txt` in a Python 3.11 environment and run:

```bash
streamlit run app.py
```

The optional `LOGK_MODELS_DIR` fallback expects the same **web-safe converted checkpoint format** as the Hugging Face bundle. Original torchtext-pickled checkpoints must first be converted with `tools/prepare_hf_model_repo.py` in the legacy environment.

## 11. Validation status and limitations

- Source files are syntax-checked and utility tests are included.
- Hugging Face manifest parsing and per-fold asset download use the official `hf_hub_download` interface.
- No real nine-fold checkpoints or matching training workbooks were provided in the website source archive. Therefore, real checkpoint conversion, private repository upload, Streamlit Community Cloud deployment, and end-to-end prediction with the user's actual models remain to be performed.
- The app does not expose a model download endpoint. It only downloads private assets server-side using the read token stored in Streamlit Secrets.
