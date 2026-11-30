# Model bundle preparation

`prepare_hf_model_repo.py` must be run in the original environment that can load the legacy checkpoints (the original Python 3.8 / PyTorch 1.8.2 / torchtext 0.4.0 environment). It converts the checkpoint container to a web-safe format without retraining or changing model tensors, copies each fold's matching `train*.xlsx`, copies the shared `ph_values.csv`, and writes `manifest.json`.

The script can stage a local folder or upload it to a private Hugging Face Model repository. Use a Hugging Face **write** token only for this one-time upload; the Streamlit app must use a separate **read-only** token stored in Streamlit Secrets.
