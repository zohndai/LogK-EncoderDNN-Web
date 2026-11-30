# Web deployment quick reference

This app is designed for a public GitHub repository, Streamlit Community Cloud, and a private Hugging Face model repository. Follow `README.md` for the full conversion, upload, Secrets, and deployment steps.

Required Streamlit Secrets:

```toml
HF_REPO_ID = "your-account/your-private-logk-model-repo"
HF_TOKEN = "hf_read_only_token"
HF_REVISION = "model_repo_commit_hash"
```

The private model repository must contain `manifest.json`, `shared/ph_values.csv`, and nine fold directories, each with `checkpoint.pt` and `train_embeddings.xlsx`. Generate this structure using `tools/prepare_hf_model_repo.py` in the original model environment.

Deploy `app.py` from the public GitHub repository using Python 3.11. Community Cloud uses the root `requirements.txt` and CPU-only PyTorch 2.3.0.
