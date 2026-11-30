# Private model assets

Real checkpoints, `train*.xlsx` embedding workbooks, and `ph_values.csv` must not be committed to this public GitHub repository.

Prepare and upload them to a private Hugging Face model repository using `tools/prepare_hf_model_repo.py`. The deployed app downloads only the active fold at runtime.
