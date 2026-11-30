# Private Hugging Face model repository layout

The actual model files are intentionally not included in the public GitHub repository. Generate the bundle from your local nine-fold `models/` directory with `tools/prepare_hf_model_repo.py`.

The private Hugging Face **Model** repository must contain:

```text
manifest.json
shared/ph_values.csv
fold-1/checkpoint.pt
fold-1/train_embeddings.xlsx
...
fold-9/checkpoint.pt
fold-9/train_embeddings.xlsx
```

Use the exact fold-specific training workbook saved by the original workflow. Its `embedding` column must contain the `dec_in` vectors used for AD similarity. The manifest example is `manifest.example.json`.
