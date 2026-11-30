import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from logk_model import Embeddings, TransformerEncoder, AdaptiveNN, AOPsModel
from ig_visualization import atom_level_ig, draw_atom_ig

# Minimal architecture forward and integrated-gradient path, without real checkpoint.
emb = Embeddings(
    word_vec_size=16, word_vocab_size=32, word_padding_idx=1,
    position_encoding=True, feat_merge="concat", feat_vec_exponent=0.7,
    feat_vec_size=-1, dropout=0.0, sparse=False, fix_word_vecs=False,
)
enc_opt = SimpleNamespace(
    enc_layers=2, enc_rnn_size=16, heads=4, transformer_ff=32,
    dropout=[0.0], attention_dropout=[0.0], max_relative_positions=0,
)
encoder = TransformerEncoder.from_opt(enc_opt, emb)
dnn = AdaptiveNN("dnn", 16, 1, [12], 0.0)
opt = SimpleNamespace(rnn_size=16, downstream="DNN", poolenc_="mean", film=True, concateph=False, numericpH=True)
model = AOPsModel(encoder, dnn, opt, n_cond_f=1).eval()
src = torch.tensor([2,3,4,5,6], dtype=torch.long).view(-1,1,1)
lengths = torch.tensor([5], dtype=torch.long)
ph = torch.tensor([[0.2]], dtype=torch.float32)
out, _, dec_in, interp, delta, ec = model(src, None, lengths, ph, istrain=False)
assert out["mean"].shape == (1,1)
assert dec_in.shape == (1,16)
base = emb.emb_luts(src).detach().clone()
base[:2] = 0
out2, _, _, interp, delta, _ = model(src, None, lengths, ph, istrain=False, baseline_emb=base, alpha=0.5)
grad = torch.autograd.grad(out2["mean"].sum(), interp)[0]
assert grad.shape == base.shape

# IG atom alignment and SVG output.
tokens = "C C ( O ) . [O] S ( = O ) O > < _ 5 0 0".split()
smiles, mol, atom_ig, atom_positions = atom_level_ig(tokens, np.arange(len(tokens), dtype=float))
assert smiles == "CC(O)"
assert len(atom_ig) == mol.GetNumAtoms()
out_svg = ROOT / "_smoke_ig.svg"
draw_atom_ig(smiles, atom_ig, out_svg)
assert out_svg.exists() and out_svg.stat().st_size > 100
out_svg.unlink()

print("smoke tests passed")
