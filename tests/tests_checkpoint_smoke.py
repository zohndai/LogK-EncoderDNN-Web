import sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from logk_model import Embeddings, TransformerEncoder, AdaptiveNN, AOPsModel, LogKFoldModel

class VocabMock:
    def __init__(self):
        self.stoi={"<unk>":0,"<blank>":1,"C":2,"O":3,"(":4,")":5,".":6,"[O]":7,"S":8,"=":9,"_":10,"5":11,"0":12,"<":13,">":14}
    def __len__(self): return len(self.stoi)

vocab=VocabMock()
fields={"src":SimpleNamespace(base_field=SimpleNamespace(vocab=vocab,unk_token="<unk>",pad_token="<blank>"))}
opt=SimpleNamespace(
    word_vec_size=16, layers=-1, rnn_size=16, encoder_type="transformer",
    copy_attn_type=None, global_attention="general", alignment_layer=None,
    src_word_vec_size=16, enc_layers=2, enc_rnn_size=16, heads=4,
    transformer_ff=32, dropout=[0.0], attention_dropout=[0.0],
    max_relative_positions=0, position_encoding=True, feat_merge="concat",
    feat_vec_exponent=0.7, feat_vec_size=-1, optim="adam",
    fix_word_vecs_enc=False, model_type="text", model_dtype="fp32",
)
emb=Embeddings(16,len(vocab),vocab.stoi["<blank>"],position_encoding=True,feat_merge="concat",feat_vec_exponent=.7,feat_vec_size=-1,dropout=0.0)
enc=TransformerEncoder.from_opt(opt,emb)
dnn=AdaptiveNN("dnn",16,1,[12],0.0)
model_opt=SimpleNamespace(rnn_size=16,downstream="DNN",poolenc_="mean",film=True,concateph=False,numericpH=True)
model=AOPsModel(enc,dnn,model_opt,1)
model.generator=torch.nn.Sequential(torch.nn.Identity())
ema={k:v.detach().clone() for k,v in model.named_parameters()}
checkpoint={"format":"logk_encoder_dnn_web_v1", "opt":vars(opt),
            "vocab":{"itos":[tok for tok, idx in sorted(vocab.stoi.items(), key=lambda item:item[1])],
                     "unk_token":"<unk>", "pad_token":"<blank>"},
            "model":model.state_dict(),"ema":ema}
path=ROOT/'_synthetic_fold.pt'
torch.save(checkpoint,path)
loaded=LogKFoldModel(path,device='cpu',use_ema=True,poolenc='mean',film=True,numeric_ph=True,concatenate_ph=False,dnn_dropout=0.0)
tokens=["C","C","(","O",")",".","[O]","S","(","=","O",")","O",">","<","_","5","0","0"]
pred=loaded.predict(tokens,0.25)
assert isinstance(pred['prediction'],float)
assert pred['embedding'].shape==(16,)
ig,unknown=loaded.integrated_gradients(tokens,0.25,pollutant_token_count=5,steps=4)
assert ig.shape==(len(tokens),)
path.unlink()
print('synthetic checkpoint load/predict/IG passed')
