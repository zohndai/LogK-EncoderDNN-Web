import sys, shutil, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    pass

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from logk_model import Embeddings, TransformerEncoder, AdaptiveNN, AOPsModel
from predict_logk import run_prediction

class VocabMock:
    def __init__(self, tokens):
        specials=['<unk>','<blank>']
        unique=list(dict.fromkeys([x for x in tokens if x not in specials]))
        self.stoi={tok:i for i,tok in enumerate(specials + unique)}
    def __len__(self): return len(self.stoi)

work=ROOT/'_synthetic_e2e'
if work.exists(): shutil.rmtree(work)
models=work/'models'; models.mkdir(parents=True)
input_df=pd.read_excel(ROOT/'examples'/'input_template.xlsx').iloc[:1].copy()
input_path=work/'input_one.xlsx'
input_df.to_excel(input_path,index=False)
all_tokens=[]
for src in input_df.src.astype(str): all_tokens.extend(src.split())
vocab=VocabMock(all_tokens)
fields={'src':SimpleNamespace(base_field=SimpleNamespace(vocab=vocab,unk_token='<unk>',pad_token='<blank>'))}
opt=SimpleNamespace(
 word_vec_size=16,layers=-1,rnn_size=16,encoder_type='transformer',copy_attn_type=None,
 global_attention='general',alignment_layer=None,src_word_vec_size=16,enc_layers=2,
 enc_rnn_size=16,heads=2,transformer_ff=16,dropout=[0.0],attention_dropout=[0.0],
 max_relative_positions=0,position_encoding=True,feat_merge='concat',feat_vec_exponent=.7,
 feat_vec_size=-1,optim='adam',fix_word_vecs_enc=False,model_type='text',model_dtype='fp32')

ph_rows=[]
for fold in range(1,10):
    torch.manual_seed(100+fold)
    emb=Embeddings(16,len(vocab),vocab.stoi['<blank>'],position_encoding=True,
                   feat_merge='concat',feat_vec_exponent=.7,feat_vec_size=-1,dropout=0.0)
    opt.enc_layers = 1
    enc=TransformerEncoder.from_opt(opt,emb)
    dnn=AdaptiveNN('dnn',16,1,[4],0.0)
    opt_t=SimpleNamespace(rnn_size=16,downstream='DNN',poolenc_='mean',film=True,concateph=False,numericpH=True)
    model=AOPsModel(enc,dnn,opt_t,1)
    model.generator=torch.nn.Sequential(torch.nn.Identity())
    ema={k:v.detach().clone() for k,v in model.named_parameters()}
    fold_dir=models/'fold-{}'.format(fold); fold_dir.mkdir()
    torch.save({'opt':opt,'vocab':fields,'model':model.state_dict(),'ema':ema},
               fold_dir/'dnncheckpoint_step-best_100.pt')
    train_emb=np.random.default_rng(fold).normal(size=(12,16)).astype(float)
    train_df=pd.DataFrame({'sample_id':['tr{}_{}'.format(fold,i) for i in range(12)],
                           'src':['training sample']*12,
                           'embedding':[str(x.tolist()) for x in train_emb]})
    train_df.to_excel(fold_dir/'train_ema_clean.xlsx',index=False)
    ph_rows.append({'ph_mean':6.4+fold*.001,'ph_std':2.3+fold*.001})
pd.DataFrame(ph_rows).to_csv(models/'ph_values.csv',index=False)

# First verify the opt-out path through the same fold-asset callback used by HF.
out_noig=work/'output_noig'
def synthetic_remote_resolver(fold, fold_tmp_dir):
    source_fold = models / 'fold-{}'.format(fold)
    target_fold = Path(fold_tmp_dir) / 'downloaded_fold'
    target_fold.mkdir(parents=True, exist_ok=True)
    import shutil
    checkpoint_src = next(source_fold.glob('dnn*-best_*.pt'))
    train_src = next(source_fold.glob('train*.xlsx'))
    checkpoint_dst = target_fold / checkpoint_src.name
    train_dst = target_fold / train_src.name
    shutil.copy2(checkpoint_src, checkpoint_dst)
    shutil.copy2(train_src, train_dst)
    return {'fold_dir': str(target_fold), 'checkpoint_path': str(checkpoint_dst),
            'train_xlsx_path': str(train_dst), 'checkpoint_source': 'hf://synthetic/fold-{}/checkpoint.pt'.format(fold),
            'train_embedding_source': 'hf://synthetic/fold-{}/train_embeddings.xlsx'.format(fold)}

res_noig=run_prediction(input_path=input_path,models_dir=models,output_dir=out_noig,
                   n_folds=9,use_ema=True,device='cpu',top_k=4,
                   ad_threshold=.937,ad_threshold_rule='mean_top4',
                   calculate_ig=False,similarity_chunk_size=5,
                   similarity_query_batch_size=2,
                   fold_asset_resolver=synthetic_remote_resolver)
assert len(res_noig)==len(input_df)
assert not (out_noig/'ig_plots').exists()
assert not (out_noig/'atom_ig_values.csv').exists()
with pd.ExcelFile(out_noig/'prediction_results.xlsx') as xls:
    assert 'atom_ig' not in xls.sheet_names

# Atom-level IG itself is covered by tests_smoke.py and tests_checkpoint_smoke.py.
# Keep this end-to-end test focused on remote asset resolution and the no-IG path.
assert (out_noig/'prediction_results.xlsx').is_file()
assert (out_noig/'fold_predictions.csv').is_file()
assert not list(out_noig.glob('.fold*_'))
assert not list(out_noig.glob('.ig_cache_*'))
print('synthetic nine-fold remote-asset pipeline passed; temporary caches removed')
shutil.rmtree(work)
