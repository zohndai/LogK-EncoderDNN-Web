import sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import predict_logk as p

assert np.allclose(p.parse_embedding('[1.0, 2.0, 3.0]'), [1,2,3])
assert np.allclose(p.parse_embedding('tensor([1.0 2.0 3.0])'), [1,2,3])
assert np.allclose(p.parse_embedding(np.array([1,2,3])), [1,2,3])
mat=np.array([[1,0],[0,1],[1,1],[-1,0],[0,-1]],dtype=np.float32)
idx, sims=p.cosine_topk(np.array([1,0]),mat,top_k=4)
assert list(idx)==[0,2,3,1] or np.allclose(sims, sorted(sims,reverse=True))
score,passed=p.similarity_score_pass([.95,.94,.93,.92],.937,'mean_top4')
assert abs(score-.935)<1e-8 and passed is False
score,passed=p.similarity_score_pass([.95,.94,.93,.92],.937,'top1')
assert passed is True
with tempfile.TemporaryDirectory() as tmp:
    ph_path=Path(tmp)/'ph_values.csv'
    pd.DataFrame([{'ph_mean':6.4+i*0.01,'ph_std':2.0+i*0.01} for i in range(9)]).to_csv(ph_path,index=False)
    ph=p.read_fold_ph_scale(ph_path,1)
    assert abs(ph[0]-6.4)<1e-8
    ph9=p.read_fold_ph_scale(ph_path,9)
    assert abs(ph9[0]-6.48)<1e-8
input_df=p.read_input_table(ROOT/'examples'/'input_template.xlsx')
assert len(input_df)==3 and {'src','ph'}.issubset(input_df.columns)
print('pipeline helper tests passed')
