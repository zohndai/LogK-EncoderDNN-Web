"""Minimal inference-time implementation of the user's Encoder-DNN model.

The module preserves the original module names and parameter layout so that
fold checkpoints created by training_light.py can be loaded.
"""

import copy
import math
import re
from types import SimpleNamespace
from typing import List

import torch
import torch.nn as nn
from torch.nn.init import xavier_uniform_

from onmt.modules import Embeddings


def aeq(*args):
    if not args:
        return
    first = args[0]
    if not all(x == first for x in args):
        raise AssertionError("Expected equal values, got: {}".format(args))

class MultiHeadedAttention(nn.Module):
    def __init__(self, h_n: int=8, d_m: int=512, dropout: float=0.1, max_rlt_pos: int=0) -> None:
        assert d_m % h_n == 0, "使用多头注意力机制要求词嵌入维度必须为头数的整数倍"
        self.d_per_h = d_m // h_n
        self.d_m = d_m
        super(MultiHeadedAttention, self).__init__()
        self.h_n = h_n 
        
        self.linear_keys = nn.Linear(d_m, h_n * self.d_per_h)
        self.linear_values = nn.Linear(d_m, h_n * self.d_per_h)
        self.linear_query = nn.Linear(d_m, h_n * self.d_per_h)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.final_linear = nn.Linear(d_m, d_m)
        self.max_rlt_pos = max_rlt_pos
        if max_rlt_pos > 0:
            vocab_size = max_rlt_pos * 2 + 1
            self.rlt_pos_emb = nn.Embedding(vocab_size, self.d_per_h)
    def forward(self, key, value, query, mask=None, layer_cache=None, attn_type=None):
        batch_size = key.size(0)
        d_per_h = self.d_per_h
        h_n = self.h_n
        key_len = key.size(1)
        query_len = query.size(1)
        def shape(x):
            #shape:[batch_size, seq_len, d_m] -> [batch_size, seq_len, h_n, d_per_h] -> [batch_size, h_n, seq_len, d_per_h]
            return x.view(batch_size, -1, h_n, d_per_h).transpose(1, 2)
        def unshape(x):
            return x.transpose(1, 2).contiguous().view(batch_size, -1, h_n * d_per_h)

        #1.)对 key, query, value做线性变换 -> K, V, Q
        if layer_cache is not None:
            if attn_type == 'self':
                query, key, value = self.linear_query(query), self.linear_keys(query), self.linear_values(query)
                key = shape(key)
                value = shape(value)
                if layer_cache['self_keys'] is not None:
                    key = torch.cat(layer_cache['self.keys'], key, dim=2)
                if layer_cache["self_values"] is not None:
                    value = torch.cat((layer_cache["self.values"], value), dim=2)
                layer_cache['self_keys'] = key
                layer_cache['self_values'] = value
            elif attn_type == 'context':
                query = self.linear_query(query)
                if layer_cache["memory_keys"] is None:
                    key, value = self.linear_keys(key), self.linear_values(value)
                    key = shape(key)
                    value = shape(value)
                else:
                    key, value = layer_cache["memory_keys"], layer_cache["memory_values"]
                    layer_cache["memory_keys"] = key
                    layer_cache["memory_values"] = value
        else:
            k = self.linear_keys(key)#shape:[batch_size, seq_len, d_m]
            v = self.linear_values(value)#shape:[batch_size, seq_len, d_m]
            q = self.linear_query(query)#shape:[batch_size, seq_len, d_m]
            K = shape(k)#shape:[batch_size, h_n, seq_len, d_per_h]
            V = shape(v)#shape:[batch_size, h_n, seq_len, d_per_h]
        Q = shape(q)#shape:[batch_size, h_n, seq_len, d_per_h]

        K_len = K.size(2)
        Q_len = Q.size(2)

        #2.)计算self-atention 
        Q = Q / math.sqrt(d_per_h)
        Q_K_dot = torch.matmul(Q, K.transpose(2, 3))
        scores = Q_K_dot.float()#shape:[batch_size, h_n, seq_len(Q_len), seq_len(K_len)]

        if mask is not None:
            mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask, -1e18)

        attn = self.softmax(scores).to(Q.dtype)#shape:[batch_size, h_n, seq_len(Q_len), seq_len(K_len)]
        droped_attn = self.dropout(attn)

        context_original = torch.matmul(droped_attn, V)#shape:[batch_size, h_n, seq_len, d_per_h]
        context = unshape(context_original)#shape:[batchs_size, seq_len, d_m]
        output = self.final_linear(context)

        attns = attn.view(batch_size, h_n, Q_len, K_len)
        return output, attns
    def update_dropout(self, dropout):
        self.dropout.p = dropout



class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_m, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_m, d_ff)
        self.w_2 = nn.Linear(d_ff, d_m)
        self.layer_norm = nn.LayerNorm(d_m, eps=1e-6)
        self.dropout_1 = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.dropout_2 = nn.Dropout(dropout)
        
    def forward(self, x):
        inter = self.dropout_1(self.relu(self.w_1(self.layer_norm(x))))
        output = self.dropout_2(self.w_2(inter))
        return output + x
    def update_dropout(self, dropout):
        self.dropout_1.p = dropout
        self.dropout_2.p = dropout

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_m, h_n, d_ff, dropout, attention_dropout, max_rlt_pos=0):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadedAttention(h_n, d_m, dropout=attention_dropout, max_rlt_pos=max_rlt_pos)
        self.feed_forward = PositionwiseFeedForward(d_m, d_ff, dropout)
        self.layer_norm = nn.LayerNorm(d_m, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
    def forward(self, inputs, mask):
        input_norm = self.layer_norm(inputs)
        context, attns = self.self_attn(input_norm, input_norm, input_norm, mask=mask, attn_type='self')
        out = self.dropout(context) + inputs
        return self.feed_forward(out), attns
    def update_dropout(self, dropout, attention_dropout):
        self.self_attn.update_dropout(attention_dropout)
        self.feed_forward.update_dropout(attention_dropout)
        self.dropout.p = dropout


class EncoderBase(nn.Module):
    @classmethod
    def from_opt(cls, opt, embeddings=None):
        raise NotImplementedError
    def _check_args(self, src, lengths=None, hidden=None):
        n_batch = src.size(1)
        if lengths is not None:
            n_batch_, = lengths.size()
            aeq(n_batch, n_batch_)
    def forward(self, src, lengths=None):
        raise NotImplementedError

def sequence_mask(lengths, max_len=None):
        max_len = max_len or lengths.max()
        batch_size = lengths.numel()
        return (torch.arange(0, max_len, device=lengths.device).type_as(lengths).repeat(batch_size, 1).lt(lengths.unsqueeze(1)))
    

class TransformerEncoder(EncoderBase):
    def __init__(self, layer_n, d_m, h_n, d_ff, dropout, attention_dropout, embeddings, max_rlt_pos):
        super(TransformerEncoder, self).__init__()
        
        self.embeddings = embeddings
        self.transformer = nn.ModuleList(
        [TransformerEncoderLayer(d_m, h_n, d_ff, dropout, attention_dropout, \
                                 max_rlt_pos=max_rlt_pos) for i in range(layer_n)]
        )
        self.layer_norm = nn.LayerNorm(d_m, eps=1e-6)
    @classmethod
    def from_opt(cls, opt, embeddings):
        return cls(opt.enc_layers,
                   opt.enc_rnn_size,
                   opt.heads,
                   opt.transformer_ff,
                   opt.dropout[0] if type(opt.dropout) is list else opt.dropout,
                   opt.attention_dropout[0] if type(opt.attention_dropout) is list else opt.attention_dropout,
                   embeddings,
                   opt.max_relative_positions
        )
    def forward(self, src, lengths=None, istrain=True, baseline_emb=None, alpha=None):
        self._check_args(src, lengths)
        # print(f"src:{src},shape:{src.shape}; length:{lengths},shape:{lengths.shape}") #src:[seq_len, batchsize, 1]
        emb, interp_emb, delta  = self.embeddings(src, baseline_emb=baseline_emb, alpha=alpha) # emb:[seq_len, batchsize, dm]
        # print(f"emb:{emb},shape:{emb.shape}")
        out = emb.transpose(0, 1).contiguous()
        mask = ~sequence_mask(lengths).unsqueeze(1)
        for layer in self.transformer:
            out, attns = layer(out, mask)
        out = self.layer_norm(out)
        if istrain:
            return emb, out.transpose(0, 1).contiguous(), lengths
        else:
            return emb, out.transpose(0, 1).contiguous(), lengths, attns, interp_emb, delta
    def update_dropout(self, dropout, attention_dropout):
        self.embeddings.update_dropout(dropout)
        for layer in self.transformer:
            layer.update_dropout(dropout, attention_dropout)


class MltiHeadAttnPH(nn.Module): 
    def __init__(self, d_m, hn):
        super(MltiHeadAttnPH, self).__init__()
        self.d_m = d_m
        self.linear_ph = nn.Linear(1, self.d_m)
        self.d_per_h = self.d_m // hn
        self.hn  = hn
    def shape(self, x):
        batch_size = x.size(0)
        return x.view(batch_size, -1, self.hn, self.d_per_h).transpose(1,2)
    def unshape(self, x):
        batch_size = x.size(0)
        return x.transpose(1,2).contiguous().view(batch_size, -1, self.hn * self.d_per_h)
    
    def forward(self, ph, x, lengths=None):
        """
        ph:Tensor, shape of[batchsize, 1]
        x:memorybank, shape of [seq_len, batch_size, d_m]
        """
        mlp_ph = self.linear_ph(ph).unsqueeze(1)  #shape of [batchsize,1, d_m]
        x = x.permute(1, 0, 2).contiguous() # [bath_size, seq_len, d_m]
        mlp_ph = self.shape(mlp_ph)#[batch_size, h_n, 1, d_per_h]
        x = self.shape(x) # [batch_size, h_n, seq_len, d_per_h]
        x_len = x.size(2)
        ph_len = mlp_ph.size(2)
        x_scaled = x / math.sqrt(self.d_per_h)
        x_ph_dot = torch.matmul(x_scaled, mlp_ph.transpose(2, 3))#[batch_size, h_n, seq_len, 1]
        scores = x_ph_dot.float()#[batch_size, h_n, seq_len, 1]

        if lengths is not None:
            mask = ~sequence_mask(lengths).unsqueeze(1).unsqueeze(-1) # [batch_size, 1, seq_len] -->[batch_size, 1, seq_len, 1]
            scores = scores.masked_fill(mask, -1e10) # [batch_size, h_n, seq_len, 1]
        attn = self.softmax(scores).to(x.dtype)# [batch_size, h_n, seq_len, 1]
        droped_attn = self.dropout(attn)# [batch_size, h_n, seq_len, 1]
        attn_pooled_raw = torch.matmul(droped_attn.transpose(2,3), x)# [batch_size, h_n, 1, d_per_h]
        attn_pooled = self.unshape(attn_pooled_raw) # [batch_size, 1, d_model]
        attns = attn.view(batch_size, self.hn, x_len, ph_len)
        
        return attn_pooled, attns
        
class AttnPHOneHead(nn.Module):
    def __init__(self, n_features, d_model):
        super(AttnPHOneHead, self).__init__()
        self.ph_proj = nn.Linear(n_features, d_model)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, ph, x, lengths=None):
        # x: [seq_len, batch, d]
        x = x.permute(1, 0, 2)  # [batch, seq_len, d]
        q = self.ph_proj(ph).unsqueeze(-1)  # [batch, d, 1]

        scores = torch.bmm(x, q) / math.sqrt(x.size(-1))  # [batch, seq_len, 1]

        if lengths is not None:
            mask = ~sequence_mask(lengths).unsqueeze(-1)
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        attn = self.softmax(scores)
        z = torch.sum(attn * x, dim=1)  # [batch, d]

        return z, attn


class FiLM(nn.Module):
    def __init__(self, n_f, d_model):
        super(FiLM, self).__init__()
        self.gamma_mlp = nn.Sequential(
            nn.Linear(n_f, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        self.beta_mlp = nn.Sequential(
            nn.Linear(n_f, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, h, condition):
        gamma = self.gamma_mlp(condition)
        beta  = self.beta_mlp(condition)

        return (1 + gamma) * h + beta
class AOPsModel(nn.Module):
    def __init__(self, enco, deco, opt, n_cond_f):
        super(AOPsModel, self).__init__()
        self.encoder = enco
        self.attn_ph = AttnPHOneHead(n_cond_f, opt.rnn_size) if opt.poolenc_ == "attn" else None
        self.film = FiLM(n_cond_f, opt.rnn_size) if opt.film else None
        self.decoder = deco
        self.opt = opt
        self.downstream = opt if type(opt) == str else opt.downstream

    def forward(self, src, tgt, lengths, pH, istrain=True, bptt=False, with_align=False, baseline_emb=None, alpha=None):
        # print(f"src:{src}, shape:{src.shape}")
        """
        src: longTensor, size:[seq_len,1,1]
        """
        if istrain:
            enc_state, memory_bank, lengths = self.encoder(src, lengths, istrain)
        else:
            enc_state, memory_bank, lengths, enc_attns, interp_emb, delta  = self.encoder(
                src, lengths, istrain=istrain, baseline_emb=baseline_emb, alpha=alpha
                )
            
        # memory_bank: size of [seq_len, batch_size, d_m]
        if self.downstream == 'decoder':
            dec_in = tgt[:-1]
            if bptt is False:
                self.decoder.init_state(src, memory_bank, enc_state)
                
            dec_out, attns = self.decoder(dec_in, memory_bank, memory_lengths=lengths, with_align=with_align)
        else:
            if self.opt.poolenc_ == "mean":
                enc_out = memory_bank.permute(1,0,2) # [batch_size, seq_len, d_m]
                mask = sequence_mask(lengths) #[batch_size, seq_len]
                mask = mask.unsqueeze(-1) #[batch_size, seq_len, 1]
                masked = enc_out * mask # [batch_size, seq_len, d_m]
                sum_embeddings = masked.sum(dim=1) # [batch_size, d_m]
                valid_counts = mask.sum(dim=1)
                ec_emb = sum_embeddings / valid_counts
            elif self.opt.poolenc_ == "attn":
                #print("=============this is attn===========")
                ec_emb, attn_ph = self.attn_ph(pH, memory_bank, lengths)

            else:
                # print("=============this is cls===========")
                ec_emb = memory_bank[0,:,:] # tensor([[], ...])(size:batchsize, d_m)
            
            if self.opt.film:
                dec_in = self.film(ec_emb, pH)
            elif self.opt.concateph:
                #print("=============this is concate===========")
                dec_in = torch.cat([ec_emb, pH], dim=1)
            else:
                # print("=============this is ec_emb===========")
                dec_in = ec_emb
            dec_out = self.decoder(dec_in, istrain=istrain) # tensor([[], ...])(size:batchsize X 1)
            dec_attns = None
        if istrain:
            return dec_out, dec_attns
        else:
            return dec_out, enc_attns, dec_in, interp_emb, delta, ec_emb
    def unpdate_dropout(self, dropout):
        self.encoder.update_dropout(dropout)
        self.decoder.update_dropout(dropout)


class DNNNet(nn.Module):
    """
    # DNN module
    nn.Module class to generate DNN module. Can be used separately or as an addition to other models, e.g. as a transformer regression head.
    
    The network uses a ReLU activation function.

    ## Inputs
    - one_hot_enc_len: The length of the one-hot-encoding vector (set to 0 if not applicable)
    - layer_sizes: a list of layer sizes with same length as n_hidden_layers
    - n_hidden_layers: the number of hidden layers
    - dropout: the dropout rate of each hidden layer

    """
    def __init__(self, rnn_size: int, n_hidden_layers: int, layer_sizes: List[int], dropout: float, nn_type:str('dnn')):
        super(DNNNet, self).__init__()
        self.rnn_size = rnn_size
        self.n_hidden_layers = n_hidden_layers
        self.layer_sizes = layer_sizes
        self.dropout = nn.Dropout(dropout)
        self.nn_type = nn_type

        self.active =  nn.ReLU()
        # self.var_active = nn.ReLU()
        self.fc1 = nn.Linear(self.rnn_size, layer_sizes[0]) # This is where we have to add dimensions (+1) to fascilitate the additional parameters
        if n_hidden_layers == 1:
            self.fc2 = nn.Linear(layer_sizes[0],1)
            # self.flogvar = nn.Linear(layer_sizes[0],1)
        elif n_hidden_layers == 2:
            self.fc2 = nn.Linear(layer_sizes[0],  layer_sizes[1])
            self.fc3 = nn.Linear(layer_sizes[1], 1)
            # self.flogvar = nn.Linear(layer_sizes[1],1)
        elif n_hidden_layers == 3:
            self.fc2 = nn.Linear(layer_sizes[0],  layer_sizes[1])
            self.fc3 = nn.Linear(layer_sizes[1], layer_sizes[2])
            self.fc4 = nn.Linear(layer_sizes[2], 1)
            # self.flogvar = nn.Linear(layer_sizes[2], 1)
        elif n_hidden_layers == 4:
            self.fc2 = nn.Linear(layer_sizes[0],  layer_sizes[1])
            self.fc3 = nn.Linear(layer_sizes[1], layer_sizes[2])
            self.fc4 = nn.Linear(layer_sizes[2], layer_sizes[3])
            self.fc5 = nn.Linear(layer_sizes[3], 1)
            # self.flogvar = nn.Linear(layer_sizes[3], 1)
        if nn_type == 'hdnn':
            self.flogvar_head = nn.Sequential(
            nn.Linear(self.rnn_size, layer_sizes[0]),
            nn.ReLU(),
            nn.Linear(layer_sizes[0], 1)
        )

    def forward(self, inputs):
        if self.n_hidden_layers >= 1:
            x = self.fc1(inputs)
            x = self.active(x)
            h = self.dropout(x)
            mean = self.fc2(h)
            # logvar = self.f2(x)
        if self.n_hidden_layers >= 2:
            x = self.active(x)
            x = self.dropout(x)
            mean = self.fc3(x)
            # logvar = self.f3(x)
        if self.n_hidden_layers >= 3:
            x = self.active(x)
            x = self.dropout(x)
            mean = self.fc4(x)
            # logvar = self.f4(x)
        if self.n_hidden_layers >= 4:
            x = self.active(x)
            x = self.dropout(x)
            mean = self.fc5(x)
            # logvar = self.f5(x)
        if self.nn_type == "hdnn":
            logvar = self.flogvar_head(inputs)
            logvar=torch.clamp(
            logvar,
            -10,
            5)
            std = torch.exp(0.5*logvar)
        else:
            logvar = None
            std = None
            
        # x = x.squeeze(1)
        return {
            "mean": mean,
            "logvar": logvar,
            "std": std,
        }


class AdaptiveNN(nn.Module):
    """DNN/HDNN wrapper matching the original checkpoint module names."""
    def __init__(self, nn_type, in_size, n_hidden_layers, layer_sizes, dropout):
        super().__init__()
        self.nn_type = nn_type.lower()
        if self.nn_type in ["hdnn", "dnn"]:
            self.model = DNNNet(in_size, n_hidden_layers, layer_sizes, dropout, self.nn_type)
        else:
            raise ValueError("Inference package supports DNN/HDNN checkpoints only; got {}".format(nn_type))

    def forward(self, x, mc_samples=100, istrain=True):
        pred = self.model(x)
        if isinstance(pred, dict):
            return pred
        return {"mean": pred, "std": None, "samples": None}


class Cast(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self._dtype = dtype

    def forward(self, x):
        return x.to(self._dtype)




class _VocabAdapter(object):
    """Small vocabulary adapter for web-safe checkpoints (no torchtext objects)."""
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

def _load_torch_checkpoint(path, map_location="cpu"):
    """Load legacy checkpoints with torch versions before/after 2.6."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _update_model_options(model_opt):
    """Mirror OpenNMT-py 1.x ArgumentParser.update_model_opts."""
    if getattr(model_opt, "word_vec_size", -1) > 0:
        model_opt.src_word_vec_size = model_opt.word_vec_size
        model_opt.tgt_word_vec_size = model_opt.word_vec_size
    if getattr(model_opt, "layers", -1) > 0:
        model_opt.enc_layers = model_opt.layers
        model_opt.dec_layers = model_opt.layers
    if getattr(model_opt, "rnn_size", -1) > 0:
        model_opt.enc_rnn_size = model_opt.rnn_size
        model_opt.dec_rnn_size = model_opt.rnn_size
    model_opt.brnn = getattr(model_opt, "encoder_type", "transformer") == "brnn"
    if getattr(model_opt, "copy_attn_type", None) is None:
        model_opt.copy_attn_type = getattr(model_opt, "global_attention", None)
    if getattr(model_opt, "alignment_layer", None) is None:
        model_opt.alignment_layer = -2
        model_opt.lambda_align = 0.0
        model_opt.full_context_alignment = False
    return model_opt


def _infer_dnn_architecture(state_dict):
    """Infer hidden-layer widths from decoder.model.fcN checkpoint tensors."""
    weights = {}
    for key, value in state_dict.items():
        match = re.search(r"(?:^|\.)decoder\.model\.fc(\d+)\.weight$", key)
        if match:
            weights[int(match.group(1))] = value
    if 1 not in weights or 2 not in weights:
        raise KeyError("Cannot infer DNN architecture: decoder.model.fc1/fc2 weights are missing")
    last_fc = max(weights)
    if last_fc < 2 or last_fc > 5:
        raise ValueError("Unsupported DNN output layer index: fc{}".format(last_fc))
    n_hidden = last_fc - 1
    hidden_sizes = [int(weights[i].shape[0]) for i in range(1, last_fc)]
    return n_hidden, hidden_sizes, int(weights[1].shape[1])


def _fix_legacy_layer_norm_keys(state_dict):
    fixed = {}
    for key, value in state_dict.items():
        key = re.sub(r"(.*)\.layer_norm((_\d+)?)\.b_2", r"\1.layer_norm\2.bias", key)
        key = re.sub(r"(.*)\.layer_norm((_\d+)?)\.a_2", r"\1.layer_norm\2.weight", key)
        fixed[key] = value
    return fixed


class LogKFoldModel:
    """One fold's Encoder-DNN model, vocabulary and fold-specific pH scale."""
    def __init__(self, checkpoint_path, device="cuda", use_ema=True,
                 poolenc="mean", film=True, numeric_ph=True,
                 concatenate_ph=False, dnn_dropout=0.2):
        self.checkpoint_path = str(checkpoint_path)
        self.device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
        self.checkpoint = _load_torch_checkpoint(self.checkpoint_path, map_location="cpu")
        if "opt" not in self.checkpoint:
            raise KeyError("Checkpoint does not contain 'opt': {}".format(self.checkpoint_path))
        vocab_data = self.checkpoint.get("vocab", self.checkpoint.get("fields"))
        if vocab_data is None:
            raise KeyError("Checkpoint contains neither 'vocab' nor 'fields'")

        # Preferred web format stores only token strings and special-token names,
        # avoiding legacy torchtext Field/Vocab pickle dependencies.
        if isinstance(vocab_data, dict) and "itos" in vocab_data:
            self.fields = None
            self.src_vocab = _VocabAdapter(vocab_data["itos"])
            self.unk_token = str(vocab_data.get("unk_token", "<unk>"))
            self.pad_token = str(vocab_data.get("pad_token", "<blank>"))
        elif isinstance(vocab_data, dict) and isinstance(vocab_data.get("src"), dict) and "itos" in vocab_data["src"]:
            self.fields = None
            src_vocab_data = vocab_data["src"]
            self.src_vocab = _VocabAdapter(src_vocab_data["itos"])
            self.unk_token = str(src_vocab_data.get("unk_token", "<unk>"))
            self.pad_token = str(src_vocab_data.get("pad_token", "<blank>"))
        else:
            self.fields = vocab_data
            src_field = self.fields["src"]
            self.src_vocab = src_field.base_field.vocab
            self.unk_token = src_field.base_field.unk_token
            self.pad_token = src_field.base_field.pad_token

        raw_opt = self.checkpoint["opt"]
        if isinstance(raw_opt, dict):
            raw_opt = SimpleNamespace(**raw_opt)
        self.model_opt = _update_model_options(copy.deepcopy(raw_opt))
        if not hasattr(self.model_opt, "attention_dropout"):
            self.model_opt.attention_dropout = self.model_opt.dropout
        if not hasattr(self.model_opt, "max_relative_positions"):
            self.model_opt.max_relative_positions = 0
        if getattr(self.model_opt, "encoder_type", "transformer") != "transformer":
            raise ValueError("Expected a Transformer encoder checkpoint")
        if getattr(self.model_opt, "downstream", "DNN") not in ["DNN", "decoder"]:
            raise ValueError("Unsupported downstream model in checkpoint")

        self.unk_index = self.src_vocab.stoi[self.unk_token]
        src_pad_idx = self.src_vocab.stoi[self.pad_token]
        src_vocab_size = len(self.src_vocab)

        model_dropout = self.model_opt.dropout[0] if isinstance(self.model_opt.dropout, (list, tuple)) else self.model_opt.dropout
        self.src_embeddings = Embeddings(
            word_vec_size=self.model_opt.src_word_vec_size,
            word_vocab_size=src_vocab_size,
            word_padding_idx=src_pad_idx,
            position_encoding=self.model_opt.position_encoding,
            feat_merge=self.model_opt.feat_merge,
            feat_vec_exponent=self.model_opt.feat_vec_exponent,
            feat_vec_size=self.model_opt.feat_vec_size,
            dropout=model_dropout,
            sparse=getattr(self.model_opt, "optim", "adam") == "sparseadam",
            fix_word_vecs=getattr(self.model_opt, "fix_word_vecs_enc", False),
        )
        self.encoder = TransformerEncoder.from_opt(self.model_opt, self.src_embeddings)

        n_hidden, hidden_sizes, dnn_in_from_ckpt = _infer_dnn_architecture(self.checkpoint["model"])
        self.rnn_size = int(getattr(self.model_opt, "enc_rnn_size", self.model_opt.rnn_size))
        self.poolenc = poolenc
        self.film_enabled = bool(film)
        self.numeric_ph = bool(numeric_ph)
        self.concatenate_ph = bool(concatenate_ph)
        expected_dnn_in = self.rnn_size + (1 if self.numeric_ph and self.concatenate_ph else 0)
        if expected_dnn_in != dnn_in_from_ckpt:
            raise ValueError(
                "DNN input dimension mismatch: checkpoint expects {}, configured model produces {}. "
                "Check poolenc/FiLM/pH settings.".format(dnn_in_from_ckpt, expected_dnn_in)
            )

        opt = SimpleNamespace(
            rnn_size=self.rnn_size,
            downstream="DNN",
            poolenc_=self.poolenc,
            film=self.film_enabled,
            concateph=self.concatenate_ph,
            numericpH=self.numeric_ph,
        )
        dnn = AdaptiveNN(
            nn_type="dnn",
            in_size=dnn_in_from_ckpt,
            n_hidden_layers=n_hidden,
            layer_sizes=hidden_sizes,
            dropout=float(dnn_dropout),
        )
        self.model = AOPsModel(self.encoder, dnn, opt, n_cond_f=1)
        self.model.generator = nn.Sequential(Cast(torch.float32))

        state_dict = _fix_legacy_layer_norm_keys(self.checkpoint["model"])
        load_result = self.model.load_state_dict(state_dict, strict=False)
        # Missing/unexpected keys are surfaced instead of silently accepted.
        missing = list(load_result.missing_keys)
        unexpected = list(load_result.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(
                "Checkpoint/model state mismatch. Missing keys: {}. Unexpected keys: {}".format(
                    missing[:20], unexpected[:20]
                )
            )

        self.model.to(self.device)
        self.ema_loaded = False
        if use_ema:
            ema_state = self.checkpoint.get("ema")
            if ema_state:
                params = dict(self.model.named_parameters())
                unmatched = []
                for name, value in ema_state.items():
                    if name not in params:
                        unmatched.append(name)
                        continue
                    params[name].data.copy_(value.to(device=self.device, dtype=params[name].dtype))
                if unmatched:
                    raise RuntimeError("EMA checkpoint contains unmatched parameters: {}".format(unmatched[:10]))
                self.ema_loaded = True
            else:
                raise KeyError("USE_EMA=True, but checkpoint has no 'ema' weights: {}".format(self.checkpoint_path))

        self.model.eval()
        self.vocab_size = len(self.src_vocab)
        self.embedding_dim = int(dnn_in_from_ckpt)
        # Keep only the field/vocabulary references needed at inference time;
        # release the duplicated checkpoint state and EMA tensors.
        self.checkpoint = None

    def encode_tokens(self, tokens):
        ids = [self.src_vocab.stoi.get(tok, self.unk_index) for tok in tokens]
        src = torch.tensor(ids, dtype=torch.long, device=self.device).view(-1, 1, 1)
        lengths = torch.tensor([len(ids)], dtype=torch.long, device=self.device)
        unknown = [tok for tok, idx in zip(tokens, ids) if idx == self.unk_index and tok != self.unk_token]
        return src, lengths, unknown

    def predict(self, tokens, ph_scaled):
        src, lengths, unknown = self.encode_tokens(tokens)
        ph = torch.tensor([[float(ph_scaled)]], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            outputs = self.model(src, None, lengths, ph, istrain=False)
            out = outputs[0]
            dec_in = outputs[2]
            pred = float(out["mean"].reshape(-1)[0].detach().cpu())
            embedding = dec_in.reshape(-1).detach().cpu().numpy().astype("float32")
        # Do not copy ec_emb/enc_embedding to CPU: only dec_in is used by the
        # original training workbook's `embedding` column for AD similarity.
        del outputs, out, dec_in, src, lengths, ph
        return {
            "prediction": pred,
            "embedding": embedding,
            "unknown_tokens": unknown,
        }

    def integrated_gradients(self, tokens, ph_scaled, pollutant_token_count, steps=100):
        if not self.model.encoder.embeddings.position_encoding:
            raise ValueError("Integrated Gradients requires the positional-encoding embedding path used by this model")
        if steps < 1:
            raise ValueError("IG steps must be >= 1")
        src, lengths, unknown = self.encode_tokens(tokens)
        ph = torch.tensor([[float(ph_scaled)]], dtype=torch.float32, device=self.device)
        embedding_layer = self.model.encoder.embeddings.emb_luts
        with torch.no_grad():
            real_embedding = embedding_layer(src).detach()
        baseline = real_embedding.clone()
        baseline[:pollutant_token_count] = 0.0
        delta = real_embedding - baseline

        integrated_grad = None
        previous_grad = None
        for step in range(steps + 1):
            alpha = float(step) / float(steps)
            with torch.enable_grad():
                outputs = self.model(
                    src, None, lengths, ph, istrain=False,
                    baseline_emb=baseline, alpha=alpha
                )
                out = outputs[0]
                interp_emb = outputs[3]
                del outputs
                grad = torch.autograd.grad(
                    outputs=out["mean"].sum(),
                    inputs=interp_emb,
                    retain_graph=False,
                    create_graph=False,
                )[0].detach()
                del out, interp_emb
            if previous_grad is not None:
                trapezoid_piece = 0.5 * (previous_grad + grad)
                integrated_grad = trapezoid_piece if integrated_grad is None else integrated_grad + trapezoid_piece
            previous_grad = grad

        integrated_grad = integrated_grad / float(steps)
        token_ig = (integrated_grad * delta).sum(dim=-1).squeeze(1)
        token_ig_np = token_ig.detach().cpu().numpy().astype("float64")
        del token_ig, integrated_grad, previous_grad, grad, trapezoid_piece
        del real_embedding, baseline, delta, src, lengths, ph, embedding_layer
        return token_ig_np, unknown
