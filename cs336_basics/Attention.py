import torch
import einops 
import math
from .Linear import Linear
from .Rope import RoPE   

def Softmax(x:torch.Tensor, dim:int):
    x_max, _ = torch.max(x, dim=dim, keepdim=True)
    x_exp = torch.exp(x - x_max)
    sum_exp = torch.sum(x_exp, dim=dim, keepdim=True)
    return x_exp / sum_exp

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor,V: torch.Tensor, 
                                 mask:torch.Tensor | None = None):
    d_k = K.shape[-1]
    attention_score = einops.einsum(Q,K,"... q d, ... k d -> ... q k") / math.sqrt(d_k)
    
    if mask is not None:
        attention_score = attention_score.masked_fill(~mask, float('-inf'))

    return Softmax(attention_score, -1) @ V


class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model:int, num_heads:int, is_rope=False, theta:int | None=None,
                  max_seq_len:int | None=None, token_positions: torch.Tensor | None=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        self.token_positions = token_positions
        self.is_rope = is_rope

        # 生成Q,K,V
        self.q_proj = Linear(in_features=d_model, out_features=d_model)
        self.k_proj = Linear(in_features=d_model, out_features=d_model)
        self.v_proj = Linear(in_features=d_model, out_features=d_model)
        self.o_proj = Linear(in_features=d_model, out_features=d_model)

        # rope初始化
        self.rope = RoPE(theta, d_model // num_heads, max_seq_len) if is_rope else None

    def forward(self, x:torch.Tensor, is_casual=True):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        seq_len = x.shape[-2]

        q = einops.rearrange(q, "... seq_len (n_h d_head) -> ... n_h seq_len d_head", n_h=self.num_heads)
        k = einops.rearrange(k, "... seq_len (n_h d_head) -> ... n_h seq_len d_head", n_h=self.num_heads)
        v = einops.rearrange(v, "... seq_len (n_h d_head) -> ... n_h seq_len d_head", n_h=self.num_heads) 

        # 对q,k进行rope编码
        if self.is_rope:
            q = self.rope(q, self.token_positions)
            k = self.rope(k, self.token_positions)

        # 计算mask
        if is_casual:
            # True为需要遮掩的
            mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
            mask = mask[None, None, :, :]
            output = scaled_dot_product_attention(q, k, v, ~mask)
        else:
            output = scaled_dot_product_attention(q, k, v, None)

        output = einops.rearrange(output, "... n_h seq_len d_head -> ... seq_len (n_h d_head)")
        return self.o_proj(output)
        
            

