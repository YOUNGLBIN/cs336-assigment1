import torch
import einops

class RoPE(torch.nn.Module):
    def __init__(self, theta:float, d_k:int, max_seq_len:int, device=None):
        super().__init__()
        self.device = device
        position = torch.arange(0, max_seq_len, dtype=torch.float32)
        div_term = torch.pow(theta, (-2)*torch.arange(0, d_k/2)/d_k)
        cos_values = torch.cos(torch.einsum('i,j->ij', position, div_term))
        sin_values = torch.sin(torch.einsum('i,j->ij', position, div_term))

        # 注册为buffer
        self.register_buffer("cos_values", cos_values, persistent=False)
        self.register_buffer("sin_values", sin_values, persistent=False)

    def forward(self, x:torch.Tensor, token_position: torch.Tensor) -> torch.Tensor:
         # 如果 token_position 为一维，则扩展 batch 维度
        batch = x.shape[0]
        seq_len, d_k = x.shape[-2:]
        if token_position == None:
            token_position = torch.arange(0, seq_len).unsqueeze(0)
        elif token_position.dim() == 1:
            token_position = token_position.unsqueeze(0)

        # 重复 batch 次
        token_position = token_position.repeat(batch, 1)
        x_ = torch.zeros_like(x)
        cos_matrix = torch.zeros_like(x)
        sin_matrix = torch.zeros_like(x)

        for b, position in enumerate(token_position):
            cos_matrix[b,..., :, :] = torch.repeat_interleave(self.cos_values[position, :], repeats=2, dim=1)
            sin_matrix[b,..., :, :] = torch.repeat_interleave(self.sin_values[position, :], repeats=2, dim=1)

        x_[...,::2] = -x[...,1::2]
        x_[...,1::2] = x[...,::2]

        return einops.einsum(x, cos_matrix, "... s d, ... s d -> ... s d") + einops.einsum(x_, sin_matrix, "... s d, ... s d -> ... s d")

        return torch.einsum('bsd,bsd->bsd',x,cos_matrix) + torch.einsum('bsd,bsd->bsd', x_, sin_matrix)


