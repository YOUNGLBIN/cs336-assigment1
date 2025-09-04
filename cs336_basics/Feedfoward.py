import torch
from torch import nn
from .Linear import Linear

def silu(x:torch.Tensor):
    return x * torch.sigmoid(x)

class Feedfoward(nn.Module):
    def __init__(self, d_model:int, d_ff:int,
                  device:torch.device | None=None, dtype:torch.dtype | None=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype

        self.W_1 = Linear(self.d_model, self.d_ff, device=self.device, dtype=self.dtype)
        self.W_2 = Linear(self.d_ff, self.d_model, device=self.device, dtype=self.dtype)
        self.W_3 = Linear(self.d_model, self.d_ff, device=self.device, dtype=self.dtype)

    def forward(self, x:torch.Tensor):
        return self.W_2(silu(self.W_1(x)) * self.W_3(x))


        