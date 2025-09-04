import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, d_model:int, eps:float=1e-5,
                 device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype

        self.g = nn.Parameter(torch.ones(self.d_model, device=self.device, dtype=self.dtype))

    def RMS(self, x:torch.Tensor):
        ms = x.pow(2).mean(dim=-1,keepdim=True)
        rms = torch.sqrt(ms + self.eps)
        return rms
    
    def forward(self, x:torch.Tensor):
        """
        Process an input tensor of shape (batch_size, sequence_length, d_model)
        and return a tensor of the same shape.
        """
        in_type = x.dtype
        x = x.to(torch.float32)

        rms = self.RMS(x)
        result = (x / rms) * self.g

        return result.to(in_type)

