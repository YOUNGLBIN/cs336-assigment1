from torch import nn
import torch

class Embedding(nn.Module):
    def __init__(self, num_embeddings:int, embedding_dim:int, 
                 device: torch.dtype | None=None, dtype: torch.dtype | None = None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype

        self.embedding = nn.Parameter(torch.empty(self.num_embeddings, self.embedding_dim,
                                                  device=self.device, dtype=self.dtype))
        nn.init.trunc_normal_(self.embedding, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor):
        batch_size, sequence_length = token_ids.shape
        output = torch.zeros(batch_size, sequence_length, self.embedding_dim)

        for i, seq in enumerate(token_ids):
            for j, token_id in enumerate(seq):
                output[i][j] = self.embedding[token_id]
        return output