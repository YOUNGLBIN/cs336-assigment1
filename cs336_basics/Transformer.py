import torch
from .Attention import MultiHeadAttention
from .RMSNorm import RMSNorm
from .Feedfoward import Feedfoward
from .Embedding import Embedding
from .Linear import Linear
from .Softmax import Softmax

class transformer_block(torch.nn.Module):
    def __init__(self, d_model:int, num_heads:int, d_ff:int, 
                 theta:int, max_seq_len:int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.theta = theta
        self.max_seq_len = max_seq_len


        self.mha = MultiHeadAttention(d_model=self.d_model, num_heads=self.num_heads, 
                                      is_rope=True, theta=self.theta, max_seq_len=self.max_seq_len)
        
        self.ff = Feedfoward(d_model=self.d_model, d_ff=self.d_ff)
        self.rmsn1 = RMSNorm(d_model=self.d_model)
        self.rmsn2 = RMSNorm(d_model=self.d_model)

    def forward(self, x):
        x = x + self.mha(self.rmsn1(x))
        output = x + self.ff(self.rmsn2(x))
        return output

class transformer_lm(torch.nn.Module):
    def __init__(self, vocab_size:int, context_length:int, d_model:int,
                 num_layers:int, num_heads:int, d_ff:int, rope_theta:int):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta

        self.embedding_layer = Embedding(self.vocab_size, self.d_model)
        self.t_b_list = torch.nn.ModuleList([transformer_block(self.d_model, self.num_heads, self.d_ff,
                                     self.rope_theta, self.context_length) for _ in range(self.num_layers)])
        
        self.rmsn = RMSNorm(self.d_model)
        self.out_embedding = Linear(self.d_model, self.vocab_size)

    def forward(self, x):
        x = self.embedding_layer(x)
        for t_b in self.t_b_list:
            x = t_b(x)
        x = self.rmsn(x)
        output = self.out_embedding(x)

        return output
    
    def generate(self, x:torch.Tensor,
                 max_new_tokens: int,
                 temperature: float = 1.0,
                 top_k: int | None = None,
                 eos_token_id: int | None = None):
        """
        Args:
            x: LongTensor of shape `(1, sequence_length,)` or `(sequence_length, )`.
                Input IDs to condition on when generating.
            max_new_tokens: int
                Maximum number of tokens to generate.
            temperature: float
                Temperature to use during generation.
            top_k: int
                If provided, only sample from the `top_k` vocab items (by probability).
            eos_token_id: int
                If provided, stop generation when we generate this ID.

        Returns: A LongTensor of shape (max_new_tokens,) with the generated model output.
        """

        if x.dim() == 1:
            x = x.unsqueeze(0)

        original_seq_len = x.shape[1]
        for _ in range(max_new_tokens):
            # build input, can not exceed context_length
            x = x[:, -self.context_length] if original_seq_len > self.context_length else x
            # get output [1,seq_len,vocab_size]
            output = self.forward(x)
            # get last output token
            next_token_logits = output[:, -1]

            # temperature
            tp_scaled_next_token_logits = next_token_logits / temperature
            # if top_k provided
            if top_k:
                top_k_values, _ = torch.topk(tp_scaled_next_token_logits, 
                                             min(top_k, tp_scaled_next_token_logits.size(-1)))
                
            next_token_probabilities = Softmax(top_k_values, dim=-1)
            next_token_id = torch.multinomial(next_token_probabilities, 1)
            if eos_token_id is not None and next_token_id.item() == eos_token_id:
                break
            x = torch.cat([x, next_token_id], dim=-1)
        
        new_token_ids = x[:, original_seq_len:]
        return new_token_ids





        
        


