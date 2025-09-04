from torch import Tensor
from jaxtyping import Float, Int

def cross_entropy(inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]):
    inputs = inputs - inputs.max(dim=-1, keepdim=True).values

    logits_for_target = inputs.gather(1, targets.unsqueeze(1)).squeeze(1)
    logsumexp = inputs.exp().sum(dim=-1).log()

    loss = -(logits_for_target - logsumexp)

    return loss.mean()