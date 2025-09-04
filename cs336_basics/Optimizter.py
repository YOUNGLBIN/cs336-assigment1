import torch
from typing import Optional
from collections.abc import Callable
import math

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=[0.9,0.999], eps=1e-8, weight_decay=1e-2):
        if lr < 0:
            raise ValueError(f'Invalid learning rate: {lr}')
        defaults = {'lr':lr, 'betas': betas, 'eps':eps, 'weight_decay':weight_decay}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group['lr']
            betas = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                moment_1 = state.get('moment_1', 0)
                moment_2 = state.get('moment_2', 0)
                t = state.get('t', 1)
                grad = p.grad.data

                moment_1 = betas[0]*moment_1 + (1 - betas[0])*grad
                moment_2 = betas[1]*moment_2 + (1 - betas[1])*(grad**2)

                lr_t = lr * (math.sqrt(1 - betas[1]**t)) / (1 - betas[0]**t)
                p.data -= (lr_t * moment_1/(torch.sqrt(moment_2)+eps) + lr * weight_decay * p.data)

                state['moment_1'] = moment_1
                state['moment_2'] = moment_2
                state['t'] = t + 1
        return loss                


