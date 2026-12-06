import torch
import torch.nn as nn
from einops import rearrange, einsum
import math
from collections.abc import Callable, Iterable
from typing import Optional
import numpy as np


class Cross_Entropy(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, o_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        o_logits: (... seq_len vocab_size)
        target: (... seq_len)
        """
        o_logits = o_logits - torch.max(
            o_logits, dim=-1, keepdim=True,
        ).values

        target_logits = torch.gather(
            o_logits, dim=-1,
            index=target.unsqueeze(-1)
        ).squeeze(-1)

        loss = torch.log(
            torch.sum(torch.exp(o_logits), dim=-1)
        ) - target_logits

        return loss.mean()


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=1e-5, betas=(0.9, 0.999), eps=1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        
        defaults = {"lr": lr, "weight_decay": weight_decay, "betas": betas, "eps": eps}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                # Initialize optimizer states
                if len(state) == 0:
                    state["t"] = 1
                    state["momentum"] = torch.zeros_like(p)
                    state["velocity"] = torch.zeros_like(p)

                # retrieve previous momentum and velocity
                t = state["t"]
                momentum = state["momentum"]
                velocity = state["velocity"]

                grad = p.grad.data
                alpha_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1** t)
                p.data -= lr * weight_decay * p.data

                momentum.mul_(beta1).add_(grad, alpha=1 - beta1)
                velocity.mul_(beta2).addcmul_(
                    grad, grad, value=1 - beta2
                )
                
                p.data -= alpha_t * momentum / (velocity.sqrt() + eps)

                state["t"] = t + 1

        return loss


def Cosine_Annealing_Schedule(
    t: int, lr_max: float, lr_min: float,
    T_w: int, T_c: int,
) -> float:
    """
    t: int
        current iteration turn
    lr_max: float
        maximum learning rate
    lr_min: float
        minimum learning rat
    T_w: int
        turns of warm-up
    T_c: int
        end turns of cosine annealing

    Output
        current scheduled learning rate, float
    """
    if not 0 <= T_w < T_c:
        raise ValueError("Invalid schedule iterations")
    if not 0 <= lr_min <= lr_max:
        raise ValueError("Invalid learning rates")
    if t < 0:
        raise ValueError("Invalid iteration")

    
    if t < T_w:
        return t / T_w * lr_max
    elif t >= T_w and t <= T_c:
        return lr_min + 0.5 * (1 + math.cos((t - T_w) / (T_c - T_w) * math.pi)) * (lr_max - lr_min)
    elif t > T_c:
        return lr_min


@torch.no_grad()
def Gradient_Clipping(
        parameters, M: float, eps: float = 1e-6,
):
    grads = [
        p.grad for p in parameters
            if p.grad is not None
    ]

    if not grads:
        return 

    norms = torch.stack([
        torch.linalg.vector_norm(g, ord=2)
            for g in grads
    ])

    total_norm = torch.linalg.vector_norm(norms, ord=2)
    clip_coef = (M / (total_norm + eps)).clamp(max=1.0)

    for g in grads:
        g.mul_(clip_coef)


def get_batch(
        x: np.ndarray, batch_size:int, context_length:int, device:str,
) -> tuple[torch.Tensor, torch.Tensor]:
    
    starts = np.random.randint(
        low=0,
        high=len(x) - context_length,
        size=batch_size
    )

    offsets = np.arange(context_length + 1)

    indices = starts[:, None] + offsets[None, :]

    batch = torch.tensor(
        x[indices],
        dtype=torch.long,
        device=device
    )

    return batch[:, :-1], batch[:, 1:]


