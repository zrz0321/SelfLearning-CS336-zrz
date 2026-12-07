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


def save_checkpoint(model, optimizer, iteration, out):
    """
    should dump all the state from the model, optimizer and iteration 
    into the file-like object out. You can use the state_dict method of both the 
    model and the optimizer to get their relevant states and use torch.save(obj, out)
    to dump obj into out (PyTorch supports either a path or a file-like object here).
    A typical choice is to have obj be a dictionary, but you can use whatever format 
    you want as long as you can load your checkpoint later.
    This function expects the following parameters:
        model: torch.nn.Module
        optimizer: torch.optim.Optimizer
        iteration: int
        out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
    """
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }

    torch.save(checkpoint, out)

def load_checkpoint(src, model, optimizer):
    """
    should load a checkpoint from src (path or file-like object), and then 
    recover the model and optimizer states from that checkpoint. Your function should return the iteration number that was saved to the checkpoint. You can use
    torch.load(src) to recover what you saved in your save_checkpoint implementation, and the load_state_dict method in both the model and optimizer to return them to their previous states.
    This function expects the following parameters:
        src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
        model: torch.nn.Module
        optimizer: torch.optim.Optimizer
    """
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]


from cs336_basics.bpe_tokenizer import BPEtokenizer, tokenizer as Tokenizer
from typing import Iterator
def iter_documents(
        filepath: str,
        delimiter: str = "<|endoftext|>",
        chunk_size: int = 1024 * 1024,
) -> Iterator[str]:

    buffer = ""
    with open(filepath, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            buffer += chunk
            documents = buffer.split(delimiter)
            # Keep the potentially incomplete document
            buffer = documents.pop()
            for doc in documents:
                yield doc + delimiter

        if buffer:
            yield buffer

import time
def prepare_data(
        dataset_path:str,
        tokenizer: Tokenizer,
        output_path:str,
        write_batch_size: int = 100_000,
        dtype=np.uint16,
):
    # tokenizer = Tokenizer(
    #     BPEtokenizer(
    #         input_path=dataset_path,
    #         special_tokens=special_tokens,
    #     ).BPEtraining(),
    #     special_tokens=special_tokens
    # )
    from itertools import islice
    documents = iter_documents(dataset_path,)
    token_stream = tokenizer.encode_iterable(documents)
    total_tokens = 0
    start_time = time.perf_counter()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        while True:
            tokens = np.fromiter(
                islice(token_stream, write_batch_size),
                dtype=dtype
            )
            if tokens.size == 0:
                break
            tokens.tofile(f)
            total_tokens += tokens.size

            elapsed = time.perf_counter() - start_time

            print(
                f"Tokens: {total_tokens:,} | "
                f"Speed: {total_tokens / elapsed:,.0f} tokens/s | "
                f"Elapsed: {elapsed:.1f}s"
            )

    return total_tokens

from cs336_basics.module import Transformer_LM
from pathlib import Path
def Training(
        preprocessed_train_dataset_path: str,
        preprocessed_val_dataset_path: str,
        output_path: str,
        checkpoint_path: str,

        # basic parameters of training
        num_iters: int,
        batch_size: int,

        model: Transformer_LM,

        # gradient clipping
        maximum_gradient: float,

        # cosine annealing scheduler
        lr_max: float,
        lr_min: float,
        warm_up_turns: int,
        annealing_end_turns: int,

        optimizer,
        loss,
        device,
        log_interval=50,
        checkpoint_interval=1000,
        val_interval=1000,
        resume_from: str | None = None,
        wandb_run=None,
):
    checkpoint_dir = Path(checkpoint_path)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_data = np.memmap(
        preprocessed_train_dataset_path,
        dtype=np.uint16,
        mode="r",
    )
    val_data = np.memmap(
        preprocessed_val_dataset_path,
        dtype=np.uint16,
        mode="r",
    )

    start_iter = 0

    if resume_from is not None:
        start_iter = load_checkpoint(
            resume_from,
            model,
            optimizer,
        )

        print(f"Resuming from step {start_iter}")

    start_time = time.perf_counter()
    model.train()
    # start training
    for t in range(start_iter, num_iters):
        inputs, targets = get_batch(
            train_data,
            batch_size=batch_size,
            context_length=model.context_length,
            device=device
        )
        optimizer.zero_grad()
        lr = Cosine_Annealing_Schedule(
                    t + 1,
                    lr_max,
                    lr_min,
                    warm_up_turns,
                    annealing_end_turns,
                )
        for group in optimizer.param_groups:
            group["lr"] = lr
        metrics = {}
        
        logits = model(inputs)
        cur_loss = loss(logits, targets).mean()
        loss_value = cur_loss.item()
        cur_loss.backward()
        Gradient_Clipping(model.parameters(), maximum_gradient)
        optimizer.step()

        if (t + 1) % log_interval == 0:
            print(
                f"Step: {t + 1}, "
                f"Loss: {loss_value:.4f}, "
                f"LR: {lr:.6e}"
            )
            metrics.update({
                "train/loss": loss_value,
                "train/lr": optimizer.param_groups[0]["lr"],
                "train/tokens_seen": (t + 1) * batch_size * model.context_length,
            })

        if (t + 1) % checkpoint_interval == 0:
            save_checkpoint(
                model,
                optimizer,
                iteration=t + 1,
                out=checkpoint_dir / f"checkpoint_{t + 1}.pt",
            )
        if (t + 1) % val_interval == 0:
            val_loss = evaluate(model, loss, val_data, 
                                    batch_size, model.context_length, device=device)
            print(
                "-"*20,
                f"Val Loss: {val_loss:.4f}",
                "-"*20,
            )
            metrics["val/loss"] = val_loss

        if wandb_run is not None and metrics:
            metrics.update({
                "step": t + 1,
                "elapsed_time": time.perf_counter() - start_time,
            })
            wandb_run.log(metrics)

    save_checkpoint(
        model,
        optimizer,
        iteration=num_iters,
        out=checkpoint_dir / f"checkpoint_final.pt",
    )
    torch.save(model.state_dict(), output_path)


@torch.no_grad()
def evaluate(
    model,
    loss,
    val_data: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    num_batches: int = 10,
) -> float:

    was_training = model.training
    model.eval()

    losses = []

    for _ in range(num_batches):
        inputs, targets = get_batch(
            val_data,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )

        logits = model(inputs)
        val_loss = loss(logits, targets).mean()

        losses.append(val_loss)
    mean_loss = torch.stack(losses).mean().item()
    model.train(was_training)
    return mean_loss

from cs336_basics.module import SoftMax
@torch.no_grad()
def decoding(
    model: Transformer_LM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 1024,
    temperature: float = 0.8,
    top_p: float = 0.8,
    end_token: str = "<|endoftext|>"
) -> str:
    
    assert temperature > 0
    assert 0 < top_p <= 1

    softmax = SoftMax()
    input_ids = tokenizer.encode(
        prompt
    )
    inputs = torch.tensor(
        input_ids,
        dtype=torch.long,
        device=model.device,
    )[-model.context_length:]
    end_token_id = tokenizer.encode(end_token)[0]
    output_ids = []
    next_token_id = -1
    for _ in range(max_new_tokens):
        logits = model(inputs)[-1, :]
        probs = softmax(logits / temperature, dim=-1)

        sorted_probs, sorted_indices = torch.sort(
            probs, descending=True
        )

        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cumulative_probs >= top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        sorted_probs[remove_mask] = 0.0

        sampled_idx = torch.multinomial(sorted_probs, num_samples=1)
        next_token_id = sorted_indices[sampled_idx].item()
        if next_token_id == end_token_id:
            break
        output_ids.append(next_token_id)
        inputs = torch.cat(
            [inputs, inputs.new_tensor([next_token_id])],
            dim=-1,
        )[-model.context_length:]

    return tokenizer.decode(output_ids)