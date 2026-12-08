import cs336_basics.module
from cs336_basics.module import Transformer_LM
from cs336_basics.bpe_tokenizer import BPEtokenizer, tokenizer as Tokenizer
import cs336_basics.training
from cs336_basics.training import Training, prepare_data, AdamW, Cross_Entropy
import wandb
import torch
import random
import numpy as np

def main():
    seed = 42
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    train_data_path = "/content/cs336/assignment1/data/train_data.bin"
    val_data_path = "/content/cs336/assignment1/data/val_data.bin"
    vocab_size = 10000
    context_length = 256
    d_model = 512
    d_ff =1344
    rope_theta = 10000
    num_layers = 4
    num_heads = 16

    output_path = "/content/cs336/assignment1/model/storyLM.pt"
    checkpoint_path = "/content/cs336/assignment1/model/checkpoints/"

    # to experiment
    num_iters = 10000
    batch_size = 32
    lr_max = 3e-4
    lr_min = 1e-5
    warm_up_end_turn = 100
    annealing_end_turn = 8000
    betas = (0.9, 0.999)
    weight_decay = 1e-5
    eps=1e-8
    maximum_gradient = 1

    wandb_run = wandb.init(
        project="cs336-transformer",
        name="baseline-001",
        mode="offline",
        config={
            # Model architecture
            "vocab_size": vocab_size,
            "context_length": context_length,
            "d_model": d_model,
            "d_ff": d_ff,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "rope_theta": rope_theta,

            # Training
            "batch_size": batch_size,
            "num_iters": num_iters,
            "maximum_gradient": maximum_gradient,

            # Learning rate scheduler
            "lr_max": lr_max,
            "lr_min": lr_min,
            "warm_up_end_turn": warm_up_end_turn,
            "annealing_end_turn": annealing_end_turn,

            # Optimizer
            "optimizer": "AdamW",
            "betas": betas,
            "weight_decay": weight_decay,
            "eps": eps,

            # Environment
            "device": str(device),
            "seed": seed,
        }
    )

    model = Transformer_LM(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=num_layers,
        rope_theta=rope_theta,
        device=device,
    ).to(device)

    optimizer = AdamW(
        params=model.parameters(),
        weight_decay=weight_decay,
        betas=betas,
        eps=eps
    )
    loss = Cross_Entropy()

    try:
        Training(
            train_data_path,
            val_data_path,
            output_path,
            checkpoint_path,
            num_iters,
            batch_size,
            model,
            maximum_gradient,
            lr_max,
            lr_min,
            warm_up_end_turn,
            annealing_end_turn,
            optimizer,
            loss,
            device,
            wandb_run=wandb_run
        )
    finally:
        wandb_run.finish()


if __name__ == "__main__":
    main()