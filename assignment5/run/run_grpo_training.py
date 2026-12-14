from cs336_alignment.grpo_post_training import grpo_train_step
from cs336_alignment.vllm_utils import VLLMServer, VLLMCompletion
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from pathlib import Path
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
import random
import wandb

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def extract_ground_truth(sample):
    return str(sample["answer"]).rsplit("####", 1)[-1].strip()

def evaluate(
    vllm_inference,
    val_prompts,
    val_ground_truths,
    sampling_params,
):
    completions = vllm_inference.generate_completions(
        prompts=val_prompts,
        sampling_params=sampling_params,
        batch_size=64,
    )

    val_responses = [
        response.text for response in completions
    ]

    rewards = [
        r1_zero_reward_fn(response, answer)
        for response, answer in zip(
            val_responses,
            val_ground_truths,
            strict=True,
        )
    ]

    return {
        f"mean_{key}": sum(r[key] for r in rewards) / len(rewards)
        for key in ["reward", "format_reward", "answer_reward"]
    }


if __name__ == "__main__":
    seed = 42
    rng = random.Random(seed)
    torch.manual_seed(seed)

    inference_gpu_id, train_gpu_id = 0, 1
    inference_device = torch.device(f"cuda:{inference_gpu_id}")
    train_device = torch.device(f"cuda:{train_gpu_id}")
    model_path = "model/OLMo-2-0425-1B"
    save_path = "model/outputs/OLMo-2-0425-1B"
    save_checkpoint_path = "model/outputs/checkpoints/{}"
    val_interval = 50
    checkpoint_interval = 300

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
    ).to(train_device)
    model.config.use_cache = False
    model.train()
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # hyperparameters
    n_train_examples = 6400
    n_val_examples = 1024
    num_rollout_steps = 200
    learning_rate = 1e-5
    rollout_batch_size = train_batch_size = 256
    group_size = 8
    gradient_accumulation_steps = 32
    sampling_temperature = 1.0
    sampling_max_tokens = 512
    max_grad_norm = 1.0
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0,
    )

    run = wandb.init(
        project="cs336-grpo",
        name="olmo2-1b-on-policy-grpo",
        mode="offline",
        dir="/root/autodl-tmp/cs336",
        config={
            "model": model_path,
            "seed": seed,
            "learning_rate": learning_rate,
            "num_rollout_steps": num_rollout_steps,
            "n_train_examples": n_train_examples,
            "n_val_examples": n_val_examples,
            "rollout_batch_size": rollout_batch_size,
            "train_batch_size": train_batch_size,
            "group_size": group_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "sampling_temperature": sampling_temperature,
            "sampling_max_tokens": sampling_max_tokens,
            "max_grad_norm": max_grad_norm,
            "baseline": "mean",
            "advantage_normalizer": "std",
            "importance_reweighting_method": "none",
            "loss_normalization": "sequence",
        },
    )

    vllm_inference = VLLMServer(
        model_path,
        gpu=inference_gpu_id,
        seed=seed,
    )

    # load prompt
    prompt_path = "cs336_alignment/prompts/r1_zero.prompt"
    eval_dataset_path = "data/gsm8k/test.jsonl"
    train_dataset_path = "data/gsm8k/train.jsonl"

    prompt_path = Path(prompt_path)
    train_dataset_path = Path(train_dataset_path)
    eval_dataset_path = Path(eval_dataset_path)

    # load prompts
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt = f.read()

    # prepare dataset
    train_dataset = read_jsonl(train_dataset_path)
    eval_dataset = read_jsonl(eval_dataset_path)

    train_dataset = rng.sample(train_dataset, n_train_examples)
    val_dataset = rng.sample(eval_dataset, n_val_examples)

    # val data
    val_prompts = [
        prompt.format(question=sample["question"])
        for sample in val_dataset
    ]

    val_ground_truths = [
        extract_ground_truth(sample)
        for sample in val_dataset
    ]

    n_prompts_per_rollout_batch = rollout_batch_size // group_size
    micro_batch_size = train_batch_size // gradient_accumulation_steps

    try:
        vllm_inference.start()
        vllm_inference.init_weight_sync(
            policy_device=str(train_device),
        )
        vllm_inference.sync_policy_weights(model)

        # initial validation
        val_sampling_params = {
            "temperature": sampling_temperature,
            "max_tokens": sampling_max_tokens,
            "n": 1,
            "seed": seed,
            "stop": ["</answer>"],
            "include_stop_str_in_output": True,
        }

        val_rewards = evaluate(
            vllm_inference,
            val_prompts,
            val_ground_truths,
            val_sampling_params,
        )
        print(f"Step 0, Val rewards: {val_rewards}")
        run.log(
            {
                f"val/{key}": value
                for key, value in val_rewards.items()
            },
            step=0,
        )

        for step in range(num_rollout_steps):
            start = step * n_prompts_per_rollout_batch
            end = start + n_prompts_per_rollout_batch
            batch = train_dataset[start: end]

            prompts = [
                prompt.format(question=sample["question"])
                for sample in batch
            ]
            repeated_prompts = [
                p
                for p in prompts
                for _ in range(group_size)
            ]
            repeated_ground_truths = [
                extract_ground_truth(sample)
                    for sample in batch
                    for _ in range(group_size)
            ]

            sampling_params = {
                "temperature": sampling_temperature,
                "max_tokens": sampling_max_tokens,
                "n": group_size,
                "seed": seed + step,
                "stop": ["</answer>"],
                "include_stop_str_in_output": True,
            }

            completions = vllm_inference.generate_completions(
                prompts=prompts,
                sampling_params=sampling_params,
            )
            rollout_responses = [response.text for response in completions]

            assert (
                len(prompts) * group_size
                == len(repeated_prompts)
                == len(rollout_responses)
                == len(repeated_ground_truths)
                == rollout_batch_size
            )

            step_loss, step_metadata = grpo_train_step(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_grad_norm=max_grad_norm,
                reward_fn=r1_zero_reward_fn,
                repeated_prompts=repeated_prompts,
                rollout_responses=rollout_responses,
                repeated_ground_truths=repeated_ground_truths,
                group_size=group_size,
                importance_reweighting_method="none",
            )
            vllm_inference.sync_policy_weights(model)
            print(
                f"Step {step + 1}/{num_rollout_steps}, "
                f"loss={step_loss.item():.4f}, "
                f"reward={step_metadata['mean_total_reward']:.4f}"
            )
            log_data = {
                f"train/{key}": (
                    value.detach().item()
                    if isinstance(value, torch.Tensor)
                    else value
                )
                for key, value in step_metadata.items()
            }
            log_data["train/loss"] = step_loss.detach().item()
            

            if (step + 1) % checkpoint_interval == 0:
                checkpoint_path = Path(
                    save_checkpoint_path.format(step + 1)
                )
                model.save_pretrained(checkpoint_path)
                tokenizer.save_pretrained(checkpoint_path)
                torch.save(
                    {
                        "step": step + 1,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state_all(),
                        "python_rng_state": rng.getstate(),
                    },
                    checkpoint_path / "training_state.pt",
                )

            if (step + 1) % val_interval == 0:
                # validation
                val_rewards = evaluate(
                    vllm_inference,
                    val_prompts,
                    val_ground_truths,
                    val_sampling_params,
                )

                print(
                    "-" * 40 + "\n"
                    f"Step: {step + 1}\n"
                    f"Val rewards: {val_rewards}\n"
                    + "-" * 40
                )
                log_data.update({
                    f"val/{key}": value
                    for key, value in val_rewards.items()
                })
                
            run.log(log_data, step=step + 1)
            with open(Path(run.dir) / "metrics.jsonl", "a") as f:
                f.write(
                    json.dumps({
                        "step": step + 1,
                        **log_data,
                    }) + "\n"
                )
    finally:
        try:
            vllm_inference.stop()
        finally:
            run.finish()

    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)