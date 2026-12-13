import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel
from cs336_alignment.checkpoint import get_model_and_tokenizer

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
    """
    Tokenize the prompt and output strings, and construct a mask aligned with labels that is 1 for
    response tokens and 0 for other tokens (prompt or padding).
    Args:
    • prompt_strs: list[str] List of prompt strings.
    • output_strs: list[str] List of output strings.
    • tokenizer: PreTrainedTokenizer Tokenizer to use for tokenization.
    Returns:
    • dict[str, torch.Tensor]. Let prompt_and_output_lens be a list containing the lengths of the
    concatenated tokenized prompt and output strings. Then the returned dictionary should have
    the following keys:
        ‣ input_ids torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1): the
        tokenized prompt and output strings, with the final token sliced off.
        ‣ labels torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1): shifted input
        ids, i.e., the input ids without the first token.
        ‣ response_mask torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1): a
        mask aligned with labels, with value 1 where the corresponding label token is part of the
        response and 0 otherwise.
    """
    prompt_ids = tokenizer(
        prompt_strs,
        padding=False,
        add_special_tokens=False,
    ).input_ids
    response_ids = tokenizer(
        output_strs,
        padding=False,
        add_special_tokens=False,
    ).input_ids
    sequences, masks = [], []

    for p, r in zip(prompt_ids, response_ids):
        sequences.append(
            torch.tensor(p + r, dtype=torch.long)
        )
        masks.append(
            torch.tensor(
                [0] * len(p) + [1] * len(r),
                dtype=torch.bool,
            )
        )

    sequences = torch.nn.utils.rnn.pad_sequence(
        sequences,
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    )
    masks = torch.nn.utils.rnn.pad_sequence(
        masks,
        batch_first=True,
        padding_value=False,
    )

    return {
        "input_ids": sequences[:, :-1],
        "labels": sequences[:, 1:],
        "response_mask": masks[:, 1:]
    }


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Args:
    • model: PreTrainedModel HuggingFace model used for scoring (placed on the correct device and
    in inference mode if gradients should not be computed).
    • input_ids: torch.Tensor shape (batch_size, sequence_length), concatenated prompt +
    response tokens as produced by your tokenization method.
    • labels: torch.Tensor shape (batch_size, sequence_length), labels as produced by your
    tokenization method.
    • return_token_entropy: bool If True, also return per-token entropy.
    Returns:
    • dict[str, torch.Tensor].
        ‣ "log_probs" shape (batch_size, sequence_length), conditional log-probabilities
        log 𝑝𝜃(𝑥𝑡 | 𝑥<𝑡).
        ‣ "token_entropy" optional, shape (batch_size, sequence_length), per-token entropy for each
        position (present only if return_token_entropy=True).
    """
    output_logits = model(input_ids).logits
    all_log_probs = torch.log_softmax(output_logits, dim=-1)

    log_probs = torch.gather(
        all_log_probs,
        dim=-1,
        index=labels.unsqueeze(-1)
    ).squeeze(-1)

    response = {
        "log_probs": log_probs,
    }
    if return_token_entropy is True:
        probs = torch.exp(all_log_probs)
        token_entropy = - torch.sum(probs * all_log_probs, dim=-1, keepdim=False)
        response["token_entropy"] = token_entropy
    return response

from typing import Callable, Iterable, Literal
def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute rewards for a list of rollout responses, along with metadata for the reward components.
    Args:
    • reward_fn: Callable[[str, str], dict[str, float]] Scores the rollout responses against the
    ground truths, producing a dict with keys "reward", "format_reward", and "answer_reward".
    • rollout_responses: list[str] Rollouts from the policy. The length of this list is
    rollout_batch_size = n_prompts_per_rollout_batch * group_size.
    • repeated_ground_truths: list[str] The ground truths for the examples. The length of this
    list is rollout_batch_size, because the ground truth for each example is repeated group_size
    times.
    Returns:
    • tuple[torch.Tensor, dict[str, float]].
        ‣ raw_rewards shape (rollout_batch_size,). Unnormalized rewards for each rollout response.
        ‣ metadata Reward statistics to log. At minimum, include the mean total and format rewards
        over the rollout batch.
    """
    raw_rewards = []
    total_reward = 0
    format_reward = 0
    for response, answer in zip(rollout_responses, repeated_ground_truths):
        reward = reward_fn(response, answer)
        raw_rewards.append(reward["reward"])
        total_reward += reward["reward"]
        format_reward += reward["format_reward"]
    total_reward, format_reward = total_reward / len(rollout_responses), format_reward / len(rollout_responses)
    return torch.tensor(raw_rewards), {"mean_format_reward":format_reward, "mean_total_reward":total_reward}


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",      
):
    """
    Compute advantages by applying the requested baseline and normalization within each group.
    Args:
    • raw_rewards: torch.Tensor shape (rollout_batch_size,). Unnormalized rewards for each
    rollout response, where rollout_batch_size = n_prompts_per_rollout_batch * group_size.
    • group_size: int Number of responses per question (group).
    • baseline: Literal["mean", "none"] For this problem, support mean, which subtracts the per-
    group mean reward. Later, none will mean no baseline subtraction.
    • advantage_eps: float Small constant to avoid division by zero in normalization.
    • advantage_normalizer: Literal["std", "none", "mean"] For this problem, support std, which
    divides by the per-group standard deviation. Later, none will mean no normalization and mean
    will mean divide by the per-group mean reward.

    Returns:
    • tuple[torch.Tensor, dict[str, float]].
        ‣ advantages shape (rollout_batch_size,). Group-normalized rewards for each rollout
        response.
        ‣ metadata your choice of other statistics to log (e.g. mean, std, max/min of rewards).
    """
    group_rewards = raw_rewards.reshape(-1, group_size)
    group_mean = torch.mean(
        group_rewards,
        dim=-1,
        keepdim=True,
    )
    group_std = torch.std(
        group_rewards,
        dim=-1,
        keepdim=True,
    )
    if baseline == "mean":
        advantage = group_rewards - group_mean
    elif baseline == "none":
        advantage = group_rewards
    else:
        raise ValueError(f"baseline has illegal value {baseline}")

    if advantage_normalizer == "mean":
        advantage = advantage / (group_mean + advantage_eps)
    elif advantage_normalizer == "std":
        advantage = advantage / (group_std + advantage_eps)
    elif advantage_normalizer == "none":
        advantage = advantage
    else:
        raise ValueError(f"advantage normalizer has illegal value {advantage_normalizer}")

    advantage = advantage.reshape(-1)

    metadata = {
        "num_groups": float(group_rewards.shape[0]),

        # Group-level reward statistics
        "mean_group_reward": group_mean.mean().item(),
        "mean_group_reward_std": group_std.mean().item(),
        "min_group_reward_std": group_std.min().item(),
        "max_group_reward_std": group_std.max().item(),

        "zero_variance_group_ratio": (
            group_std == 0
        ).float().mean().item(),

        "all_zero_group_ratio": (
            (group_rewards == 0).all(dim=-1)
        ).float().mean().item(),

        # Advantage statistics
        "mean_advantage": advantage.mean().item(),
        "std_advantage": advantage.std(correction=0).item(),
        "mean_abs_advantage": advantage.abs().mean().item(),
        "max_abs_advantage": advantage.abs().max().item(),

        "zero_advantage_ratio": (
            advantage == 0
        ).float().mean().item(),
    }
    return advantage, metadata


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal[
        "none", "noclip", "grpo", "gspo"
    ] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    advantages = raw_rewards_or_advantages.reshape(-1, 1)
    valid_tokens = (
        response_mask.bool()
        if response_mask is not None
        else torch.ones_like(policy_log_probs, dtype=torch.bool)
    )
    ratio = None
    ratio_mask = valid_tokens

    if importance_reweighting_method == "none":
        loss = -advantages * policy_log_probs

    elif importance_reweighting_method in ("noclip", "grpo", "gspo"):
        if old_log_probs is None:
            raise ValueError("old_log_probs is required")
        log_ratio = policy_log_probs - old_log_probs.detach()
        if importance_reweighting_method == "gspo":
            if response_mask is None:
                raise ValueError("response_mask is required for GSPO")
            response_lengths = valid_tokens.sum(
                dim=-1, keepdim=True
            )
            sequence_log_ratio = (
                log_ratio.masked_fill(~valid_tokens, 0).sum(dim=-1, keepdim=True)
                / response_lengths.clamp_min(1)
            )
            ratio = sequence_log_ratio.exp()
            ratio_mask = response_lengths > 0
        else:
            ratio = log_ratio.exp()
        if importance_reweighting_method == "noclip":
            loss = -advantages * ratio
        else:
            if cliprange is None:
                raise ValueError("cliprange is required")
            unclipped = advantages * ratio
            clipped = ratio.clamp(
                min=1 - cliprange,
                max=1 + cliprange,
            ) * advantages
            loss = -torch.minimum(unclipped, clipped)
        if importance_reweighting_method == "gspo":
            loss = loss.expand_as(policy_log_probs)

    else:
        raise ValueError(
            f"Illegal method: {importance_reweighting_method}"
        )

    with torch.no_grad():
        zero = policy_log_probs.new_zeros(
            (), dtype=torch.float32
        )
        def safe_mean(x):
            return x.float().mean() if x.numel() > 0 else zero
        metadata = {
            "mean_per_token_loss": safe_mean(loss[valid_tokens]),
            "num_valid_tokens": valid_tokens.sum(),
        }
        if ratio is not None:
            valid_ratios = ratio[ratio_mask]
            valid_advantages = advantages.expand_as(ratio)[ratio_mask]
            r = valid_ratios.float()
            metadata.update({
                "num_ratio_elements": ratio_mask.sum(),
                "ratio_mean": safe_mean(r),
                "ratio_std": r.std(correction=0) if r.numel() else zero,
                "ratio_min": r.min() if r.numel() else zero,
                "ratio_max": r.max() if r.numel() else zero,
            })
            if importance_reweighting_method in ("grpo", "gspo"):
                above = valid_ratios > 1 + cliprange
                below = valid_ratios < 1 - cliprange
                clipped_high = above & (valid_advantages > 0)
                clipped_low = below & (valid_advantages < 0)
                metadata.update({
                    "clip_fraction": safe_mean(
                        clipped_high | clipped_low
                    ),
                    "clip_fraction_high": safe_mean(clipped_high),
                    "clip_fraction_low": safe_mean(clipped_low),
                    "ratio_outside_clip_fraction": safe_mean(
                        above | below
                    ),
                })

    return loss, metadata


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """
    Aggregate the per-token policy-gradient loss according to the response mask and loss-
    normalization strategy.
    Args:
    • per_token_policy_gradient_loss: torch.Tensor Shape (batch_size, sequence_length), the
    per-token policy-gradient loss (to be aggregated across the batch and sequence dimensions in
    the training loop).
    • mask torch.Tensor of shape (batch_size, sequence_length) denoting which positions should be
    included in the loss.
    • loss_normalization: Literal["sequence", "constant"] = "sequence" "sequence": average loss
    over each sequence, then average over sequences; "constant": normalize total loss by a
    constant.
    • normalization_constant: int | None = None The constant to divide total loss by; required if
    loss_normalization = "constant".
    Returns:
    • loss: torch.Tensor A scalar containing the average loss. Make sure you can later call
    backward on this loss.
    """
    batch_loss = torch.sum(
        per_token_policy_gradient_loss * mask, dim=-1,
    )
    batch_len = torch.sum(
        mask, dim=-1,
    )
    if loss_normalization == "sequence":
        batch_loss /= batch_len
        loss = torch.mean(
            batch_loss, dim=-1,
        )
        return loss
    elif loss_normalization == "constant":
        if normalization_constant is None:
            raise ValueError("Normalization Constant should be provided in constant normalization!")
        batch_loss /= normalization_constant
        return torch.sum(
            batch_loss, dim=-1
        )

from torch.optim import Optimizer
def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """
    Execute forward-and-backward passes, with gradient_accumulation_steps microbatches.
    Args:
    • model: PreTrainedModel HuggingFace model to train.
    • tokenizer: PreTrainedTokenizer Tokenizer to use for tokenization.
    • optimizer: Optimizer Optimizer for the model.
    • gradient_accumulation_steps: int Number of microbatches per optimizer step.
    • max_grad_norm: float | None If not None, clip the gradient norm to this value before calling
    optimizer.step().
    • reward_fn: Callable[[str, str], dict[str, float]] Scores the rollout responses against the
    ground truths, producing a dict with keys "reward", "format_reward", and "answer_reward".
    • repeated_prompts: list[str] The prompts for the examples. The length of this list is
    rollout_batch_size, because the prompt for each example is repeated group_size times.
    • rollout_responses: list[str] Rollouts from the policy. The length of this list is
    rollout_batch_size = n_prompts_per_rollout_batch * group_size.
    • repeated_ground_truths: list[str] The ground truths for the examples. The length of this
    list is rollout_batch_size, because the ground truth for each example is repeated group_size
    times.
    • group_size: int Number of responses per question (group).
    • baseline: Literal["mean", "none"] If mean, subtract the per-group mean reward; if none, do
    nothing.
    • advantage_eps: float Small constant to avoid division by zero in normalization.
    • advantage_normalizer: Literal["std", "none", "mean"] If std, divide by the per-group
    standard deviation; if none, do nothing; if mean, divide by the per-group mean reward.
    • importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] "none": no
    importance reweighting; "noclip": apply importance reweighting without clipping; "grpo": do
    PPO/GRPO-style token-level reweighting and clipping; "gspo": do GSPO-style sequence-level
    reweighting and clipping.
    • old_log_probs: torch.Tensor | None Required unless importance_reweighting_method =
    "none"; shape (batch_size, sequence_length).
    • cliprange: float | None = None Clip parameter 𝜀, required when
    importance_reweighting_method is "grpo" or "gspo".
    • loss_normalization: Literal["sequence", "constant"] = "sequence" "sequence": average loss
    over each sequence, then average over sequences; "constant": normalize total loss by a constant
    (fixed for all of training).
    • normalization_constant: int | None = None The constant to divide total loss by; required if
    loss_normalization = "constant".
    Returns:
    • tuple[torch.Tensor, dict[str, torch.Tensor]].
        ‣ loss scalar tensor. The batch loss, adjusted for gradient accumulation. We return this so we
        can log it.
        ‣ metadata Dict with metadata from the underlying loss call, gradient norm before clipping,
        and any other statistics you might want to log.
    """
    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn=reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
    )

    advantages, advantage_metadata = compute_group_normalized_rewards(
        raw_rewards=raw_rewards,
        group_size=group_size,
        baseline=baseline,
        advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer,
    )

    tokenized = tokenize_prompt_and_output(
        prompt_strs=repeated_prompts,
        output_strs=rollout_responses,
        tokenizer=tokenizer,
    )
    input_ids = tokenized["input_ids"]
    labels = tokenized["labels"]
    response_mask = tokenized["response_mask"]

    batch_size = len(rollout_responses)
    assert batch_size % gradient_accumulation_steps == 0
    micro_batch_size = batch_size // gradient_accumulation_steps
    # records
    metadata = {
        **reward_metadata,
        **advantage_metadata,
    }
    total_loss = torch.zeros(
        (), device=model.device, dtype=torch.float32
    )
    microbatch_metadata = []

    optimizer.zero_grad()
    for start in range(0, batch_size, micro_batch_size):
        end = start + micro_batch_size

        micro_batch_inputs = input_ids[start: end]
        micro_batch_labels = labels[start: end]
        micro_batch_mask = response_mask[start: end]
        micro_batch_advantages = advantages[start: end]
        micro_old_log_probs = (
            old_log_probs[start:end].detach()
            if old_log_probs is not None
            else None
        )

        micro_batch_log_probs = get_response_log_probs(
            model,
            input_ids=micro_batch_inputs,
            labels=micro_batch_labels,
        )["log_probs"]

        per_token_policy_loss, loss_metadata = compute_policy_gradient_loss(
            raw_rewards_or_advantages=micro_batch_advantages,
            policy_log_probs=micro_batch_log_probs,
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=micro_old_log_probs,
            cliprange=cliprange,
            response_mask=micro_batch_mask,
        )

        gradient_loss = aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_policy_loss,
            mask=micro_batch_mask,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )

        if loss_normalization == "sequence":
            gradient_loss = gradient_loss / gradient_accumulation_steps

        # Logging
        total_loss += gradient_loss.detach()
        microbatch_metadata.append({
            key: value.detach()
            for key, value in loss_metadata.items()
        })

        gradient_loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=max_grad_norm,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # logging
    metadata.update({
        "loss": total_loss,
        "grad_norm": grad_norm.detach(),
        "mean_response_length": (
            response_mask.sum(dim=-1).float().mean()
        ),
    })

    # Aggregate microbatch metadata
    for key in ["mean_per_token_loss", "ratio_mean", "clip_fraction"]:
        if all(key in m for m in microbatch_metadata):
            metadata[key] = torch.stack([
                m[key] for m in microbatch_metadata
            ]).mean()

    return total_loss, metadata
