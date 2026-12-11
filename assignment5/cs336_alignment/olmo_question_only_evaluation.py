from vllm_utils import VLLMServer, VLLMCompletion
import json
from pathlib import Path
from drgrpo_grader import question_only_reward_fn

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

if __name__=="__main__":
    model_path = ""
    temperature = 1.0
    max_tokens = 512
    num_generation = 1
    batch_size = 32
    seed = 42

    eval_prompt_path = "cs336_alignment/prompts/question_only.prompt"
    eval_dataset_path = "data/gsm8k/test.jsonl"

    eval_prompt_path = Path(eval_prompt_path)
    eval_dataset_path = Path(eval_dataset_path)

    # load prompts
    with open(eval_prompt_path, "r", encoding="utf-8") as f:
        eval_prompt = f.read()

    eval_dataset = read_jsonl(eval_dataset_path)

    # start vllm engine
    vllm = VLLMServer(model_id=model_path)
    vllm.start()

    prompts = [
        eval_prompt.format(
            question=eval_dataset[j]["question"]
        ) for j in range(len(eval_dataset))
    ]
    answer = [
        eval_dataset[j]["answer"] for j in range(len(eval_dataset))
    ]
    sampling_params = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": num_generation,
        "seed": seed,
    }

    response = vllm.generate_completions(
        prompts,
        sampling_params,
        batch_size=batch_size
    )["text"]

    print(
        question_only_reward_fn(
            response=response,
            ground_truth=answer
        )
    )