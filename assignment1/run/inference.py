from cs336_basics.bpe_tokenizer import tokenizer as Tokenizer
import cs336_basics.module
from cs336_basics.module import Transformer_LM
import torch
from cs336_basics.training import decoding

def inference(
        prompt: str,
        model_path: str,
        tokenizer_path: str,
        vocab_size = 10000,
        context_length = 256,
        d_model = 512,
        d_ff =1344,
        rope_theta = 10000,
        num_layers = 4,
        num_heads = 16,
        max_new_tokens = 1024,
        temperature: float = 0.8,
        top_p: float = 0.8,
        end_token:str = "<|endoftext|>"
):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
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
    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True,
        )
    )
    model.eval()
    tokenizer = Tokenizer.from_files(
            vocab_filepath=f"{tokenizer_path}/vocab.json",
            merges_filepath=f"{tokenizer_path}/merges.json",
            special_tokens=["<|endoftext|>"],
        )
    with torch.no_grad():
        output_str = decoding(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            end_token=end_token,
        )
    return output_str

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Transformer LM Inference"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Input prompt",
        required=True,
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default="./model/storyLM.pt",
        help="Path to model weights",
        required=True,
    )

    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="./tokenizer/",
        help="Path to tokenizer",
        required=True,
    )

    parser.add_argument(
            "--max_new_tokens",
            type=int,
            default=1024,
            help="Number of maximum generated tokens",
        )
    
    parser.add_argument(
                "--max_new_tokens",
                type=int,
                default=1024,
                help="Number of maximum generated tokens",
            )

    parser.add_argument(
                    "--temperature",
                    type=float,
                    default=0.8,
                    help="Temperature for inference",
                )

    parser.add_argument(
                        "--top_p",
                        type=float,
                        default=0.8,
                        help="Top_p for inference",
                    )
    parser.add_argument
    args = parser.parse_args()
    output_str = inference(
        prompt=args.prompt,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print(
        "---Inference Result---\n",
        args.prompt + output_str,
        "-"*22+"\n",
        )