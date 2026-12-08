from pathlib import Path
from cs336_basics.bpe_tokenizer import (
    BPEtokenizer,
    save_tokenizer,
)


def main():
    train_data_path = "/content/cs336/assignment1/data/TinyStoriesV2-GPT4-train.txt"
    vocab_size = 10000
    special_tokens = ["<|endoftext|>"]

    tokenizer_dir = Path("/content/cs336/assignment1/data/tokenizer")
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    vocab, merges = BPEtokenizer(
        train_data_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
    ).BPEtraining(num_processes=8)

    save_tokenizer(
        vocab,
        merges,
        tokenizer_dir / "vocab.json",
        tokenizer_dir / "merges.json",
    )

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print("Tokenizer saved.")


if __name__ == "__main__":
    main()