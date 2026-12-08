from cs336_basics.bpe_tokenizer import tokenizer as Tokenizer
from cs336_basics.training import prepare_data


def main():
    tokenizer = Tokenizer.from_files(
        vocab_filepath="/content/cs336/assignment1/data/tokenizer/vocab.json",
        merges_filepath="/content/cs336/assignment1/data/tokenizer/merges.json",
        special_tokens=["<|endoftext|>"],
    )

    prepare_data(
        dataset_path="/content/cs336/assignment1/data/TinyStoriesV2-GPT4-train.txt",
        tokenizer=tokenizer,
        output_path="/content/cs336/assignment1/data/train_data.bin",
    )

    prepare_data(
        dataset_path="/content/cs336/assignment1/data/TinyStoriesV2-GPT4-valid.txt",
        tokenizer=tokenizer,
        output_path="/content/cs336/assignment1/data/val_data.bin",
    )

    print("Data preprocessing completed.")


if __name__ == "__main__":
    main()