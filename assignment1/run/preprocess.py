from cs336_basics.bpe_tokenizer import tokenizer as Tokenizer
from cs336_basics.training import prepare_data


def main():
    tokenizer = Tokenizer.from_files(
        vocab_filepath="data/tokenizer/vocab.json",
        merges_filepath="data/tokenizer/merges.json",
        special_tokens=["<|endoftext|>"],
    )

    prepare_data(
        dataset_path="data/TinyStoriesV2-GPT4-train.txt",
        tokenizer=tokenizer,
        output_path="data/train_data.bin",
    )

    prepare_data(
        dataset_path="data/TinyStoriesV2-GPT4-val.txt",
        tokenizer=tokenizer,
        output_path="data/val_data.bin",
    )

    print("Data preprocessing completed.")


if __name__ == "__main__":
    main()