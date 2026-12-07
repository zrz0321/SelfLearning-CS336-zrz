import os
from typing import BinaryIO
import regex as re
from collections import Counter
from collections.abc import Iterable, Iterator
from multiprocessing import Pool
import json

class tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        """
        Construct a tokenizer from a given vocabulary, list of merges, and (optionally) a list of special tokens. This function should accept
        the following parameters:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
        special_tokens: list[str] | None = None
        """
        self.vocab = vocab
        self.special_tokens = special_tokens or []

        # bytes -> token ID
        self.byte_to_id = {
            token: token_id
            for token_id, token in vocab.items()
        }

        # token pair -> merge priority
        self.merge_ranks = {
            pair: rank
            for rank, pair in enumerate(merges)
        }


    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None
    ):
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            vocab = {
                int(token_id): bytes.fromhex(token)
                for token_id, token in json.load(f).items()
            }

        with open(merges_filepath, "r", encoding="utf-8") as f:
            merges = [
                (bytes.fromhex(a), bytes.fromhex(b))
                for a, b in json.load(f)
            ]

        return cls(vocab, merges, special_tokens)


    def _merge(self, tokens, pair):
        ### merge all the target pairs in the tokens
        result = []
        i = 0
        while i < len(tokens):
            if (
                i + 1 < len(tokens)
                and (tokens[i], tokens[i + 1]) == pair
            ):
                result.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        return tuple(result)


    def _bpe(self, tokens):
        while len(tokens) > 1:
            pairs = zip(tokens, tokens[1:])
            best_pair = min(
                pairs,
                key = lambda pair: self.merge_ranks.get(
                    pair, float("inf")
                )
            )

            if best_pair not in self.merge_ranks:
                break

            tokens = self._merge(tokens, best_pair)

        return tokens


    def _pre_tokenize(self, text:str):
        """
        pre tokenize the text into seperate words, leaving the special tokens
        """
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        special_pattern = "|".join(
            re.escape(token)
            for token in sorted(self.special_tokens, key=len, reverse=True)
        )

        segments = (
            re.split(f"({special_pattern})", text)
            if special_pattern
            else [text]
        )

        token_list = []
        for segment in segments:
            if not segment:
                continue

            if segment in self.special_tokens:
                token_list.append(segment)
                continue

            for match in re.finditer(PAT, segment):
                tokens = match.group().encode("utf-8")
                tokens = tuple(bytes([i]) for i in tokens)

                token_list.append(tokens)

        return token_list


    def encode(self, text:str) -> list[int]:
        token_ids = []

        for token in self._pre_tokenize(text):
            # Special token
            if isinstance(token, str):
                token_ids.append(
                    self.byte_to_id[token.encode("utf-8")]
                )
                continue

            # Normal token
            merged_tokens = self._bpe(token)

            token_ids.extend(
                self.byte_to_id[t] for t in merged_tokens
            )

        return token_ids


    def encode_iterable(
            self, iterable: Iterable[str]
        ) -> Iterator[int]:
            for text in iterable:
                yield from self.encode(text)


    def decode(self, token_ids: list[int]) -> str:
        text_bytes = b"".join(
            self.vocab[token_id] for token_id in token_ids
        )
        return text_bytes.decode("utf-8", errors="replace")


class BPEtokenizer:
    """
    Deliverable: Write a function that, given a path to an input text file, trains a (byte-level) BPE
    tokenizer. Your BPE training function should handle (at least) the following input parameters:
    Input·
    input_path: str
        Path to a text file with BPE tokenizer training data.
    vocab_size: int
        A positive integer that defines the maximum final vocabulary size (including
        the initial byte vocabulary, vocabulary items produced from merging, and any special tokens).
    special_tokens: list[str]
        A list of strings to add to the vocabulary. During training, treat
        them as hard boundaries that prevent merges across their spans, but do not include them when
        computing merge statistics.

    Your BPE training function should return the resulting vocabulary and merges:
    Output
    vocab: dict[int, bytes]
        The tokenizer vocabulary, a mapping from int (token ID in the
        vocabulary) to bytes (token bytes).
    merges: list[tuple[bytes, bytes]]
        A list of BPE merges produced from training. Each list
        item is a tuple of bytes (<token1>, <token2>), representing that <token1> was merged with
        <token2>. The merges should be ordered by order of creation.
    """
    def __init__(self, input_path: str, vocab_size: int, special_tokens: list[str]):
        self.input_path = input_path
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens

        self.init_vocab()


    def init_vocab(self
                   ) -> dict[int, bytes]:
        self.vocab = {i: bytes([i]) for i in range (256)}
        for i, token in enumerate(self.special_tokens, start=256):
            self.vocab[i] = token.encode("utf-8")

   
    def _pt_get_chunk_boundarys(
            self,
            file: BinaryIO,
            desired_num_chunks: int,
            split_special_token: bytes,
        ) -> list[int]:
        """
        pt denotes pre tokenization stages
        get the chunk boundarys for multiprocessing in pt stage
        """
        assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"
        # Get total file size in bytes
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)

        chunk_size = file_size // desired_num_chunks
    
        # Initial guesses for chunk boundary locations, uniformly spaced
        # Chunks start on previous index, don't include last index
        chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
        chunk_boundaries[-1] = file_size
    
        mini_chunk_size = 4096  # Read ahead by 4k bytes at a time
    
        for bi in range(1, len(chunk_boundaries) - 1):
            initial_position = chunk_boundaries[bi]
            file.seek(initial_position)  # Start at boundary guess
            while True:
                mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk
    
                # If EOF, this boundary should be at the end of the file
                if mini_chunk == b"":
                    chunk_boundaries[bi] = file_size
                    break
    
                # Find the special token in the mini chunk
                found_at = mini_chunk.find(split_special_token)
                if found_at != -1:
                    chunk_boundaries[bi] = initial_position + found_at
                    break
                initial_position += mini_chunk_size
    
        # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
        return sorted(set(chunk_boundaries))

    @staticmethod
    def _pre_tokenize_chunk_single(file_path, start, end, special_pattern, PAT):
        # Each process maintains its own counter
        local_counts = Counter()

        # Each process opens the file independently
        with open(file_path, "rb") as f:
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")

        segments = (
            re.split(special_pattern, chunk)
            if special_pattern
            else [chunk]
        )

        for segment in segments:
            for match in re.finditer(PAT, segment):
                token = match.group().encode("utf-8")
                token = tuple(bytes([i]) for i in token)

                local_counts[token] += 1

        return local_counts


    def BPEtraining(
            self,
            num_processes=8,
    ):
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        with open(self.input_path, "rb") as f:
            boundaries = self._pt_get_chunk_boundarys(f,
                                                            num_processes,
                                                            b"<|endoftext|>")

        pre_token_counts: dict[tuple[bytes, ...], int] = {}
        token_counts: dict[tuple[bytes, bytes], int] = {}
        pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = {}

        special_pattern = "|".join(
            re.escape(token)
            for token in sorted(self.special_tokens, key=len, reverse=True)
        )

        pre_token_counts = Counter()
        tasks = [
            (self.input_path, start, end, special_pattern, PAT)
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ]
        
        with Pool(processes=num_processes) as pool:
            results = pool.starmap(self._pre_tokenize_chunk_single, tasks)

        for local_counts in results:
            pre_token_counts.update(local_counts)


        # BPE initialize
        for word, cnt in pre_token_counts.items():
            for pair in zip(word, word[1:]):
                token_counts[pair] = token_counts.get(pair, 0) + cnt

                if pair not in pair_to_words:
                    pair_to_words[pair] = set()
                pair_to_words[pair].add(word)

        # BPE merges
        merges = []
        current_vocab_size = len(self.vocab)
        while current_vocab_size < self.vocab_size and token_counts:
            # the token pair that needs to be merged
            max_pair = max(
                token_counts,
                key=lambda pair: (token_counts[pair], pair),
            )

            # add to vocabulary
            merged_token = max_pair[0] + max_pair[1]
            self.vocab[current_vocab_size] = merged_token
            current_vocab_size = len(self.vocab)
            merges.append(max_pair)

            # merge the token pair
            for word in list(pair_to_words[max_pair]):
                new_word = []
                i = 0

                while i < len(word):
                    if i + 1 < len(word) and word[i] == max_pair[0] and word[i+1] == max_pair[1]:
                        new_word.append(merged_token)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_word = tuple(new_word)

                cnt = pre_token_counts.pop(word)
                pre_token_counts[new_word] = pre_token_counts.get(new_word, 0) + cnt

                # delete old pairs
                old_pairs = Counter(zip(word, word[1:]))
                for pair, n in old_pairs.items():
                    token_counts[pair] -= n * cnt
                    pair_to_words[pair].remove(word)

                    if token_counts[pair] == 0:
                        del token_counts[pair]

                    if not pair_to_words[pair]:
                        del pair_to_words[pair]

                # append new pairs
                new_pairs = Counter(zip(new_word, new_word[1:]))
                for pair, n in new_pairs.items():
                    token_counts[pair] = token_counts.get(pair, 0) + n * cnt
                    if pair not in pair_to_words:
                        pair_to_words[pair] = set()
                    pair_to_words[pair].add(new_word)

            # debug
            assert max_pair not in token_counts
            assert max_pair not in pair_to_words
            assert token_counts.keys() == pair_to_words.keys()
            assert all(cnt > 0 for cnt in token_counts.values())

        return self.vocab, merges


import json
def save_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_filepath: str,
    merges_filepath: str,
):
    with open(vocab_filepath, "w", encoding="utf-8") as f:
        json.dump(
            {
                str(token_id): token.hex()
                for token_id, token in vocab.items()
            },
            f
        )

    with open(merges_filepath, "w", encoding="utf-8") as f:
        json.dump(
            [
                (a.hex(), b.hex())
                for a, b in merges
            ],
            f
        )