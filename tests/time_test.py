import time
import os
import regex as re
from typing import Dict, Tuple
from collections import defaultdict

def update(pair_counts:defaultdict[tuple[bytes, bytes], int], pair_indices:defaultdict[tuple[bytes, bytes], set[int]], new_pre_token:tuple[bytes], old_pre_token:tuple[bytes], cnt:int, index:int):
    for i in range(len(old_pre_token) - 1):
        pair = (old_pre_token[i], old_pre_token[i + 1])
        pair_counts[pair] -= cnt
        if index in pair_indices[pair]:
            pair_indices[pair].remove(index)

    for i in range(len(new_pre_token) - 1):
        pair = (new_pre_token[i], new_pre_token[i + 1])
        pair_counts[pair] += cnt
        pair_indices[pair].add(index)

def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """

    # Step 1: Initialize Vocabulary
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256

    special_token_bytes = [token.encode("utf-8") for token in special_tokens]
    for token_bytes in special_token_bytes:
        if token_bytes not in vocab.values():
            vocab[next_id] = token_bytes
            next_id += 1

    # Step 2: Pre-tokenization
    pre_tokens_cnt = defaultdict(int)

    def to_bytes_tuple(word: str) -> Tuple[bytes]:
        l = list(tuple(word.encode("utf-8")))
        l = [bytes([x]) for x in l]
        return tuple(l)

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    chunks = re.split("|".join(map(re.escape, special_tokens)), text)
    
    for chunk in chunks:
        for m in re.finditer(PAT, chunk):
            word = m.group(0)
            pre_tokens_cnt[to_bytes_tuple(word)] += 1   # key of pre_tokens_cnt e.g. (b'H', b'e', b'l', b'l', b'o')

    pre_token_cnt_list = [[k, v] for k, v in pre_tokens_cnt.items()]
    del pre_tokens_cnt
    # Step 3: Compute BPE Merges
    merges = []

    # init pre_token count 
    pair_counts = defaultdict(int)
    pair_indices = defaultdict(set)

    # Count all adjacent byte pairs
    for i, (token, cnt) in enumerate(pre_token_cnt_list):
        for j in range(len(token) - 1):
            pair = (token[j], token[j + 1])
            pair_counts[pair] += cnt
            pair_indices[pair].add(i)

    while len(vocab) < vocab_size:

        if not pair_counts:
            break  # No more pairs to merge

        # Find the most frequent pair(s)
        max_count = max(pair_counts.values())
        candidates = [k for k, v in pair_counts.items() if v == max_count]
        best_pair = max(candidates)

        a, b = best_pair

        # Create new token
        new_token = a + b
        vocab[next_id] = new_token
        next_id += 1

        # update pair_counts and pair_indices
        old_new_pre_token_list = []
        for i in pair_indices[best_pair]:
            old_pre_token = pre_token_cnt_list[i][0]
            new_pre_token = []
            j = 0
            while j < len(old_pre_token):
                if j < len(old_pre_token) - 1 and old_pre_token[j:j+2] == best_pair:
                    new_pre_token.append(new_token)
                    j += 2
                else:
                    new_pre_token.append(old_pre_token[j])
                    j += 1
            new_pre_token = tuple(new_pre_token)
            old_new_pre_token_list.append((old_pre_token, new_pre_token, pre_token_cnt_list[i][1], i))
            pre_token_cnt_list[i][0] = new_pre_token
        
        for old_pre_token, new_pre_token, cnt, index in old_new_pre_token_list:
            update(pair_counts, pair_indices, new_pre_token, old_pre_token, cnt, index)

        # Record the merge
        merges.append((a, b))

    return vocab, merges

if __name__ == '__main__':
    os.chdir(r"E:\大模型学习\stanford-cs336\assignment1-basics\tests")
    input_path = r".\fixtures\corpus.en"
    start_time = time.time()
    _, _ = run_train_bpe(
        input_path=input_path,
        vocab_size=500,
        special_tokens=["<|endoftext|>"],
    )
    end_time = time.time()
    print(end_time - start_time)