import regex as re
from collections import defaultdict
import os
from typing import Dict, List, Tuple, Set, BinaryIO
from multiprocessing import Process, Queue, cpu_count
import pickle
import gc


def find_chunk_boundaries(
    file: BinaryIO, 
    desired_num_chunks: int, 
    split_special_token: bytes
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), (
        "Must represent special token as a bytestring"
    )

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

def pre_tokenize(chunk, special_tokens:List[str]):
    # pdb.set_trace()
    pre_tokens_cnt = defaultdict(int)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    texts = re.split("|".join(map(re.escape, special_tokens)), chunk)
    
    for text in texts:
        for m in re.finditer(PAT, text):
            word = m.group(0)
            pre_tokens_cnt[to_bytes_tuple(word)] += 1   # key of pre_tokens_cnt e.g. (b'H', b'e', b'l', b'l', b'o')
    return pre_tokens_cnt


def worker(chunk, special_tokens:List[str], q:Queue):
    pre_tokens_cnt = pre_tokenize(chunk, special_tokens)
    q.put(pre_tokens_cnt)

def to_bytes_tuple(word: str) -> Tuple[bytes]:
        l = list(tuple(word.encode("utf-8")))
        l = [bytes([x]) for x in l]
        return tuple(l)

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

def train_bpe(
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
    num_processes = 4
    chunk_list = []
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            f, num_processes, "<|endoftext|>".encode("utf-8"))
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode('utf-8')
            chunk_list.append(chunk)

    pre_tokens_cnt = defaultdict(int)

    processes = []
    q = Queue()
    for chunk in chunk_list:
        p = Process(target=worker, args=(chunk, special_tokens, q))
        p.start()
        processes.append(p)

    pre_tokens_cnt_list = [q.get() for _ in processes]

    print("chunk_list处理完毕")
    
    # 确保所有进程正确退出
    for p in processes:
        p.join(timeout=10)
        if p.is_alive():
            print(f"进程 {p.pid} 卡住，强制终止")
            p.terminate()  # 强制终止卡住的进程
            p.join()
    
    # 立即清理大对象
    del chunk_list
    gc.collect()

        
    for pre_token_cnt in pre_tokens_cnt_list:
        for k, v in pre_token_cnt.items():
            pre_tokens_cnt[k] += v
    del pre_tokens_cnt_list
    gc.collect()
    
    # convert pre_tokens_cnt to list, convenient to index
    pre_token_cnt_list = [[k, v] for k, v in pre_tokens_cnt.items()]
    del pre_tokens_cnt
    gc.collect()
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
        if len(merges) % 5000 == 0:
            print(f'当前vocab大小: {len(vocab)}')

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

def main():
    input_path = r'E:\大模型学习\stanford-cs336\assignment1-basics\data\TinyStoriesV2-GPT4-train.txt'
    vocab_size = 10000
    special_tokens = ['<|endoftext|>']

    vocab_file = r'E:\大模型学习\stanford-cs336\assignment1-basics\data\vocab.pkl'
    merges_file = r'E:\大模型学习\stanford-cs336\assignment1-basics\data\merges.pkl'

    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    # 序列化存储
    with open(vocab_file, 'wb') as f:
        pickle.dump(vocab, f)

    with open(merges_file, 'wb') as f:
        pickle.dump(merges, f)

if __name__ == '__main__':
    main()
