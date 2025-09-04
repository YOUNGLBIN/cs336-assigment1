import regex as re
from typing import Tuple, Iterable, Iterator

class BPETokenizer:
    def __init__(self, vocab:dict[int, bytes], merges:list[tuple[bytes, bytes]], special_tokens=None):
        self.vocab = vocab
        self.vocab_reverse = {v: k for k, v in vocab.items()}
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens else []
        self.add_special_tokens()

    @classmethod
    def from_files(cls, vocab_file:str, merges_file:str, special_tokens=None):
        # 根据后缀选择不同load方式
        import pickle
        import json
        if vocab_file.endswith('.pkl'):
            with open(vocab_file, 'rb') as f:
                vocab = pickle.load(f)
        elif vocab_file.endswith('.json'):
            with open(vocab_file, 'r') as f:
                vocab = json.load(f)
        else:
            raise ValueError("Unsupported vocab file format")
        
        if merges_file.endswith('.pkl'):
            with open(merges_file, 'rb') as f:
                merges = pickle.load(f)
        elif merges_file.endswith('.json'):
            with open(merges_file, 'r') as f:
                merges = json.load(f)
        else:
            raise ValueError("Unsupported merges file format")
        
        return cls(vocab, merges, special_tokens)

    def add_special_tokens(self):
        for token in self.special_tokens:
            token_bytes = token.encode('utf-8')
            if token_bytes not in self.vocab.values():
                print(f"special token {token} not in vocab, add it")
                next_id = max(self.vocab.keys()) + 1
                self.vocab[next_id] = token_bytes
    
    def split_by_special_tokens(self, text: str, special_tokens: list[str]) -> list[str]:
        """
        Split on the special tokens
        example: 
            text = "Hello world! <|endoftext|> Great!" 
            special_tokens = "<|endoftext|>"
            result = ['Hello world! ', '<|endoftext|>', ' Great!']
        """
        # 先对special token排序, 长的优先
        special_tokens_sorted = sorted(special_tokens, key=lambda x: -len(x))
        if not special_tokens_sorted:
            parts = [text]
        else:
            pattern = "|".join(re.escape(tok) for tok in special_tokens_sorted)
            parts = re.split('(' + pattern + ')', text)

        return parts

    def encode(self, text:str) -> list[int]:
        tokens = []
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        # 先对text做pretokenize, 保留special token
        parts = self.split_by_special_tokens(text, self.special_tokens)
        for part in parts:
            if part in self.special_tokens:
                tokens.append(self.vocab_reverse[part.encode('utf-8')])
            else:
                for m in re.finditer(PAT, part):
                    word = m.group()
                    # 对每个word进行编码
                    word_tokens = self.encode_word(word)
                    tokens.extend(word_tokens)
        return tokens
    
    def to_bytes_list(self, word: str) -> Tuple[bytes]:
        l = list(tuple(word.encode("utf-8")))
        l = [bytes([x]) for x in l]
        return l
    
    def encode_word(self, word:str) -> list[int]:
        tokens = []
        # 首先将word分割并编码为bytes
        bytes_list = self.to_bytes_list(word)
        for m in self.merges:
            i = 0
            new_bytes_list = []
            while i < len(bytes_list):
                if i < len(bytes_list) - 1 and (bytes_list[i] == m[0] and bytes_list[i+1] == m[1]):
                    new_bytes_list.append(m[0] + m[1])       
                    i += 2
                else:
                    new_bytes_list.append(bytes_list[i])
                    i += 1
            bytes_list = new_bytes_list
        
        for b in bytes_list:
            tokens.append(self.vocab_reverse[b])
        
        return tokens

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for line in iterable:
            tokens = self.encode(line)
            yield from tokens  # 一次性yield一整行的token

    def decode(self, ids: list[int]) -> str:
        decode_b = None
        for id in ids:
            b = self.vocab[id]
            if decode_b is None:
                decode_b = b
            else:
                decode_b += b

        if decode_b is None:
            return ""
        else:
            return decode_b.decode('utf-8', errors='replace')


        



            
