from TokenizerBase import *
import regex as re

def merge(ids: list[int], pair: list[int], idx: int) -> list[int]:
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1

    return newids

def get_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    counts = {}
    for consec in zip(ids, ids[1:]):
        counts[consec] = 1 if consec not in counts.items() else counts[consec] + 1

    return counts


GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

"""Using function names and variable names from minbpe so that debugging is easier."""
class RegexTokenizer(Tokenizer):
    def __init__(self, pattern=None):
        super().__init__()
        self.pattern = GPT4_SPLIT_PATTERN if pattern is None else pattern
        self.compiled_pattern = re.compile(self.pattern)
        self.special_tokens = {}
        self.inversed_special_tokens = {}

        return

    def train(self, text: str, vocab_size: int, verbose: bool=False):
        assert vocab_size >= 256, "Vocabulary size must be over 256."
        num_of_merges = vocab_size - 256

        chunks = re.findall(self.compiled_pattern, text)
        ids = [list(char.encode("utf-8") for char in chunks)]

        merges = {} # dict[tuple[int, int], int]
        vocab = {i: bytes(i) for i in range(256)} # dict[int, bytes]
        for i in range(num_of_merges):
            stats = get_stats(ids)
            # sorted_stats = sorted(((v, k) for k, v in stats.items()), reverse=True)
            # top_pair = max(stats, key=stats.get)
            top_pair = max(stats, key=stats.get)
            ids = merge(ids, top_pair, 256 + i)
            merges[top_pair] = 256 + i
            vocab[256 + i] = vocab[top_pair[0]] + vocab[top_pair[1]] # This concatanates bytes.
            # Ex. top_pair is (1, 2).
            # vocab[top_pair[0]] is vocab[1] is b"A".
            # vocab[top_pair[1]] is vocab[2] is b"B".
            # vocab[256 + i] is b"AB".

        self.merges = merges
        self.vocab = vocab
        return

    def register_special_tokens(self, special_tokens: dict[str, int]):
        self.special_tokens = special_tokens
        self.inversed_special_tokens = {x: y for y, x in self.special_tokens}

        return
    
    def _encode_chunks(self, text_bytes: bytes) -> list[int]:
        if len(text_bytes) == 1:
            return
        
        ids = list(text_bytes)

        stats = get_stats(ids) # Gets dict[tuple[int, int], int] mapping occurances of consecutive ints.
        while len(text_bytes) >= 2:
            lowest_rank_merge_pair = min(stats, key=lambda pair: self.merges.get(pair, float("inf")))
            # Iterable uses stats because we are looking for the minimum of consecs that have occurred.
            # Key uses self.merges because we need the merge num, not the number of occurances.
            if lowest_rank_merge_pair is None:
                break
            ids = merge(ids, lowest_rank_merge_pair, self.merges[lowest_rank_merge_pair])
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        chunks = re.findall(self.compiled_pattern, text)
        ids = [list(char.encode("utf-8") for char in chunks)]

        out = []
        for piece in chunks:
            ids_piece = list(char.encode("utf-8") for char in piece) # list[bytes]
            ids_piece_encoded = self._encode_chunks(ids_piece)
            out.extend(ids_piece_encoded)
        return out
    
    def encode(self, text: str, allowed_special: str="none_raise") -> list[int]:
        ids = []
        special = None
        if allowed_special == "none_raise" or allowed_special == "none":
            if allowed_special == "none_raise":
                assert all(tok not in text for tok in self.special_tokens), "Special tokens found in text."
            special = {}
        elif allowed_special == "all":
            special = self.special_tokens
        elif isinstance(allowed_special, set):
            assert all(tok in self.special for tok in allowed_special), "Special token not supported."
        else:
            raise ValueError("allowed_special invalid.")

        if special is not None:
            special_pattern = "(" + "|".join(re.escape(sp) for sp in special) + ")" # Note cpaturing parentheses.
            special_chunks = re.split(special_pattern, text) # Note difference between re.split and re.findall.
            for chunk in special_chunks:
                if chunk in special:
                    ids.append(special[chunk])
                else:
                    ids.extend(self._encode_ordinary(chunk))
                # We use "append" in if because we add one special token.
                # We use "extend" in else because we add multiple ordinary tokens in the iterator.


        return ids