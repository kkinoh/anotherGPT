# import regex as re
# import unicodedata
from TokenizerBase import *
"""
ids = [] # ...

def get_stats(ids: list[int]):
    counts = {}
    for consec in zip(ids, ids[1:]):
        counts[consec] = 1 if consec not in counts.items() else counts[consec] + 1

    return counts

# stats = get_stats(ids)
# sorted_stats = sorted(((v, k) for k, v in stats.items()), reverse=True)

# top_pair = max(stats, key=stats.get)

def merge(ids: list[int], pair: list[int], idx: int):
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


tokens = []
vocab_size = 276
num_merges = vocab_size - 256
ids = list(tokens)

merges = {}
for i in range(num_merges):
    stats = get_stats(ids)
    # sorted_stats = sorted(((v, k) for k, v in stats.items()), reverse=True)
    # top_pair = max(stats, key=stats.get)
    top_pair = max(stats, key=stats.get)
    ids = merge(ids, top_pair, 256 + i)
    merges[top_pair] = 256 + i



"""
"""Below: Exercise from minbpe."""


class BasicTokenizer(Tokenizer):
    def __init__(self):
        super().__init__()

        return

    def train(self, text: str, vocab_size: int, verbose: bool=False):
        assert vocab_size >= 256, "Vocabulary size must be over 256."
        num_merges = vocab_size - 256

        ids = list(text.encode("utf-8"))
        merges = {}

        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            top_pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = merge(ids, top_pair, idx)
            merges[top_pair] = idx
            # merges[idx] = merges[top_pair[0]] + merges[top_pair[1]]
            if verbose:
                print(f"merge {i + 1}/{num_merges}: {top_pair} -> {idx} had {stats[top_pair]} occurrences")

        self.merges = merges
        self.vocab = self._build_vocab()

        return

    def encode(self, text: str) -> list[int]:
        result = list(text.encode("utf-8"))
        
        while len(result) >= 2:
            stats = get_stats(result)
            """
            sorted_stats = sorted(((v, k) for k, v in stats.items()), reverse=True)
            top_pair = max(stats, key=stats.get)
            result = merge(result, top_pair, i)
            """
            pair = min(stats, key=lambda pair: self.merges.get(pair, float("inf")))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            result = merge(result, pair, idx)

        return result

    def decode(self, ids: list[int]) -> str:
        result = b"".join(self.vocab[curr] for curr in ids)
        result = result.decode("utf-8", errors="replace")
        return result


# GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
# split_pattern = re.compile(GPT4_SPLIT_PATTERN)

# import tiktoken

# GPT-2: does not merge spaces.
# enc2 = tiktoken.get_encoding("gpt2")

# GPT-4: merges spaces.
# enc4 = tiktoken.get_encoding("cl100k_base")


