import torch
import torch.nn.functional as F
from pathlib import Path
from data import *

BLOCK_SIZE = 5

_NAMES_FILE = Path(__file__).with_name('names.txt')
words = import_words(_NAMES_FILE, encoding_method='utf-8')
split = split_words(words)
vocab = build_vocab(words, block_size=BLOCK_SIZE)
def _build(_words):
    X, Y = [], []
    for word in _words:
        code = vocab.encode(word)
        for i in range(len(code) - vocab.block_size):
            X.append(code[i: i + vocab.block_size]) # Context.
            Y.append(code[i + vocab.block_size]) # Output.
    return torch.tensor(X), torch.tensor(Y)
X, Y = _build(split[0])
Xval, Yval = _build(split[1])
Xtest, Ytest = _build(split[2])

# Calculates accuracy of gradient computed.
def cmp(s, dt, t):
    ex = torch.all(dt == t.grad).item()
    app = torch.allclose(dt, t.grad)
    maxdiff = (dt - t.grad).abs().max().item()
    print(f'{s: 15s}  |  exeact: {str(ex): 5s}  |  approx: {str(app): 5s}  |  max diff: {maxdiff}')

    return

"""Save this for later. =D"""