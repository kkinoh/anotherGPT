# Amanus: from-scratch language models (learning)

A from-scratch implementation of the language-model stack, written while
following Andrej Karpathy's "Neural Networks: Zero to Hero" series:
micrograd's autograd engine, character-level bigram/MLP models, and a
GPT-style transformer.

This is a learning project, not original research.

## Layout

- `Micrograd_Implementation/` — scalar autograd engine and MLP
- `Makemore/` — character-level bigram, MLP, BatchNorm experiments
- `GPT/` — GPT-style model and training code
- `ThirdParty/nanoGPT/` — vendored copy of karpathy/nanoGPT, kept as a
  reference. The `model.py` and `train.py` used by this project are
  rewritten in this repository; the vendored copy is not presented as
  original work.

## Attribution

- Series: https://karpathy.ai/zero-to-hero.html
- Original micrograd: https://github.com/karpathy/micrograd (MIT)
- nanoGPT: https://github.com/karpathy/nanoGPT (MIT).
  `ThirdParty/nanoGPT/` contains the original repository and its LICENSE
  for reference.
- `build-nanogpt` is not included in this repository; it is only referenced
  for learning.
- This is a learning reproduction, not original research.

## License

MIT. See `LICENSE`.
