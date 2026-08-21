"""
Bigram Language Model
Wiki page: Bigram Model (Tier 2)

The simplest *learned* language model: a single lookup table mapping each token to a
probability distribution over the next token, trained via gradient descent instead of
counting. Bridges N-gram counting (previous file) and the MLP model (next file).

TODO: implement using the autograd engine from 01_foundations, or plain numpy.
"""
