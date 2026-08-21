"""
MLP Language Model
Wiki page: MLP Language Model (Tier 2)

Replaces the bigram lookup table with an embedding + hidden layer, so the model can
condition on more than one previous token and generalize across similar contexts
instead of memorizing exact lookups.

TODO: implement embedding table + one hidden layer + softmax output.
"""
