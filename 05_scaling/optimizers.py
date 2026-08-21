"""
Optimizers (SGD -> Momentum -> Adam -> AdamW)
Wiki page: Optimizers (Tier 5)

Implements each optimizer as a small step up from the last, so the progression itself
is the explanation: plain SGD, then momentum, then adaptive per-parameter learning
rates (Adam), then decoupled weight decay (AdamW).

TODO: implement each variant, test on a toy loss surface.
"""
