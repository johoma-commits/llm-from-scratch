"""
Speculative Decoding
Wiki page: Speculative Decoding (Tier 7)

Uses a small, fast "draft" model to propose several tokens ahead, then verifies them
in one batched pass of the large model — trading extra compute for lower latency.

TODO: implement with two toy models of different sizes from Tier 3.
"""
