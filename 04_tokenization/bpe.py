"""
Byte Pair Encoding (BPE)
Wiki page: Byte Pair Encoding (BPE) (Tier 4)

Builds a vocabulary by iteratively merging the most frequent adjacent byte/character
pairs. This is what turns raw text into the integer tokens a model actually sees.

TODO: implement merge-counting + encode/decode from scratch on a small corpus.
"""
