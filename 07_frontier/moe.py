"""
Mixture of Experts (MoE)
Wiki page: Mixture of Experts (MoE) (Tier 7)

Replaces a single dense feedforward block with several "expert" sub-networks plus a
router that picks which experts handle each token — more total parameters without a
proportional increase in compute per token.

TODO: implement a minimal top-k router + a couple of expert MLPs.
"""
