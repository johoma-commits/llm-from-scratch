"""
DPO (Direct Preference Optimization)
Wiki page: DPO and Alternatives to RLHF (Tier 6)

Trains directly on (chosen, rejected) preference pairs without a separate reward
model or RL loop — the simplification that made preference tuning much more
accessible than PPO-based RLHF.

TODO: implement the DPO loss and compare conceptually against sft.py's approach.
"""
