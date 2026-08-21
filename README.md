# llm-from-scratch

Companion code repo for a Karpathy-style LLM wiki. Each script/notebook here is small,
self-contained, and meant to be read end-to-end in one sitting. The wiki (in Capacities)
holds the intuition and math for each concept; this repo holds the runnable proof.

## How to run anything here

```bash
git clone <your-repo-url>
cd llm-from-scratch
python3 01_foundations/autograd.py        # plain script
# or, for the notebook version:
pip install jupyter
jupyter lab 01_foundations/autograd.ipynb
```

No external dependencies until Tier 3 (where you'll want `torch` or plain `numpy` —
noted per-file below as they're filled in).

## Structure — mirrors the wiki tiers

| Folder | Tier | Status |
|---|---|---|
| `01_foundations/` | Tier 1 — Neural nets from scratch | `autograd.py` + `.ipynb` done |
| `02_language_modeling/` | Tier 2 — Language modeling basics | scaffolded, empty |
| `03_transformer/` | Tier 3 — The Transformer | scaffolded, empty |
| `04_tokenization/` | Tier 4 — Tokenization | scaffolded, empty |
| `05_scaling/` | Tier 5 — Scaling & training practicalities | scaffolded, empty |
| `06_alignment/` | Tier 6 — Alignment & post-training | scaffolded, empty |
| `07_frontier/` | Tier 7 — Modern/frontier topics | scaffolded, empty |

"Scaffolded" means the folder and filenames exist as placeholders with a one-line
docstring describing what belongs there — fill them in as you work through the wiki.

## Wiki linking convention

Each Capacities concept page should link to a specific file here, e.g.:
`01_foundations/autograd.py` → **Autograd Engine** + **Backpropagation** pages.
