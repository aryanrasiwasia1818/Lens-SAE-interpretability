# 🔍 Lens

**Sparse-autoencoder interpretability + feature steering for open LLMs — a mini "Golden Gate Claude", built from scratch.**

Lens trains a sparse autoencoder (SAE) on the residual-stream activations of GPT-2 small, decomposes them into thousands of human-interpretable features, shows you exactly what makes each feature fire, and then **causally steers the model's behavior by pinning a single feature's activation** during generation — the same technique behind Anthropic's [Golden Gate Claude](https://www.anthropic.com/news/golden-gate-claude).

The SAE itself (architecture, training loop, decoder-norm constraint, dead-feature resampling) is implemented from scratch in PyTorch. [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) is used only for what it's best at: hooking the model's internals.

> New here? Read **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)** first — it explains the whole project in plain English, with a workflow diagram.

---

## Quickstart (local)

### Option A — one-command setup (recommended)

**macOS / Linux:**

```bash
git clone <your-repo-url> lens && cd lens
chmod +x install.sh
./install.sh
```

**Windows (PowerShell):**

```powershell
git clone <your-repo-url> lens; cd lens
.\install.ps1
```

The script finds Python 3.10+, creates a `.venv`, installs everything (torch picks the right build for your hardware automatically), runs a sanity check, and runs the unit tests. That's the entire setup.

### Option B — manual setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q                        # optional: verify the install
```

### Run the pipeline

```bash
source .venv/bin/activate

# Laptop-friendly end-to-end run (~15-30 min on CPU, minutes on GPU/Apple Silicon)
lens pipeline --config configs/tiny.yaml

# Open the interactive viewer (browse features, run steering live)
lens view
```

For a higher-quality dictionary (recommended if you have an NVIDIA GPU or Apple Silicon):

```bash
lens pipeline --config configs/default.yaml
```

The first run downloads GPT-2 small (~500 MB) and a small text dataset from Hugging Face; both are cached afterwards.

### Steer from the terminal

After the pipeline finishes, pick a feature index from the viewer (or `runs/<run>/analysis/features.json`) and:

```bash
lens steer --config configs/tiny.yaml \
  --feature 4213 \
  --prompt "I went for a walk and saw" \
  --strength 8 --mode clamp
```

You'll get baseline vs steered continuations side by side — same prompt, same seed, the only difference being one feature's activation.

---

## Commands

| Command | What it does |
|---|---|
| `lens extract --config <yaml>` | Run GPT-2 over text, capture residual-stream activations at one layer, stream them to disk |
| `lens train --config <yaml>` | Train the SAE (dictionary learning with L1 sparsity) on those activations |
| `lens analyze --config <yaml>` | Find each feature's top-activating examples on held-out text + auto-label them |
| `lens steer --feature N --prompt "..."` | Compare baseline vs steered generation for one feature |
| `lens view` | Launch the Streamlit viewer (training curves, feature browser, steering playground) |
| `lens pipeline --config <yaml>` | extract → train → analyze in one go |

All artifacts land in `runs/<run_name>/` — activations, SAE checkpoints, training metrics (JSONL), and `features.json`. The viewer auto-discovers every run in that folder.

## Configuration

Everything is driven by one YAML file (see `configs/`):

- **`configs/tiny.yaml`** — runs anywhere, including CPU-only laptops. 400k tokens, 8× expansion (6,144 features). Demo-grade quality.
- **`configs/default.yaml`** — 4M tokens, 16× expansion (12,288 features). Wants a GPU or Apple Silicon, but will run (slowly) on CPU.

Useful knobs: `model.hook_point` (which layer to interpret), `sae.expansion_factor` (dictionary size), `sae.l1_coefficient` (sparsity/reconstruction trade-off), `data.total_tokens` (training corpus size). Device is auto-detected (`cuda` → `mps` → `cpu`); override with `model.device`.

## What "good" looks like

The training tab of the viewer reports the numbers that matter for an SAE:

- **Variance explained** — how faithfully the SAE reconstructs the residual stream (higher is better; 90%+ is solid for these configs).
- **L0** — average number of active features per token (tens, not thousands — that's the "sparse" in sparse autoencoder).
- **Dead features** — dictionary entries that never fire (kept low by resampling).

And the proof of interpretability is behavioral: clamp a feature like `fires on 'Monday', 'Tuesday', 'Friday'` to 8× its natural maximum and watch generations bend toward weekdays.

## Project structure

```
lens/
├── install.sh / install.ps1      # one-shot local setup
├── configs/                      # tiny.yaml (laptop) + default.yaml (GPU)
├── src/lens/
│   ├── config.py                 # typed, validated config (YAML → dataclasses)
│   ├── cli.py                    # `lens` command-line entry point
│   ├── activations/              # stage 1: hook the model, stream acts to disk
│   │   ├── extractor.py          #   TransformerLens hook + tokenizing batcher
│   │   └── store.py              #   memmap-backed writer/reader
│   ├── sae/                      # stage 2: the from-scratch SAE
│   │   ├── model.py              #   encoder/decoder, L1, unit-norm constraint
│   │   ├── trainer.py            #   loop, warmups, dead-feature resampling
│   │   └── metrics.py            #   L0, variance explained, dead counts
│   ├── features/                 # stage 3: what does each feature mean?
│   │   ├── analyzer.py           #   top-k activating examples per feature
│   │   └── labeler.py            #   offline heuristic auto-labeling
│   ├── steering/                 # stage 4: causal intervention
│   │   └── steerer.py            #   clamp/add feature directions mid-generation
│   ├── viewer/app.py             # Streamlit UI
│   └── utils/                    # device resolution, logging, run paths
└── tests/                        # unit tests (no downloads needed): pytest -q
```

## Troubleshooting

- **`lens: command not found`** — activate the venv: `source .venv/bin/activate`.
- **Out of memory during training** — lower `training.batch_size` or use `configs/tiny.yaml`.
- **Extraction stops early with a corpus warning** — raise `data.max_documents` or lower `data.total_tokens`.
- **Steering output looks unchanged** — increase `--strength` (try 10–15), or pick a higher-density feature; some features need a stronger push before behavior visibly shifts. Push too far and text degrades into repetition — that trade-off is itself a finding, and the exact behavior Anthropic describes.
- **Windows + no `./install.sh`** — use `install.ps1`, or run the manual setup in WSL.

## References

- Anthropic, *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning* (2023)
- Anthropic, *Scaling Monosemanticity* + Golden Gate Claude (2024)
- OpenAI, *Scaling and evaluating sparse autoencoders* (k-sparse SAEs, 2024)
- TransformerLens documentation

## License

MIT
