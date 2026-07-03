# Lens — Project Overview (plain English)

## What this project does

Large language models are black boxes. Ask GPT-2 why it wrote a sentence and there is no answer to read off — just millions of numbers flowing through the network. Worse, those numbers are *superposed*: a single neuron rarely means one thing; concepts are smeared across many neurons at once.

Lens un-smears them. It:

1. **Listens** to the model's internal activity (the "residual stream") while it reads real text.
2. **Learns a dictionary** of directions in that activity using a sparse autoencoder (SAE), so each direction — called a *feature* — tends to mean one thing a human can name ("fires on days of the week", "fires on Python code", "fires on the word 'bridge'").
3. **Shows you the evidence**: for every feature, the exact text snippets that make it fire, with per-token highlighting, in an interactive viewer.
4. **Proves the features are real by intervening**: pin one feature's activation to a high value while the model generates text, and watch the model's behavior bend toward that concept. This is exactly the technique behind Anthropic's "Golden Gate Claude" demo, where clamping one feature made Claude obsessed with the Golden Gate Bridge.

Step 4 is the important one. Lots of interpretability work stops at correlation ("this feature fires on X"). Steering shows *causation*: change the feature, change the behavior. That is the difference between reading tea leaves and doing science on a model — and it's why frontier labs (Anthropic's interpretability team, OpenAI's superalignment-descended SAE work) treat this exact pipeline as core safety research. Understanding what's happening inside a model is a prerequisite for trusting it.

## How it works, end to end

**Stage 1 — Extract activations.**
GPT-2 small reads a few thousand real documents (a slice of The Pile). A hook placed at one layer's residual stream (layer 6 by default) copies out the model's internal 768-dimensional activity vector for every token it reads. These vectors stream straight to a memory-mapped file on disk — millions of vectors never touch RAM at once, which is what lets this run on a laptop.
*Cases handled:* documents are chopped into fixed-length windows with no padding or cross-document bleed; the BOS token is skipped (its activations are extreme outliers that would poison training); if the corpus runs out before the token budget is met, you get a clear warning with the fix.

**Stage 2 — Train the sparse autoencoder.**
The SAE is a two-layer network trained on those vectors with two competing objectives: *reconstruct the input accurately* (MSE loss) and *use as few features as possible per token* (L1 sparsity penalty). Squeezed between the two, the network is forced to discover the model's true, reusable building blocks — an overcomplete dictionary (8–16× wider than the input) where each entry activates rarely but meaningfully.
*Cases handled:* decoder directions are constrained to unit length (otherwise the network cheats the sparsity penalty by rescaling); gradient components that fight this constraint are projected away so the optimizer doesn't accumulate phantom momentum; both learning rate and the sparsity penalty warm up gradually; features that die (never fire) are detected and *resampled* — re-aimed at the inputs the SAE currently reconstructs worst, with their optimizer state reset; checkpoints and a metrics log (reconstruction quality, sparsity, dead-feature count) are written throughout.

**Stage 3 — Analyze and label features.**
Fresh, held-out text (never seen in training) flows through model + SAE together. For each of the thousands of features, Lens keeps the top ~20 snippets that made it fire hardest, plus how often it fires overall. A heuristic labeler then names each feature from the evidence: if one token dominates its top examples it's a token feature ("fires on 'the'"); a tight family of tokens becomes "fires on 'Monday', 'Tuesday', 'Friday'"; diffuse patterns fall back to a context description. Everything lands in one `features.json`.
*Cases handled:* bounded-memory top-k tracking (heaps) so analysis scales to any dictionary size; dead features flagged; evaluation on held-out text so top examples aren't just memorized training data.

**Stage 4 — Steer.**
Pick a feature and a prompt. Lens generates twice with the same random seed: once untouched, once with a hook that edits the residual stream at every step of generation, pinning that feature's activation to a target (e.g. 8× its natural maximum). Since the seed, prompt, and everything else are identical, any behavioral difference is *caused* by that one feature — a genuine causal experiment.
*Cases handled:* two edit modes — "clamp" (measure the feature's current activation, then set it to the target; closest to Anthropic's method) and "add" (simply inject the direction); strength expressed in interpretable units (multiples of the feature's observed max); steering too hard visibly degrades text, which the tool surfaces honestly rather than hiding.

**The viewer** (Streamlit) ties it together: training-health curves, a searchable feature browser with heat-highlighted tokens, and a live steering playground with baseline vs steered output side by side.

## Use cases and target users

- **Safety and alignment researchers** — inspect what concepts a model has actually learned, and test causal hypotheses about behavior. Feature-level control is a research path toward switching off deception- or bias-linked directions rather than just filtering outputs.
- **Interpretability students and early-career researchers** — the entire SAE method (the one used at frontier labs) in a few thousand readable lines, runnable on a laptop, with every design decision documented in the code.
- **ML engineers debugging models** — "why did the model do that?" becomes inspectable: see which features fired on a given input.
- **Recruiters / hiring panels at AI labs** — a working demonstration that the author understands models mechanistically: dictionary learning, causal intervention, and honest evaluation metrics, not just API calls.

## Tech stack, and why

| Choice | Why | Alternatives considered, and why not |
|---|---|---|
| **PyTorch** (SAE from scratch) | The point of the project is demonstrating understanding: architecture, loss, norm constraints, and resampling are all visible, tested code. | **SAELens** (trains SAEs out of the box) — would reduce the core contribution to a config file; kept as inspiration instead. **JAX** — fine tech, smaller interp ecosystem. |
| **TransformerLens** (model hooks) | The standard mech-interp library: clean, named hook points on every internal tensor of GPT-2. Rebuilding hooking from scratch teaches nothing extra. | **Raw HF `transformers` + PyTorch hooks** — works, but fragile, model-specific plumbing. **nnsight** — powerful, heavier abstraction than needed. |
| **GPT-2 small** (base model) | The canonical interpretability subject: 124M params, runs on any laptop, results comparable against public SAE work (e.g. Neuronpedia). | **Pythia-160M** — equally valid, slightly less common in SAE literature. **Llama-3.2-1B** — 8× the compute and a gated download; hurts the "runs anywhere" goal. |
| **NumPy memmap** (activation storage) | Millions of activation vectors exceed laptop RAM; memmap gives zero-copy disk streaming for one dependency we already have. | **HDF5 / zarr** — extra deps for no gain at this scale. **In-RAM tensors** — caps corpus size at "whatever fits", which defeats the tiny-laptop goal. |
| **Streamlit** (viewer) | Interactive feature browsing + live steering in pure Python; one command to launch, screenshots well for a portfolio. | **Static HTML report** — zero-server but can't run live steering. **React/Next.js** — much more work, adds a JS toolchain to a Python project. **Neuronpedia** — hosted platform for *sharing* SAEs, not a local viewer you built. |
| **Hugging Face `datasets`** (text corpus) | Streams `NeelNanda/pile-10k` — a standard interp corpus — with caching, in two lines. | **Raw text files** — reproducibility suffers; everyone's corpus differs. |
| **YAML + dataclasses** (config) | One file drives every stage; typed dataclasses catch typos and bad values at load time, and each run snapshots its exact config. | **Hydra** — powerful but heavy for a single-config pipeline. **argparse-only** — 30-flag commands nobody can reproduce. |
| **pytest** (tests) | SAE math (norm constraints, gradient projection, steering edits) is exactly the kind of code that fails silently; unit tests pin it down without needing any model downloads. | — |

## Workflow diagram

```mermaid
flowchart TD
    A["📄 Text corpus<br/>(The Pile sample, via HF datasets)"] --> B
    M["🤖 GPT-2 small (frozen)<br/>TransformerLens hook @ layer 6<br/>residual stream"] --> B
    B["Stage 1 · EXTRACT<br/>stream activations to disk<br/>(memmap, millions of 768-d vectors)"] --> C
    C["Stage 2 · TRAIN SAE (from scratch)<br/>reconstruct (MSE) + stay sparse (L1)<br/>unit-norm decoder · dead-feature resampling"] --> D
    C -. "metrics.jsonl<br/>(MSE · L0 · variance explained · dead count)" .-> V
    D["Stage 3 · ANALYZE<br/>held-out text → top-k firing examples<br/>per feature + density + auto-labels"] --> E
    D -. "features.json" .-> V
    E["Stage 4 · STEER<br/>clamp feature #4213 to 8× max<br/>during generation"] --> F
    F["⚖️ Causal comparison<br/>same prompt, same seed:<br/>baseline vs steered output"]
    V["🔍 Streamlit viewer<br/>training curves · feature browser<br/>with token heatmaps · live steering"]
    E <-. "interactive steering" .-> V
```

*(GitHub renders this diagram automatically; locally, any Mermaid-enabled Markdown viewer will too.)*
