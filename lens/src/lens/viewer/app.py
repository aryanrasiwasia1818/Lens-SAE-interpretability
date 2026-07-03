"""Lens viewer — Streamlit app.

Three tabs:
  1. Training  : metrics curves from metrics.jsonl
  2. Features  : browse/search features, token-level activation highlighting
  3. Steering  : pick a feature, type a prompt, compare baseline vs steered

Run with:  lens view   (or: streamlit run src/lens/viewer/app.py)
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from lens.config import LensConfig
from lens.utils import RunPaths

st.set_page_config(page_title="Lens — SAE feature viewer", page_icon="🔍", layout="wide")


# ---------------------------------------------------------------- data access
@st.cache_data(show_spinner=False)
def load_features(features_file: str) -> dict:
    return json.loads(Path(features_file).read_text())


@st.cache_data(show_spinner=False)
def load_metrics(log_file: str) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(log_file).read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner="Loading model + SAE (first time only)...")
def load_steerer(config_file: str):
    from lens.steering.steerer import FeatureSteerer

    cfg = LensConfig.from_yaml(config_file)
    paths = RunPaths(cfg.run_name)
    return FeatureSteerer(cfg, paths)


# ---------------------------------------------------------------- rendering
def render_example(example: dict, max_activation: float) -> str:
    """Token spans with red background proportional to feature activation."""
    spans = []
    for token, act in zip(example["tokens"], example["activations"]):
        alpha = min(act / max_activation, 1.0) * 0.85 if max_activation > 0 else 0.0
        style = f"background: rgba(255, 80, 60, {alpha:.2f}); border-radius: 3px;"
        spans.append(f'<span style="{style}" title="{act:.3f}">{html.escape(token)}</span>')
    return (
        '<div style="font-family: monospace; font-size: 0.9rem; line-height: 1.9; '
        'padding: 6px 10px; border-left: 3px solid #ff5040; margin-bottom: 6px;">'
        + "".join(spans) + "</div>"
    )


# ---------------------------------------------------------------- sidebar
runs = RunPaths.list_runs()
if not runs:
    st.error("No runs found under runs/. Train one first: `lens pipeline --config configs/tiny.yaml`")
    st.stop()

run_name = st.sidebar.selectbox("Run", runs)
paths = RunPaths(run_name)
st.sidebar.markdown(f"**Artifacts:** `runs/{run_name}/`")

tab_train, tab_features, tab_steer = st.tabs(["📉 Training", "🔬 Features", "🎛️ Steering"])

# ---------------------------------------------------------------- training tab
with tab_train:
    if paths.training_log_file.exists():
        df = load_metrics(str(paths.training_log_file))
        final = df.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final MSE", f"{final['mse']:.4f}")
        c2.metric("L0 (features/token)", f"{final['l0']:.0f}")
        c3.metric("Variance explained", f"{final['variance_explained']:.1%}")
        c4.metric("Dead features", int(final["dead_features"]))
        c1, c2 = st.columns(2)
        c1.line_chart(df.set_index("step")[["mse"]], height=260)
        c2.line_chart(df.set_index("step")[["l0"]], height=260)
        c1.line_chart(df.set_index("step")[["variance_explained"]], height=260)
        c2.line_chart(df.set_index("step")[["dead_features"]], height=260)
    else:
        st.info("No training log yet — run `lens train` first.")

# ---------------------------------------------------------------- features tab
with tab_features:
    if not paths.features_file.exists():
        st.info("No analysis yet — run `lens analyze` first.")
    else:
        data = load_features(str(paths.features_file))
        features = data["features"]
        st.caption(
            f"{data['n_alive']} alive features / {data['d_hidden']} total · "
            f"model **{data['model']}** · hook **{data['hook_point']}** · "
            f"{data['eval_tokens']:,} eval tokens"
        )
        col_search, col_sort = st.columns([3, 1])
        query = col_search.text_input("Search labels", placeholder="e.g. fires on 'the' ...")
        sort_by = col_sort.selectbox("Sort by", ["max activation", "density", "index"])

        filtered = [f for f in features if query.lower() in f["label"].lower()] if query else features
        key = {"max activation": lambda f: -f["max_activation"],
               "density": lambda f: -f["density"],
               "index": lambda f: f["index"]}[sort_by]
        filtered = sorted(filtered, key=key)

        st.write(f"{len(filtered)} features")
        page_size = 20
        page = st.number_input("Page", min_value=1, max_value=max(1, -(-len(filtered) // page_size)), value=1)
        for f in filtered[(page - 1) * page_size : page * page_size]:
            title = (
                f"#{f['index']} — {f['label']}  ·  max {f['max_activation']:.2f}"
                f"  ·  density {f['density']:.2e}"
            )
            with st.expander(title):
                for example in f["examples"][:8]:
                    st.markdown(render_example(example, f["max_activation"]), unsafe_allow_html=True)

# ---------------------------------------------------------------- steering tab
with tab_steer:
    if not paths.features_file.exists():
        st.info("Run `lens analyze` first so features have labels and max activations.")
    else:
        data = load_features(str(paths.features_file))
        by_density = sorted(data["features"], key=lambda f: -f["density"])[:400]
        options = {f"#{f['index']} — {f['label']}": f["index"] for f in by_density}

        choice = st.selectbox("Feature to steer (top 400 by density)", list(options))
        prompt = st.text_area("Prompt", "I went for a walk and saw", height=80)
        c1, c2, c3 = st.columns(3)
        strength = c1.slider("Strength (× max activation)", 0.0, 20.0, 8.0, 0.5)
        mode = c2.radio("Mode", ["clamp", "add"], horizontal=True)
        seed = c3.number_input("Seed", value=0, step=1)

        if st.button("Generate baseline vs steered", type="primary"):
            from lens.steering.steerer import SteeringRequest

            steerer = load_steerer(str(paths.config_file))
            cfg = LensConfig.from_yaml(paths.config_file)
            request = SteeringRequest(
                feature_index=options[choice],
                prompt=prompt,
                strength=strength,
                mode=mode,
                max_new_tokens=cfg.steering.max_new_tokens,
                temperature=cfg.steering.temperature,
                seed=int(seed),
            )
            with st.spinner("Generating..."):
                result = steerer.steer(request)
            left, right = st.columns(2)
            left.subheader("Baseline")
            left.write(prompt + " **" + result.baseline + "**")
            right.subheader(f"Steered → {result.feature_label or choice}")
            right.write(prompt + " **" + result.steered + "**")
            st.caption(f"Feature activation pinned to {result.target_activation:.1f} ({mode} mode)")
