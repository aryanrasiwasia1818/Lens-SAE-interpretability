"""Lens command-line interface.

    lens extract  --config configs/tiny.yaml     # 1. harvest activations
    lens train    --config configs/tiny.yaml     # 2. train the SAE
    lens analyze  --config configs/tiny.yaml     # 3. find + label features
    lens steer    --config configs/tiny.yaml --feature 123 --prompt "..."
    lens view                                    # launch the Streamlit viewer
    lens pipeline --config configs/tiny.yaml     # 1 + 2 + 3 in one go
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lens.config import LensConfig
from lens.utils import RunPaths, get_logger

logger = get_logger("lens")


def _load(config_path: str) -> tuple[LensConfig, RunPaths]:
    cfg = LensConfig.from_yaml(config_path)
    paths = RunPaths(cfg.run_name).create()
    cfg.save(paths.config_file)  # snapshot the exact config with the artifacts
    return cfg, paths


# ------------------------------------------------------------------ commands
def cmd_extract(args: argparse.Namespace) -> None:
    from lens.activations.extractor import ActivationExtractor

    cfg, paths = _load(args.config)
    ActivationExtractor(cfg, paths).run()


def cmd_train(args: argparse.Namespace) -> None:
    from lens.activations.store import ActivationStore
    from lens.sae.trainer import SAETrainer

    cfg, paths = _load(args.config)
    if not paths.activations_file.exists():
        sys.exit("No activations found — run `lens extract` first.")
    store = ActivationStore(paths.activations_file, paths.activations_meta_file)
    SAETrainer(cfg, paths).train(store)


def cmd_analyze(args: argparse.Namespace) -> None:
    from lens.features.analyzer import FeatureAnalyzer

    cfg, paths = _load(args.config)
    if not paths.sae_weights_file.exists():
        sys.exit("No trained SAE found — run `lens train` first.")
    FeatureAnalyzer(cfg, paths).run()


def cmd_steer(args: argparse.Namespace) -> None:
    from lens.steering.steerer import FeatureSteerer, SteeringRequest

    cfg, paths = _load(args.config)
    steerer = FeatureSteerer(cfg, paths)
    result = steerer.steer(
        SteeringRequest(
            feature_index=args.feature,
            prompt=args.prompt,
            strength=args.strength if args.strength is not None else cfg.steering.default_strength,
            mode=args.mode,
            max_new_tokens=cfg.steering.max_new_tokens,
            temperature=cfg.steering.temperature,
            seed=args.seed,
        )
    )
    print(f"\nFeature #{args.feature}  {result.feature_label}")
    print("=" * 72)
    print(f"BASELINE : {args.prompt}{result.baseline}")
    print("-" * 72)
    print(f"STEERED  : {args.prompt}{result.steered}")


def cmd_view(args: argparse.Namespace) -> None:
    import subprocess

    app = Path(__file__).parent / "viewer" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)


def cmd_pipeline(args: argparse.Namespace) -> None:
    logger.info("=== Stage 1/3: extract ===")
    cmd_extract(args)
    logger.info("=== Stage 2/3: train ===")
    cmd_train(args)
    logger.info("=== Stage 3/3: analyze ===")
    cmd_analyze(args)
    logger.info("Done. Explore results with: lens view")


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lens", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_config(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")

    for name, fn, needs_config in [
        ("extract", cmd_extract, True),
        ("train", cmd_train, True),
        ("analyze", cmd_analyze, True),
        ("pipeline", cmd_pipeline, True),
        ("view", cmd_view, False),
    ]:
        p = sub.add_parser(name)
        if needs_config:
            add_config(p)
        p.set_defaults(func=fn)

    p = sub.add_parser("steer", help="Compare baseline vs steered generation")
    add_config(p)
    p.add_argument("--feature", type=int, required=True, help="Feature index to steer")
    p.add_argument("--prompt", required=True)
    p.add_argument("--strength", type=float, default=None, help="Multiples of max activation")
    p.add_argument("--mode", choices=["clamp", "add"], default="clamp")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_steer)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
