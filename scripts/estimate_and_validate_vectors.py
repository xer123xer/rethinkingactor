from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rethinking.config import load_experiment_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run vector extraction, then CPU-only vector validation."
    )
    parser.add_argument("--config", required=True, help="Experiment config JSON/YAML path")
    parser.add_argument("--trials", type=int, default=2000, help="Validation random-null trials")
    parser.add_argument("--seed", type=int, default=0, help="Validation random seed")
    parser.add_argument("--validation-out", default=None, help="Optional validation JSON output path")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()

    config = load_experiment_config(str(config_path))
    vector_path = Path(config.paths.vector_path)
    if not vector_path.is_absolute():
        vector_path = (config_path.parent / vector_path).resolve()

    subprocess.run(
        [sys.executable, "-m", "rethinking.cli", "estimate-vector", "--config", str(config_path)],
        cwd=ROOT,
        check=True,
    )

    validate_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "validate_vectors_cpu.py"),
        str(vector_path),
        "--trials",
        str(args.trials),
        "--seed",
        str(args.seed),
    ]
    if args.validation_out:
        validate_cmd.extend(["--out", args.validation_out])
    subprocess.run(validate_cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
