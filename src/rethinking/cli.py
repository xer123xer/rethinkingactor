from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from rethinking.config import ExperimentConfig, load_experiment_config
from rethinking.pipeline import (
    estimate_vector,
    evaluate,
    generate_tagged_trajectories,
    run_all,
    train_router_policy,
)
from rethinking.report import build_report, report_from_config
from rethinking.train_mix import prepare_train_mix


def _load_config(path: str) -> ExperimentConfig:
    return load_experiment_config(path)


def _print_json_result(result: dict[str, Any]) -> None:
    import json

    print(json.dumps(result, ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rethinking experiment CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def _add_config_command(name: str, help_text: str) -> argparse.ArgumentParser:
        subparser = subparsers.add_parser(name, help=help_text)
        subparser.add_argument("--config", required=True, help="Experiment config JSON/YAML path")
        return subparser

    _add_config_command("run-all", "Run the full experiment pipeline")
    _add_config_command("generate-tagged-trajectories", "Generate tagged reasoning trajectories")
    _add_config_command("estimate-vector", "Estimate steering vectors from tagged trajectories")
    _add_config_command("evaluate", "Evaluate base/static/dynamic steering conditions")
    _add_config_command("train-router", "Train the dynamic dispatcher router")
    _add_config_command("prepare-train-mix", "Build the train-mix dataset artifacts")

    report_parser = subparsers.add_parser("report", help="Generate an HTML report")
    report_group = report_parser.add_mutually_exclusive_group(required=True)
    report_group.add_argument("--config", help="Experiment config JSON/YAML path")
    report_group.add_argument("--summaries", nargs="+", help="Explicit summary JSON paths")
    report_parser.add_argument("--vector", help="Vector JSON path when using --summaries")
    report_parser.add_argument("--output", help="Output HTML path when using --summaries")
    report_parser.add_argument("--name", help="Experiment name override when using --summaries")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run-all":
        config = _load_config(args.config)
        summary = run_all(config)
        _print_json_result(summary)
        return

    if args.command == "generate-tagged-trajectories":
        config = _load_config(args.config)
        trajectories = generate_tagged_trajectories(config)
        print(f"Generated {len(trajectories)} trajectories")
        if config.paths.trajectory_path:
            print(Path(config.paths.trajectory_path))
        return

    if args.command == "estimate-vector":
        config = _load_config(args.config)
        artifact = estimate_vector(config)
        _print_json_result(artifact.to_dict())
        return

    if args.command == "evaluate":
        config = _load_config(args.config)
        summary = evaluate(config)
        _print_json_result(summary)
        return

    if args.command == "train-router":
        config = _load_config(args.config)
        artifact = train_router_policy(config)
        _print_json_result(artifact)
        return

    if args.command == "prepare-train-mix":
        config = _load_config(args.config)
        manifest = prepare_train_mix(config)
        _print_json_result(manifest)
        return

    if args.command == "report":
        if args.config:
            output_path = report_from_config(args.config)
        else:
            summary_paths = [Path(path) for path in args.summaries]
            vector_path = Path(args.vector) if args.vector else None
            output_path = build_report(
                summary_paths=summary_paths,
                output_path=Path(args.output) if args.output else Path("report.html"),
                vector_path=vector_path,
                experiment_name=args.name,
            )
        print(output_path)
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
