"""HTML experiment report generator."""

from __future__ import annotations

import base64
import io
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def _require_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        return plt, np
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for report generation. Install with: pip install matplotlib"
        ) from exc


_CONDITION_COLORS: dict[str, str] = {
    "base": "#4c72b0",
    "injected_static": "#dd8452",
    "injected_dynamic": "#55a868",
    "injected": "#c44e52",
}


def _color(condition: str) -> str:
    for key, color in _CONDITION_COLORS.items():
        if condition == key or condition.startswith(key):
            return color
    palette = ["#9b59b6", "#1abc9c", "#e74c3c", "#f39c12", "#2ecc71"]
    return palette[abs(hash(condition)) % len(palette)]


def _short(condition: str) -> str:
    return condition.replace("injected_", "")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _normalize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(metrics)
    if "verification_rate" not in normalized and "avg_verification_hits" in normalized:
        normalized["verification_rate"] = float(normalized.get("avg_verification_hits", 0.0) or 0.0)
    if "self_correction_rate" not in normalized and "avg_self_correction_hits" in normalized:
        normalized["self_correction_rate"] = float(normalized.get("avg_self_correction_hits", 0.0) or 0.0)
    if "avg_reasoning_trace_score" not in normalized:
        normalized["avg_reasoning_trace_score"] = float(normalized.get("avg_keyword_signal_hits", 0.0) or 0.0)
    if "avg_format_style_score" not in normalized:
        normalized["avg_format_style_score"] = float(normalized.get("avg_step_count", 0.0) or 0.0)
    return normalized


def _selected_vector_payload(vector_data: dict[str, Any]) -> tuple[list[int], list[float], str]:
    indices = list(vector_data.get("cot_top_indices", []))
    values = list(vector_data.get("cot_top_values", []))
    label_name = str(vector_data.get("selected_label") or vector_data.get("primary_label") or "vector")
    if indices and values:
        return indices, values, label_name
    label_vectors = vector_data.get("label_vectors", {})
    if not isinstance(label_vectors, dict) or not label_vectors:
        return [], [], label_name
    selected_label = str(
        vector_data.get("selected_label")
        or vector_data.get("primary_label")
        or next(iter(label_vectors))
    )
    payload = dict(label_vectors.get(selected_label) or next(iter(label_vectors.values())))
    return (
        list(payload.get("latent_diff_top_indices", [])),
        list(payload.get("latent_diff_top_values", [])),
        selected_label,
    )


def load_summaries(paths: list[Path]) -> dict[str, Any]:
    overall: dict[str, dict[str, Any]] = {}
    by_bucket: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_alpha: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    alpha_scores: dict[str, float] = {}
    meta: dict[str, Any] = {}

    for path in paths:
        data = _read_json(path)
        if not meta:
            meta = {
                key: data.get(key)
                for key in (
                    "experiment_name",
                    "selected_alpha",
                    "selected_variant_name",
                    "primary_variant_name",
                    "best_condition",
                    "best_condition_accuracy",
                    "selection_source",
                )
            }

        for condition, metrics in data.get("overall", {}).items():
            overall[condition] = _normalize_metrics(metrics)

        for condition, buckets in data.get("by_task_bucket", {}).items():
            by_bucket[condition].update(
                {bucket: _normalize_metrics(metrics) for bucket, metrics in buckets.items()}
            )

        for alpha_key, alpha_payload in data.get("by_alpha", {}).items():
            for condition, metrics in alpha_payload.get("overall", {}).items():
                by_alpha[str(alpha_key)][condition] = _normalize_metrics(metrics)

        if data.get("alpha_scores"):
            alpha_scores.update(
                {str(key): float(value) for key, value in dict(data.get("alpha_scores", {})).items()}
            )
        elif data.get("by_alpha"):
            for alpha_key, alpha_payload in data.get("by_alpha", {}).items():
                static_metrics = alpha_payload.get("overall", {}).get("injected_static")
                if isinstance(static_metrics, dict):
                    alpha_scores[str(alpha_key)] = float(static_metrics.get("accuracy", 0.0))

    return {
        "meta": meta,
        "overall": overall,
        "by_bucket": dict(by_bucket),
        "by_alpha": dict(by_alpha),
        "alpha_scores": alpha_scores,
    }


def _fig_to_b64(fig) -> str:
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return data


def _chart_accuracy_bars(merged: dict[str, Any]) -> str:
    plt, np = _require_matplotlib()
    overall = merged["overall"]
    if not overall:
        return ""
    conditions = list(overall.keys())
    accuracies = [float(overall[condition].get("accuracy", 0.0)) * 100.0 for condition in conditions]
    counts = [int(overall[condition].get("count", 0) or 0) for condition in conditions]
    fig, ax = plt.subplots(figsize=(max(4, len(conditions) * 2), 4))
    bars = ax.bar(
        [_short(condition) for condition in conditions],
        accuracies,
        color=[_color(condition) for condition in conditions],
        edgecolor="white",
        linewidth=0.8,
        width=0.5,
    )
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by Condition")
    ax.set_ylim(0, 110)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value, count in zip(bars, accuracies, counts):
        ax.text(
            bar.get_x() + (bar.get_width() / 2.0),
            value + 1.5,
            f"{value:.1f}%\n(n={count})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    plt.tight_layout()
    return _fig_to_b64(fig)


def _chart_alpha_sweep(merged: dict[str, Any]) -> str:
    plt, np = _require_matplotlib()
    by_alpha = merged["by_alpha"]
    if len(by_alpha) < 2:
        return ""
    conditions: set[str] = set()
    for payload in by_alpha.values():
        conditions.update(payload.keys())
    alpha_keys = sorted(by_alpha.keys(), key=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    for condition in sorted(conditions):
        xs: list[float] = []
        ys: list[float] = []
        for alpha_key in alpha_keys:
            metrics = by_alpha[alpha_key].get(condition)
            if metrics:
                xs.append(float(alpha_key))
                ys.append(float(metrics.get("accuracy", 0.0)) * 100.0)
        if xs:
            ax.plot(xs, ys, marker="o", label=_short(condition), color=_color(condition), linewidth=2)
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs Alpha")
    ax.legend(loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _chart_task_buckets(merged: dict[str, Any]) -> str:
    plt, np = _require_matplotlib()
    by_bucket = merged["by_bucket"]
    if not by_bucket:
        return ""
    buckets = sorted({bucket for payload in by_bucket.values() for bucket in payload})
    if len(buckets) < 2:
        return ""
    conditions = sorted(by_bucket.keys())
    x = np.arange(len(buckets))
    width = min(0.25, 0.8 / max(len(conditions), 1))
    fig, ax = plt.subplots(figsize=(max(7, len(buckets) * 2.5), 4))
    for index, condition in enumerate(conditions):
        values = [float(by_bucket[condition].get(bucket, {}).get("accuracy", 0.0)) * 100.0 for bucket in buckets]
        offset = (index - len(conditions) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=_short(condition), color=_color(condition), edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([bucket.replace("_", " ") for bucket in buckets], rotation=25, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by Task Bucket")
    ax.legend(loc="best")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _chart_features(merged: dict[str, Any]) -> str:
    plt, np = _require_matplotlib()
    overall = merged["overall"]
    if not overall:
        return ""
    features = [
        ("avg_step_count", "Step Count"),
        ("avg_output_length_words", "Avg Words"),
        ("verification_rate", "Verification Rate"),
        ("self_correction_rate", "Self-Correction Rate"),
        ("reflection_keyword_rate", "Reflection Keyword Rate"),
        ("avg_reasoning_trace_score", "Trace Score"),
    ]
    available = [(key, label) for key, label in features if any(key in metrics for metrics in overall.values())]
    if not available:
        return ""
    conditions = list(overall.keys())
    ncols = min(3, len(available))
    nrows = (len(available) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 3.2), squeeze=False)
    flat_axes = [axes[row][col] for row in range(nrows) for col in range(ncols)]
    for ax, (key, label) in zip(flat_axes, available):
        values = [float(overall[condition].get(key, 0.0) or 0.0) for condition in conditions]
        bars = ax.bar(
            [_short(condition) for condition in conditions],
            values,
            color=[_color(condition) for condition in conditions],
            edgecolor="white",
        )
        ax.set_title(label, fontsize=9)
        ax.set_ylim(0, max(values) * 1.25 if max(values) > 0 else 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + (bar.get_width() / 2.0),
                bar.get_height() * 1.03 if bar.get_height() > 0 else 0.02,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    for ax in flat_axes[len(available) :]:
        ax.set_visible(False)
    fig.suptitle("Feature Comparison by Condition", fontsize=11, y=1.01)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _chart_latent_vector(vector_data: dict[str, Any]) -> str:
    plt, np = _require_matplotlib()
    indices, values, label_name = _selected_vector_payload(vector_data)
    if not indices or not values:
        return ""
    top_n = min(40, len(indices))
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.bar(
        range(top_n),
        values[:top_n],
        color=["#dd8452" if value >= 0 else "#4c72b0" for value in values[:top_n]],
        edgecolor="none",
    )
    ax.axhline(0, color="#888", linewidth=0.7)
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([str(index) for index in indices[:top_n]], rotation=90, fontsize=7)
    ax.set_xlabel("SAE Latent Dimension Index")
    ax.set_ylabel("Weight")
    ax.set_title(
        f"Top-{top_n} SAE Latent Dimensions - {label_name} - layer {vector_data.get('layer_index', '?')}"
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _chart_variant_scores(merged: dict[str, Any]) -> str:
    plt, np = _require_matplotlib()
    alpha_scores = merged.get("alpha_scores", {})
    if len(alpha_scores) < 2:
        return ""
    alpha_keys = sorted(alpha_scores.keys(), key=float)
    values = [float(alpha_scores[key]) * 100.0 for key in alpha_keys]
    fig, ax = plt.subplots(figsize=(max(4, len(alpha_keys) * 1.5), 3.5))
    ax.bar([f"alpha={key}" for key in alpha_keys], values, color="#55a868", edgecolor="white")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Selected Variant Score by Alpha")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return _fig_to_b64(fig)


_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  *{{box-sizing:border-box}}
  body{{font-family:'Segoe UI',system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#1a1a1a;background:#f7f8fa}}
  h1{{font-size:1.55rem;border-bottom:2px solid #4c72b0;padding-bottom:10px;margin-bottom:20px}}
  h2{{font-size:1.05rem;color:#4c72b0;margin:2rem 0 .6rem;text-transform:uppercase;letter-spacing:.05em}}
  .meta{{background:#fff;border:1px solid #e2e4e9;border-radius:8px;padding:16px 20px;margin-bottom:24px;font-size:.88rem;line-height:1.7}}
  .meta table{{border-collapse:collapse;width:100%}}
  .meta td{{padding:2px 16px 2px 0;vertical-align:top}}
  .meta td:first-child{{font-weight:600;color:#555;white-space:nowrap;width:190px}}
  .card{{background:#fff;border:1px solid #e2e4e9;border-radius:8px;padding:18px 20px;margin-bottom:20px;overflow-x:auto}}
  .card img{{max-width:100%;height:auto;display:block;margin:0 auto}}
  table.tbl{{border-collapse:collapse;width:100%;font-size:.87rem}}
  table.tbl th{{background:#4c72b0;color:#fff;padding:9px 14px;text-align:left;font-weight:600}}
  table.tbl td{{padding:8px 14px;border-bottom:1px solid #eef0f3}}
  table.tbl tr:last-child td{{border-bottom:none}}
  table.tbl tr:hover td{{background:#f0f5ff}}
  .num{{text-align:right;font-variant-numeric:tabular-nums;font-family:monospace}}
  .badge{{display:inline-block;padding:2px 9px;border-radius:12px;font-size:.78rem;font-weight:600}}
  .b-base{{background:#dce8f5;color:#1e3a6e}}
  .b-static{{background:#fde9d4;color:#7a3a10}}
  .b-dynamic{{background:#d5f0e0;color:#164d2c}}
  .b-other{{background:#efe8f5;color:#3a1e6e}}
  footer{{margin-top:40px;text-align:center;font-size:.78rem;color:#bbb;padding-bottom:30px}}
</style>
</head>
<body>
<h1>{title}</h1>
{meta_html}
{body}
<footer>Generated by rethinking | {ts}</footer>
</body>
</html>"""


def _badge(condition: str) -> str:
    if condition == "base":
        badge_class = "b-base"
    elif "static" in condition:
        badge_class = "b-static"
    elif "dynamic" in condition:
        badge_class = "b-dynamic"
    else:
        badge_class = "b-other"
    return f'<span class="badge {badge_class}">{condition}</span>'


def _metrics_table(overall: dict[str, dict[str, Any]]) -> str:
    columns = [
        ("accuracy", "Accuracy", ".1%"),
        ("count", "n", "d"),
        ("avg_output_length_words", "Avg Words", ".0f"),
        ("avg_step_count", "Steps", ".1f"),
        ("verification_rate", "Verif.", ".1%"),
        ("self_correction_rate", "Self-Corr.", ".1%"),
        ("reflection_keyword_rate", "Refl. KW", ".1%"),
        ("avg_reasoning_trace_score", "Trace Score", ".1f"),
        ("avg_format_style_score", "Format Score", ".1f"),
    ]
    header = "<tr><th>Condition</th>" + "".join(
        f"<th>{label}</th>" for _, label, _ in columns
    ) + "</tr>"
    rows: list[str] = []
    for condition, metrics in sorted(overall.items()):
        cells = f"<td>{_badge(condition)}</td>"
        for key, _label, fmt in columns:
            value = metrics.get(key)
            if value is None:
                cells += '<td class="num">-</td>'
            else:
                cells += f'<td class="num">{value:{fmt}}</td>'
        rows.append(f"<tr>{cells}</tr>")
    return f'<div class="card"><table class="tbl">{header}{"".join(rows)}</table></div>'


def _img_card(title: str, b64: str) -> str:
    if not b64:
        return ""
    return f'<h2>{title}</h2><div class="card"><img src="data:image/png;base64,{b64}" alt="{title}"></div>'


def build_report(
    summary_paths: list[Path],
    output_path: Path,
    *,
    vector_path: Path | None = None,
    experiment_name: str | None = None,
) -> Path:
    merged = load_summaries(summary_paths)
    vector_data = _read_json(vector_path) if vector_path and vector_path.exists() else None
    exp_name = experiment_name or merged["meta"].get("experiment_name") or "experiment"
    title = f"Experiment Report | {exp_name}"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    meta_rows = [("Experiment", exp_name), ("Generated", timestamp)]
    meta_rows.append(("Sources", "<br>".join(path.name for path in summary_paths)))
    if merged["meta"].get("selected_alpha") is not None:
        meta_rows.append(("Selected alpha", str(merged["meta"]["selected_alpha"])))
    if merged["meta"].get("selected_variant_name"):
        meta_rows.append(("Selected variant", f'<code>{merged["meta"]["selected_variant_name"]}</code>'))
    if merged["meta"].get("selection_source"):
        meta_rows.append(("Selection source", str(merged["meta"]["selection_source"])))
    meta_html = '<div class="meta"><table>' + "".join(
        f"<tr><td>{key}</td><td>{value}</td></tr>" for key, value in meta_rows
    ) + "</table></div>"

    parts = [
        "<h2>Overall Metrics</h2>",
        _metrics_table(merged["overall"]),
        _img_card("Accuracy by Condition", _chart_accuracy_bars(merged)),
        _img_card("Feature Comparison", _chart_features(merged)),
        _img_card("Alpha Sweep", _chart_alpha_sweep(merged)),
        _img_card("Selected Variant Score by Alpha", _chart_variant_scores(merged)),
        _img_card("Accuracy by Task Bucket", _chart_task_buckets(merged)),
    ]
    if vector_data:
        parts.append(
            _img_card(
                f"SAE Steering Vector - top latent dims (layer {vector_data.get('layer_index', '?')})",
                _chart_latent_vector(vector_data),
            )
        )

    resolved_output = output_path.resolve()
    resolved_output.write_text(
        _HTML.format(title=title, meta_html=meta_html, body="\n".join(parts), ts=timestamp),
        encoding="utf-8",
    )
    return resolved_output


def report_from_config(config_path: str | Path) -> Path:
    from rethinking.config import load_experiment_config

    cfg = load_experiment_config(config_path)
    artifact_dir = Path(cfg.paths.summary_path).parent
    all_summaries = sorted(
        path for path in artifact_dir.glob("*summary*.json") if "_status" not in path.name
    )
    matched: list[Path] = []
    for path in all_summaries:
        try:
            if _read_json(path).get("experiment_name") == cfg.experiment_name:
                matched.append(path)
        except Exception:
            continue
    if not matched:
        summary_path = Path(cfg.paths.summary_path)
        if summary_path.exists():
            matched = [summary_path]
    vector_path = Path(cfg.paths.vector_path) if cfg.paths.vector_path else None
    output_path = artifact_dir / f"{cfg.experiment_name}_report.html"
    return build_report(
        summary_paths=matched,
        output_path=output_path,
        vector_path=vector_path,
        experiment_name=cfg.experiment_name,
    )


def _main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate an HTML experiment report")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="Experiment config JSON/YAML; auto-discovers artifacts")
    group.add_argument("--summaries", nargs="+", help="Explicit summary JSON paths")
    parser.add_argument("--vector", help="Vector JSON path (optional, used with --summaries)")
    parser.add_argument("--output", help="Output HTML path (default: auto)")
    parser.add_argument("--name", help="Experiment name override")
    args = parser.parse_args(argv)

    if args.config:
        output = report_from_config(args.config)
    else:
        output = build_report(
            summary_paths=[Path(path) for path in args.summaries],
            output_path=Path(args.output) if args.output else Path("report.html"),
            vector_path=Path(args.vector) if args.vector else None,
            experiment_name=args.name,
        )
    print(f"Report written -> {output}")


if __name__ == "__main__":
    _main()
