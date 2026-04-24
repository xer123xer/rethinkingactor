"""CPU-only sanity checks for the extracted label vectors.

Inputs:  artifacts/<exp>_vector.json (the aggregate file produced by
         `estimate_vector`).
Outputs: a printed report and a JSON file written next to the input.

What it checks (all without re-running the model):

1. Per-label basic stats: sample counts, top-k energy concentration, L2 norms.
2. Cross-label separability on the 65536-dim `latent_diff`:
   - pairwise cosine
   - pairwise top-k (k=`latent_top_k`) Jaccard overlap
   Strong steering vectors should be roughly orthogonal across labels and
   should not share their sparse support.
3. Cross-label separability on the 4096-dim `decoded_vector` (the one that
   actually gets added to the residual stream).
4. Random-index null baseline: for each label, sample many random k-subsets
   of latent indices and compare their |energy| sum against the real top-k
   energy.  A healthy vector should be peaked enough that its real top-k is
   in the far right tail of this distribution.
5. Small-sample warning: any label with < 20 pairs is flagged since the
   statist  ical checks above cannot meaningfully distinguish it from noise.

Run:
    python scripts/validate_vectors_cpu.py \
        artifacts/deepseek8b_qwen3_actor_static_vector.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _per_label_stats(name: str, record: dict, k: int) -> dict:
    latent_diff = np.asarray(record["latent_diff"], dtype=np.float64)
    top_indices = list(record["latent_diff_top_indices"])
    top_values = np.asarray(record["latent_diff_top_values"], dtype=np.float64)

    abs_all = np.abs(latent_diff)
    total_abs = float(abs_all.sum())
    topk_abs = float(np.abs(top_values).sum())
    l2_full = float(np.linalg.norm(latent_diff))
    l2_topk = float(np.linalg.norm(top_values))

    return {
        "label": name,
        "relevant_count": int(record["relevant_count"]),
        "irrelevant_count": int(record["irrelevant_count"]),
        "sample_count": int(record["sample_count"]),
        "latent_dim": int(record["latent_dim"]),
        "top_k": int(record["top_k"]),
        "l2_full": l2_full,
        "l2_topk": l2_topk,
        "topk_l1_share": topk_abs / total_abs if total_abs > 0 else 0.0,
        "topk_l2_share": (l2_topk / l2_full) if l2_full > 0 else 0.0,
        "max_abs": float(abs_all.max()) if abs_all.size else 0.0,
        "mean_abs_nonzero": float(abs_all[abs_all > 0].mean()) if np.any(abs_all > 0) else 0.0,
        "nonzero_count": int((abs_all > 0).sum()),
        "top_indices": top_indices,
    }


def _pairwise_matrix(labels: list[str], getter) -> dict:
    matrix: dict[str, dict[str, float]] = {}
    for a in labels:
        matrix[a] = {}
        for b in labels:
            matrix[a][b] = getter(a, b)
    return matrix


def _random_topk_null(latent_diff: np.ndarray, k: int, trials: int, rng: np.random.Generator) -> dict:
    """Compare real top-k energy to random-k subsets of indices.

    For each trial we pick k indices uniformly at random (without
    replacement) and sum |latent_diff| at those indices.  If the real
    vector is genuinely peaked, its real top-k energy will be much
    larger than the null distribution.
    """
    abs_all = np.abs(latent_diff)
    D = abs_all.shape[0]
    real_topk_energy = float(np.sort(abs_all)[-k:].sum())

    null_energies = np.empty(trials, dtype=np.float64)
    for t in range(trials):
        idx = rng.choice(D, size=k, replace=False)
        null_energies[t] = float(abs_all[idx].sum())

    p_exceed = float((null_energies >= real_topk_energy).mean())
    return {
        "real_topk_l1": real_topk_energy,
        "null_topk_l1_mean": float(null_energies.mean()),
        "null_topk_l1_p95": float(np.quantile(null_energies, 0.95)),
        "null_topk_l1_p99": float(np.quantile(null_energies, 0.99)),
        "peakedness_ratio": real_topk_energy / float(null_energies.mean()) if null_energies.mean() > 0 else float("inf"),
        "p_value": p_exceed,
        "trials": trials,
    }


def validate(vector_path: Path, trials: int = 2000, seed: int = 0) -> dict:
    payload = json.loads(vector_path.read_text(encoding="utf-8"))
    label_vectors = payload["label_vectors"]
    k = int(payload["latent_top_k"])
    labels = list(label_vectors.keys())
    rng = np.random.default_rng(seed)

    # ---- 1. per-label stats ----
    per_label = {name: _per_label_stats(name, rec, k) for name, rec in label_vectors.items()}

    # ---- 2/3. cross-label separability ----
    latent_vecs = {n: np.asarray(rec["latent_diff"], dtype=np.float64) for n, rec in label_vectors.items()}
    decoded_vecs = {n: np.asarray(rec["decoded_vector"], dtype=np.float64) for n, rec in label_vectors.items()}
    top_sets = {n: set(rec["latent_diff_top_indices"]) for n, rec in label_vectors.items()}

    cos_latent = _pairwise_matrix(labels, lambda a, b: _cos(latent_vecs[a], latent_vecs[b]))
    cos_decoded = _pairwise_matrix(labels, lambda a, b: _cos(decoded_vecs[a], decoded_vecs[b]))
    jaccard_topk = _pairwise_matrix(labels, lambda a, b: _jaccard(top_sets[a], top_sets[b]))

    # average off-diagonal (a != b): summarise how much the 5 vectors
    # bleed into each other.
    def _off_diag_mean(m: dict) -> float:
        vals = [m[a][b] for a in labels for b in labels if a != b]
        return float(np.mean(vals)) if vals else 0.0

    separability = {
        "off_diag_cos_latent": _off_diag_mean(cos_latent),
        "off_diag_cos_decoded": _off_diag_mean(cos_decoded),
        "off_diag_jaccard_topk": _off_diag_mean(jaccard_topk),
        "chance_jaccard": k / (2 * int(payload["latent_dim"]) - k),  # upper bound reference
    }

    # ---- 4. random-index null baseline ----
    null_report = {
        name: _random_topk_null(latent_vecs[name], k=k, trials=trials, rng=rng)
        for name in labels
    }

    # ---- 5. small-sample flag + verdict ----
    verdicts = {}
    for name in labels:
        stats = per_label[name]
        nulls = null_report[name]
        worst_cross_cos = max(
            (abs(cos_latent[name][other]) for other in labels if other != name),
            default=0.0,
        )
        worst_cross_jac = max(
            (jaccard_topk[name][other] for other in labels if other != name),
            default=0.0,
        )
        flags = []
        if stats["sample_count"] < 20:
            flags.append(f"LOW_SAMPLES(n={stats['sample_count']})")
        if nulls["p_value"] > 0.05:
            flags.append(f"WEAK_PEAK(p={nulls['p_value']:.3f})")
        if nulls["peakedness_ratio"] < 3.0:
            flags.append(f"LOW_PEAKEDNESS(x{nulls['peakedness_ratio']:.2f})")
        if worst_cross_cos > 0.5:
            flags.append(f"COLLINEAR_LATENT(cos={worst_cross_cos:.2f})")
        if worst_cross_jac > 0.25:
            flags.append(f"SHARED_TOPK(jac={worst_cross_jac:.2f})")
        verdicts[name] = {
            "flags": flags,
            "status": "OK" if not flags else ("WARN" if len(flags) <= 1 else "FAIL"),
            "worst_cross_cos": worst_cross_cos,
            "worst_cross_jaccard": worst_cross_jac,
        }

    return {
        "vector_path": str(vector_path),
        "layer_index": payload["layer_index"],
        "extraction_space": payload["extraction_space"],
        "latent_dim": payload["latent_dim"],
        "hidden_dim": payload["hidden_dim"],
        "latent_top_k": k,
        "labels": labels,
        "per_label": per_label,
        "cross_label": {
            "cosine_latent_diff": cos_latent,
            "cosine_decoded_vector": cos_decoded,
            "jaccard_topk": jaccard_topk,
            "summary": separability,
        },
        "null_baseline_random_topk": null_report,
        "verdicts": verdicts,
    }


def _format_float(x: float, width: int = 7) -> str:
    if x == 0:
        return f"{0.0:>{width}.3f}"
    if abs(x) < 1e-3 or abs(x) > 1e4:
        return f"{x:>{width}.2e}"
    return f"{x:>{width}.3f}"


def _print_report(report: dict) -> None:
    labels = report["labels"]
    k = report["latent_top_k"]

    print("=" * 78)
    print(f"Vector file    : {report['vector_path']}")
    print(f"Layer / space  : {report['layer_index']} / {report['extraction_space']}")
    print(f"latent_dim     : {report['latent_dim']}   hidden_dim: {report['hidden_dim']}   top_k: {k}")
    print("=" * 78)

    # per-label table
    print("\n[1] Per-label basic stats")
    header = f"{'label':<26} {'n_pair':>6} {'l2':>7} {'max|d|':>7} {'topk_L1%':>9} {'topk_L2%':>9}"
    print(header)
    print("-" * len(header))
    for name in labels:
        s = report["per_label"][name]
        print(
            f"{name:<26} {s['sample_count']:>6d} "
            f"{_format_float(s['l2_full'])} {_format_float(s['max_abs'])} "
            f"{s['topk_l1_share']*100:>8.2f}% {s['topk_l2_share']*100:>8.2f}%"
        )

    # null baseline
    print("\n[2] Random top-k null baseline (k={} random latent indices vs real top-k)".format(k))
    header = f"{'label':<26} {'real_L1':>9} {'null_mean':>10} {'null_p95':>10} {'ratio':>7} {'p_value':>9}"
    print(header)
    print("-" * len(header))
    for name in labels:
        n = report["null_baseline_random_topk"][name]
        print(
            f"{name:<26} "
            f"{_format_float(n['real_topk_l1'], 9)} "
            f"{_format_float(n['null_topk_l1_mean'], 10)} "
            f"{_format_float(n['null_topk_l1_p95'], 10)} "
            f"{_format_float(n['peakedness_ratio'], 7)} "
            f"{n['p_value']:>9.4f}"
        )

    # cross-label
    print("\n[3] Cross-label cosine on latent_diff (65536-dim)")
    print(f"{'':<26}" + "".join(f"{lbl[:10]:>11}" for lbl in labels))
    for a in labels:
        row = [f"{a:<26}"]
        for b in labels:
            row.append(f"{report['cross_label']['cosine_latent_diff'][a][b]:>11.3f}")
        print("".join(row))

    print("\n[4] Cross-label cosine on decoded_vector (hidden-space, the one actually injected)")
    print(f"{'':<26}" + "".join(f"{lbl[:10]:>11}" for lbl in labels))
    for a in labels:
        row = [f"{a:<26}"]
        for b in labels:
            row.append(f"{report['cross_label']['cosine_decoded_vector'][a][b]:>11.3f}")
        print("".join(row))

    print(f"\n[5] Cross-label Jaccard on top-{k} latent indices")
    print(f"{'':<26}" + "".join(f"{lbl[:10]:>11}" for lbl in labels))
    for a in labels:
        row = [f"{a:<26}"]
        for b in labels:
            row.append(f"{report['cross_label']['jaccard_topk'][a][b]:>11.3f}")
        print("".join(row))

    summ = report["cross_label"]["summary"]
    print(
        "\nOff-diagonal averages  |  cos(latent_diff)="
        f"{summ['off_diag_cos_latent']:.3f}"
        f"  cos(decoded)={summ['off_diag_cos_decoded']:.3f}"
        f"  jaccard_topk={summ['off_diag_jaccard_topk']:.4f}"
        f"  (chance≈{summ['chance_jaccard']:.4f})"
    )

    # verdicts
    print("\n[6] Verdict per label")
    for name in labels:
        v = report["verdicts"][name]
        flags = ", ".join(v["flags"]) if v["flags"] else "-"
        print(f"  {v['status']:<4}  {name:<26}  flags: {flags}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vector_path", type=Path, help="Path to <exp>_vector.json")
    parser.add_argument("--trials", type=int, default=2000, help="Number of random null draws")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Where to write the JSON report (default: <vector_path>_validation.json)",
    )
    args = parser.parse_args()

    report = validate(args.vector_path, trials=args.trials, seed=args.seed)
    _print_report(report)

    out_path = args.out or args.vector_path.with_name(args.vector_path.stem + "_validation.json")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Full report written to: {out_path}")


if __name__ == "__main__":
    main()
