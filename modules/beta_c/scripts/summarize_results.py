#!/usr/bin/env python3
"""Recompute key beta-carbon summary statistics from repository tables."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean


MODULE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_ROOT / "data"


def read_csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pearson(x: list[float], y: list[float]) -> float:
    x_mean = mean(x)
    y_mean = mean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    denominator = math.sqrt(
        sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y)
    )
    return numerator / denominator


def ranks(values: list[float]) -> list[float]:
    result = [0.0] * len(values)
    ordered = sorted(range(len(values)), key=values.__getitem__)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[index]]:
            end += 1
        average_rank = (index + 1 + end) / 2
        for position in ordered[index:end]:
            result[position] = average_rank
        index = end
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if published checks differ")
    args = parser.parse_args()

    fukui = read_csv("beta_c_hirshfeld_fukui.csv")
    conformers = [row for row in fukui if row["row_type"] == "conformer"]
    npa = [float(row["beta_npa_f_plus"]) for row in conformers]
    hirshfeld = [float(row["beta_hirshfeld_f_plus"]) for row in conformers]
    pearson_value = pearson(npa, hirshfeld)
    spearman_value = pearson(ranks(npa), ranks(hirshfeld))

    grouped: dict[tuple[str, str], list[float]] = {}
    for row in conformers:
        grouped.setdefault((row["group_final"], row["display_label"]), []).append(
            float(row["beta_npa_f_plus"])
        )

    print("Mean NPA beta-C f+ by reported structure")
    for (group, label), values in grouped.items():
        print(f"  {group}{label}: {mean(values):.6f}")
    print(f"NPA/Hirshfeld Pearson (n={len(conformers)}): {pearson_value:.6f}")
    print(f"NPA/Hirshfeld Spearman (n={len(conformers)}): {spearman_value:.6f}")

    if not args.check:
        return 0

    expected_means = {
        ("A", "1"): 0.02991,
        ("A", "2"): 0.02457,
        ("A", "2-H+"): 0.07299,
        ("A", "3"): 0.01469,
        ("A", "4"): 0.29863,
        ("B", "5"): 0.29746,
        ("B", "6"): 0.23198,
        ("B", "6-H+"): 0.250635,
        ("B", "7"): 0.29262,
    }
    for key, expected in expected_means.items():
        observed = mean(grouped[key])
        if not math.isclose(observed, expected, abs_tol=5e-7):
            raise SystemExit(f"mean mismatch for {key}: {observed} != {expected}")
    if not math.isclose(pearson_value, 0.9989, abs_tol=5e-5):
        raise SystemExit(f"Pearson mismatch: {pearson_value}")
    if not math.isclose(spearman_value, 0.9890, abs_tol=5e-5):
        raise SystemExit(f"Spearman mismatch: {spearman_value}")
    print("Published checks: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
