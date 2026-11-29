#!/usr/bin/env python3
"""画归档里的两张关键图：跟速比 vs 质量、latent 的二维 PCA。

读 `export_play_test_archive.py` 的产物（`summary.csv`、`latent_points.csv.gz`），
输出 PNG。需要 numpy + matplotlib（不参与任何判定，只画图）。

用法：

    python3 imgo2_rl/scripts/tools/plot_play_test_archive.py \\
        --archive docs/towing/data/xiaoji_ppo_m3000_2026-11-29 \\
        --phase tow

可选 `--compare-summary <旧归档的 summary.csv>` 把旧策略的同口径曲线画进跟速图；
旧表的列名是 `speed_steady_ratio_median`，与本次导出的 `speed_ratio_median` 不同，
脚本两种都认。
"""

from __future__ import annotations

import argparse
import csv
import gzip
import statistics
from pathlib import Path


def _read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _ratio(row):
    for key in ("speed_ratio_median", "speed_steady_ratio_median"):
        value = row.get(key)
        if value not in (None, ""):
            return float(value)
    return None


def _plot_speed(summary, compare, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    series = [("new", [row for row in summary if row.get("cart_present") == "True"])]
    if compare:
        series.append(("compare", [row for row in compare
                                   if row.get("cart_present", "True") != "False"
                                   and float(row.get("cart_mass_kg") or 0) > 0]))
    for name, rows in series:
        for terrain in sorted({row["terrain"] for row in rows}):
            xs, ys = [], []
            for mass in sorted({float(row["cart_mass_kg"]) for row in rows if row["terrain"] == terrain}):
                values = [_ratio(row) for row in rows
                          if row["terrain"] == terrain and float(row["cart_mass_kg"]) == mass]
                values = [value for value in values if value is not None]
                if values:
                    xs.append(mass)
                    ys.append(statistics.median(values))
            if xs:
                ax.plot(xs, ys, marker="o", linewidth=1.2, label=f"{name}:{terrain}")
    ax.set_xlabel("cart mass [kg]")
    ax.set_ylabel("steady vx / command")
    ax.set_ylim(0, 1.15)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(Path(output) / "speed_ratio_by_mass.png", dpi=160)
    plt.close(fig)


def _plot_pca(points, output, phase):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    terrain_names = {0.0: "flat", 5.0: "5deg", 10.0: "10deg", 15.0: "15deg",
                     15.602533394574222: "wave", 20.0: "20deg", 26.565051177077994: "bump"}
    rows = [row for row in points if row["phase"] == phase]
    for row in rows:
        if "terrain" not in row:
            row["terrain"] = terrain_names.get(float(row["grade_deg"]), f"{float(row['grade_deg']):g}deg")
    zip_columns = [f"z{i}" for i in range(16)]
    matrix = np.array([[float(row[key]) for key in zip_columns] for row in rows])
    centered = matrix - matrix.mean(axis=0)
    scale = centered.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = centered / scale
    _, _, vt = np.linalg.svd(standardized, full_matrices=False)
    scores = standardized @ vt[:2].T
    share = np.var(scores, axis=0) / np.var(standardized, axis=0).sum()

    for key, name, filename in (
        ("connection", "connection", "latent_pca_connection.png"),
        ("cart_mass_kg", "cart mass [kg]", "latent_pca_mass.png"),
        ("terrain", "terrain", "latent_pca_terrain.png"),
    ):
        labels = [row[key] for row in rows]
        unique = sorted(set(labels), key=lambda value: str(value))
        cmap = plt.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(6.4, 5.0))
        for index, label in enumerate(unique):
            mask = np.array([value == label for value in labels])
            ax.scatter(scores[mask, 0], scores[mask, 1], s=8, alpha=0.6,
                       color=cmap(index % 10), label=f"{label} (n={int(mask.sum())})")
        ax.set_xlabel(f"PC1 ({share[0] * 100:.1f}% var)")
        ax.set_ylabel(f"PC2 ({share[1] * 100:.1f}% var)")
        ax.set_title(f"latent PCA — {phase}, colored by {name}")
        ax.legend(fontsize=7, markerscale=2)
        fig.tight_layout()
        fig.savefig(Path(output) / filename, dpi=160)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="画归档的跟速曲线与 latent PCA")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--compare-summary", type=Path, default=None,
                        help="旧归档的 summary.csv（可含 speed_steady_ratio_median 列）")
    parser.add_argument("--compare-policy", default=None,
                        help="旧表里只取这个 policy 行（例如 towing_comprehensive 的 v6_m2000_50hz）")
    parser.add_argument("--phase", default="tow", choices=("station", "tow", "coast"))
    args = parser.parse_args(argv)

    summary = _read_csv(args.archive / "summary.csv")
    compare = _read_csv(args.compare_summary) if args.compare_summary else []
    if args.compare_policy:
        compare = [row for row in compare if row.get("policy") == args.compare_policy]
    _plot_speed(summary, compare, args.archive)
    points_path = args.archive / "latent_points.csv.gz"
    if points_path.is_file():
        _plot_pca(_read_csv(points_path), args.archive, args.phase)
    print(f"[plot] {args.archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
