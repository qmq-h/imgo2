#!/usr/bin/env python3
"""把一次 `play_towing_test.py` 的结果导出成可入库的归档（纯标准库）。

为什么需要它：`report.json` 有 35–50 MB，且逐 case 指标埋在嵌套结构里；把
「逐 case 表 + 分工况汇总 + latent 点 + latent 可分性」抽成小文件后，才能既保留
数据又让 `git` 里可读。产物结构与 `docs/towing/data/towing_comprehensive_*`
和 `docs/towing/data/latent_v6_fall500_*` 一致。

输出（写到 --output 目录）：

    cases.csv.gz         逐 case：工况 + 跟速/横向/关节/冲击/跌倒 + 任务判定码
    summary.csv          工况汇总：policy × terrain × 质量 × 速度 的中位数与通过数
    latent_points.csv.gz 逐 case × 阶段（station/tow/coast）的 16 维 latent 均值
                         （只有 report 里带 --dump-latent 时才生成）
    latent_eta.csv       3 阶段 × 4 分组（连接/质量/地形/速度）的 η² 与留一质心准确率
    metadata.json        来源、哈希、参数、定义与限制

用法：

    python3 imgo2_rl/scripts/tools/export_play_test_archive.py \\
        --run imgo2_rl/logs/towing/play_test/<run> \\
        --output docs/towing/data/<name> \\
        [--policy-name xiaoji_ppo_m3000]

latent 分析复用
`analyze_latent.py` 的线性代数与分类器，避免两处各写一份。
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_latent import (  # noqa: E402
    GROUPINGS,
    _standardize,
    collect,
    eta_squared,
    nearest_centroid_loo,
    principal_components,
)

PHASES = ("station", "tow", "coast")

#: `grade_deg` → 地形短名（与测试台网格一致：0/5/10 平滑坡、wave 波浪、bump 减速带）
TERRAIN_NAMES = {
    0.0: "flat",
    5.0: "5deg",
    10.0: "10deg",
    15.0: "15deg",
    15.602533394574222: "wave",
    20.0: "20deg",
    26.565051177077994: "bump",
}


def _terrain(grade):
    try:
        return TERRAIN_NAMES[float(grade)]
    except (KeyError, TypeError):
        return f"{float(grade):g}deg"


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _case_row(index, entry):
    metrics = entry.get("metrics", entry)
    case = metrics.get("case") or entry.get("case") or {}
    speed = metrics.get("speed") or {}
    lane = metrics.get("lane") or {}
    stability = metrics.get("stability") or {}
    startup = metrics.get("startup") or {}
    stop = metrics.get("stop") or {}
    impact = metrics.get("impact") or {}
    task = metrics.get("task") or {}
    checks = task.get("checks") or {}

    def check(name, key="ok"):
        block = checks.get(name) or {}
        return block.get(key)

    def impact_rms(name):
        block = impact.get(name) or {}
        return block.get("joint_rms_rad") if block.get("available") else None

    return {
        "source_index": index,
        "connection": case.get("connection"),
        "connection_length_m": case.get("connection_length_m"),
        "row": case.get("row"),
        "column": case.get("column"),
        "grade_deg": case.get("grade_deg"),
        "terrain": _terrain(case.get("grade_deg")),
        "velocity_mps": case.get("velocity_mps"),
        "cart_mass_kg": case.get("cart_mass_kg"),
        "cart_present": case.get("cart_present"),
        "speed_applicable": (checks.get("speed_tracking") or {}).get("applicable"),
        "speed_ok": check("speed_tracking"),
        "speed_ratio_median": speed.get("steady_ratio_mean"),
        "speed_mae_mps": speed.get("steady_mae_mps"),
        "speed_std_mps": speed.get("steady_speed_std_mps"),
        "speed_p95_mps": speed.get("steady_abs_err_p95_mps"),
        "lane_ok": check("lane_keeping"),
        "lane_y_rms_m": lane.get("y_rms_m"),
        "lane_heading_rms_rad": lane.get("heading_rms_rad"),
        "joint_ok": check("joint_static_error"),
        "joint_startup_rms_rad": startup.get("joint_rms_rad"),
        "joint_stop_rms_rad": stop.get("joint_rms_rad"),
        "impact_ok": check("start_stop_impact"),
        "impact_startup_rms_rad": impact_rms("startup"),
        "impact_takeup_rms_rad": impact_rms("takeup"),
        "impact_stop_rms_rad": impact_rms("stop"),
        "impact_stop_contact_rms_rad": impact_rms("stop_contact"),
        "fell": stability.get("fell"),
        "max_abs_roll_rad": stability.get("max_abs_roll_rad"),
        "no_fall_ok": check("no_fall"),
        "task_code": task.get("code"),
        "task_ok": task.get("ok"),
        "task_reasons": ";".join(task.get("reasons") or []),
        "verdict_code": (metrics.get("verdict") or {}).get("code"),
    }


def _write_cases(rows, path):
    fields = list(rows[0])
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _summarise(rows, policy):
    groups = {}
    for row in rows:
        key = (row["terrain"], row["cart_mass_kg"], row["velocity_mps"], bool(row["cart_present"]))
        groups.setdefault(key, []).append(row)
    out = []
    for (terrain, mass, velocity, present), items in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2])):
        def frac(name):
            values = [bool(item[name]) for item in items if item[name] is not None]
            return (sum(values), len(values)) if values else (0, 0)

        speed_pass, speed_n = frac("speed_ok")
        lane_pass, lane_n = frac("lane_ok")
        joint_pass, _ = frac("joint_ok")
        impact_pass, _ = frac("impact_ok")
        fall = sum(1 for item in items if item["fell"])
        no_fall_pass, _ = frac("no_fall_ok")
        task_pass, _ = frac("task_ok")
        codes = {}
        for item in items:
            code = item["task_code"]
            codes[code] = codes.get(code, 0) + 1
        out.append({
            "policy": policy,
            "terrain": terrain,
            "cart_mass_kg": mass,
            "velocity_mps": velocity,
            "cart_present": present,
            "n": len(items),
            "speed_applicable": speed_n,
            "speed_pass": speed_pass,
            "speed_ratio_median": _median([item["speed_ratio_median"] for item in items]),
            "speed_mae_median": _median([item["speed_mae_mps"] for item in items]),
            "speed_std_median": _median([item["speed_std_mps"] for item in items]),
            "speed_p95_median": _median([item["speed_p95_mps"] for item in items]),
            "lane_pass": lane_pass,
            "joint_pass": joint_pass,
            "impact_pass": impact_pass,
            "fall": fall,
            "fall_rate": fall / len(items),
            "no_fall_pass": no_fall_pass,
            "task_pass": task_pass,
            "task_codes": ";".join(f"{code}:{count}" for code, count in sorted(codes.items())),
        })
    return out


def _write_summary(rows, path):
    fields = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _latent_points(entries):
    fields = ["source_index", "phase", "connection", "cart_mass_kg", "grade_deg",
              "velocity_mps", "connection_length_m", "row", "column"] + [f"z{i}" for i in range(16)]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    rows = 0
    for index, entry in enumerate(entries):
        metrics = entry.get("metrics", entry)
        case = metrics.get("case") or entry.get("case") or {}
        latent = metrics.get("latent") or {}
        for phase in PHASES:
            vector = latent.get(phase)
            if not vector:
                continue
            record = {
                "source_index": index,
                "phase": phase,
                "connection": case.get("connection"),
                "cart_mass_kg": case.get("cart_mass_kg"),
                "grade_deg": case.get("grade_deg"),
                "velocity_mps": case.get("velocity_mps"),
                "connection_length_m": case.get("connection_length_m"),
                "row": case.get("row"),
                "column": case.get("column"),
            }
            record.update({f"z{i}": value for i, value in enumerate(vector)})
            writer.writerow(record)
            rows += 1
    return buffer.getvalue(), rows


def _latent_eta(entries):
    rows = []
    for phase in PHASES:
        matrix, cases = collect(entries, phase)
        if not matrix:
            continue
        standard, _, _ = _standardize(matrix)
        components, total = principal_components(standard, 1)
        pc1 = [sum(row[j] * components[0][1][j] for j in range(len(row))) for row in standard]
        for key, label in GROUPINGS:
            labels = [case.get(key) for case in cases]
            eta_max, dimension = 0.0, 0
            for j in range(len(matrix[0])):
                value = eta_squared([row[j] for row in standard], labels)
                if value > eta_max:
                    eta_max, dimension = value, j
            pc1_eta = eta_squared(pc1, labels)
            accuracy, majority, n = nearest_centroid_loo(standard, labels)
            single = max(
                (nearest_centroid_loo([[row[j]] for row in standard], labels)[0] for j in range(len(matrix[0]))),
                default=0.0,
            )
            rows.append({
                "phase": phase,
                "group": label,
                "key": key,
                "groups": len(set(labels)),
                "eta2_max": eta_max,
                "eta2_max_dim": dimension,
                "eta2_pc1": pc1_eta,
                "loo_all": accuracy,
                "loo_best_single": single,
                "majority": majority,
                "n": n,
            })
    return rows


def _write_eta(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="导出 play_towing_test 结果为可入库归档")
    parser.add_argument("--run", type=Path, required=True, help="play_test 的 run 目录")
    parser.add_argument("--output", type=Path, required=True, help="归档输出目录")
    parser.add_argument("--policy-name", default=None, help="写进 summary.csv 的策略名，默认取 run 目录名")
    args = parser.parse_args(argv)

    report = args.run / "report.json"
    if not report.is_file():
        parser.error(f"找不到 {report}")
    payload = json.loads(report.read_text(encoding="utf-8"))
    entries = list(payload.get("cases", []))
    if not entries:
        parser.error("report.json 里没有 cases")
    args.output.mkdir(parents=True, exist_ok=True)
    policy = args.policy_name or args.run.name

    rows = [_case_row(index, entry) for index, entry in enumerate(entries)]
    _write_cases(rows, args.output / "cases.csv.gz")
    summary = _summarise(rows, policy)
    _write_summary(summary, args.output / "summary.csv")

    latent_text, latent_rows = _latent_points(entries)
    if latent_rows:
        with gzip.open(args.output / "latent_points.csv.gz", "wt", encoding="utf-8") as stream:
            stream.write(latent_text)
        eta_rows = _latent_eta(entries)
        _write_eta(eta_rows, args.output / "latent_eta.csv")

    experiment = json.loads((args.run / "experiment.json").read_text(encoding="utf-8"))
    metadata = {
        "policy": policy,
        "source_run": str(args.run),
        "source_report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "arguments": experiment.get("arguments", {}),
        "upper_policy": experiment.get("upper_policy"),
        "cases": len(rows),
        "summary_rows": len(summary),
        "latent_rows": latent_rows,
        "terrains": sorted({row["terrain"] for row in rows}),
        "masses_kg": sorted({row["cart_mass_kg"] for row in rows if row["cart_present"]}),
        "velocities_mps": sorted({row["velocity_mps"] for row in rows}),
        "definitions": {
            "speed_*": "steady 窗口的中位速度指标；speed_ok 只在 <=15 kg 的“小车档”判",
            "task_ok": "towing_task_2026-10-19_v2 的五项检查全过；JNT 阈值未标定，当前基本全 0",
            "latent": "16 维 decoder latent 的 phase 均值（--dump-latent），不是逐步轨迹",
        },
        "limits": [
            "连接类型/长度/地形由训练网格决定，不能扫；每个 cell 只落一种 (速度, 质量) 组合",
            "地面摩擦固定 0.8、轮轴阻尼 0.0045，未覆盖训练侧域随机化",
            "latent 坐标没有物理含义，只看分组可分性",
        ],
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[export] {args.output}")
    print(f"  cases={len(rows)} summary={len(summary)} latent_rows={latent_rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
