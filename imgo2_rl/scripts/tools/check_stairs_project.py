#!/usr/bin/env python3
"""Standard-library stair geometry/registration/syntax check, without Isaac or GPU."""

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys


ROOT = Path(__file__).resolve().parents[3]
STAIRS = ROOT / "imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs"


def load_geometry():
    spec = importlib.util.spec_from_file_location("_checked_stair_geometry", STAIRS / "geometry.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def declared_config(geometry):
    tree = ast.parse((STAIRS / "terrain.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "StairTerrainGeneratorCfg")
    fields = {}
    names = {"DEFAULT_STEP_COUNTS": geometry.DEFAULT_STEP_COUNTS,
             "DEFAULT_STEP_HEIGHTS": geometry.DEFAULT_STEP_HEIGHTS}
    for node in cls.body:
        if isinstance(node, ast.Assign):
            key, expression = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign):
            key, expression = node.target.id, node.value
        else:
            continue
        if key in {"class_type", "sub_terrains"}:
            continue
        fields[key] = names[expression.id] if isinstance(expression, ast.Name) else ast.literal_eval(expression)
    return SimpleNamespace(**fields)


def write_profile_svg(path, geometry, cfg):
    first_course = geometry.flat_columns(cfg) + cfg.ascent_only_columns
    profiles = []
    for column, baseline, title in (
        (first_course, 250, "Convex pyramid"),
        (cfg.num_cols - 1, 475, "Concave pyramid"),
    ):
        spec = geometry.cell_spec(cfg, cfg.num_rows - 1, column)
        spans = []
        for (dx, dy, dz), (x, y, z) in geometry.pyramid_boxes(spec, cfg.min_platform_length):
            if abs(y - spec.width / 2) < dy / 2:
                spans.append((x - dx / 2, x + dx / 2, z + dz / 2))
        edges = sorted({round(edge, 9) for start, stop, _ in spans for edge in (start, stop)})
        points = []
        for start, stop in zip(edges, edges[1:]):
            middle = (start + stop) / 2.
            top = max(z for left, right, z in spans if left < middle < right)
            points.extend(((start, top), (stop, top)))
        coordinates = " ".join(f"{50 + x * 50:.2f},{baseline - z * 63:.2f}" for x, z in points)
        profiles.append(
            f'<text x="50" y="{baseline - 155}" font-family="sans-serif" font-size="17">{title}</text>'
            f'<polyline points="{coordinates}" fill="none" stroke="#2563eb" stroke-width="3"/>'
        )
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">'
        '<rect width="900" height="520" fill="#f8fafc"/>'
        f'<text x="50" y="38" font-family="sans-serif" font-size="22">Pyramid stairs, {spec.count} risers at {spec.height * 100:.0f} cm</text>'
        + "".join(profiles) + "</svg>\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    geometry = load_geometry()
    cfg = declared_config(geometry)
    geometry.validate_layout(cfg)
    total_boxes = 0
    for row in range(cfg.num_rows):
        for column in range(cfg.num_cols):
            spec = geometry.cell_spec(cfg, row, column)
            items = geometry.pyramid_boxes(spec, cfg.min_platform_length)
            assert all(d > 0 for dimensions, _ in items for d in dimensions)
            if not spec.is_stairs:
                assert len(items) == 1
            if spec.is_stairs:
                boxes_per_step = 4 if spec.starts_on_top else 1
                assert len(items) == 1 + boxes_per_step * spec.count
                for index, (dimensions, center) in enumerate(items[1:]):
                    expected_height = (index // boxes_per_step + 1) * spec.height
                    assert abs(center[2] + dimensions[2] / 2 - expected_height) < 1e-9
            total_boxes += len(items)
    files = sorted(STAIRS.rglob("*.py"))
    for source in files:
        compile(source.read_text(encoding="utf-8-sig"), str(source), "exec")
    registrations = ast.parse((STAIRS / "__init__.py").read_text())
    task_ids = [
        ast.literal_eval(keyword.value)
        for node in ast.walk(registrations)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "gym.register"
        for keyword in node.keywords if keyword.arg == "id"
    ]
    assert task_ids == ["Imgo2-stair-course-ppo"]
    result = {
        "scope": "Standard-library geometry, source syntax and declared registration only; no Isaac or PhysX",
        "cells_checked": cfg.num_rows * cfg.num_cols, "boxes_checked": total_boxes,
        "flat_columns": geometry.flat_columns(cfg), "stair_columns": cfg.num_cols - geometry.flat_columns(cfg),
        "ascent_only_columns": cfg.ascent_only_columns, "descent_only_columns": cfg.top_start_columns,
        "levels": list(zip(cfg.step_counts, cfg.step_heights)), "max_total_rise_m": max(
            n * h for n, h in zip(cfg.step_counts, cfg.step_heights)),
        "python_files_checked": len(files),
        "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    if args.svg:
        write_profile_svg(args.svg, geometry, cfg)
    output = json.dumps(result, indent=2) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
