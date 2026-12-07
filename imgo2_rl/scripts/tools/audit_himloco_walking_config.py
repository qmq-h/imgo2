#!/usr/bin/env python3
"""Compare declared HIM/PPO walking settings using only the standard library.

This reads source via AST. It does not instantiate Isaac configurations, resolve
installed terrain defaults, apply Hydra overrides, or assess walking ability.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
VELOCITY = ROOT / "imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity"


def value(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return {"source_expression": ast.unparse(node)}


def read_class(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    compile(tree, str(path), "exec")
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def overrides(path, name):
    result = {}
    for node in ast.walk(read_class(path, name)):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                result[ast.unparse(target)] = value(node.value)
    return result


def runner_settings(path, name):
    result = {}
    for node in read_class(path, name).body:
        if isinstance(node, ast.Assign):
            expression = node.value
            result[ast.unparse(node.targets[0])] = (
                {keyword.arg: value(keyword.value) for keyword in expression.keywords}
                if isinstance(expression, ast.Call) else value(expression)
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    common = VELOCITY / "velocity_env_cfg.py"
    sources = {
        "ppo": VELOCITY / "base_move/rough_env_cfg.py",
        "him": VELOCITY / "base_move/himloco_env_cfg.py",
    }
    weights = {}
    for node in read_class(common, "RewardsCfg").body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for keyword in node.value.keywords:
                if keyword.arg == "weight":
                    weights[ast.unparse(node.targets[0])] = value(keyword.value)
    names = {"ppo": "Imgo2RoughEnvCfg", "him": "Imgo2HimlocoRoughEnvCfg"}
    declared = {key: overrides(path, names[key]) for key, path in sources.items()}
    rewards = {}
    for key, fields in declared.items():
        rewards[key] = dict(weights)
        for field, setting in fields.items():
            if field.startswith("self.rewards.") and field.endswith(".weight"):
                rewards[key][field.split(".")[2]] = setting
    agents = VELOCITY / "base_move/agents"
    runner_paths = {"ppo": agents / "rsl_rl_ppo_cfg.py", "him": agents / "himloco_rsl_rl_cfg.py"}
    result = {
        "scope": "Declared source settings only; no Isaac, saved-run configuration or walking validation",
        "reward_comparison": {name: {key: rewards[key][name] for key in rewards}
                              for name in sorted(weights)},
        "environment_overrides": declared,
        "runner_settings": {
            "ppo": runner_settings(runner_paths["ppo"], "Imgo2RoughPPORunnerCfg"),
            "him": runner_settings(runner_paths["him"], "PPORunnerCfg"),
        },
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in [common, *sources.values(), *runner_paths.values()]},
    }
    output = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
