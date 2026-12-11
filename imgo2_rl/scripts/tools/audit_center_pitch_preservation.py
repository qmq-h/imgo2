"""Check an additive center-pitch integration against its pre-edit hash baseline.

Stdlib only; never starts a device or a deployment executable.
"""
import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ALLOWED = {
    'imgo2_deploy/real/config/deployment_config.h',
    'imgo2_deploy/real/config/deployment_config.cpp',
    'imgo2_deploy/real/config/deployment.yaml',
    'imgo2_deploy/real/fsm/deployment_context.h',
    'imgo2_deploy/real/fsm/deployment_states.h',
    'imgo2_deploy/real/fsm/deployment_states.cpp',
    'imgo2_deploy/real/apps/deployment_input.h',
    'imgo2_deploy/real/fsm_check.cpp',
    'imgo2_deploy/real/CMakeLists.txt',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backup', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads((args.backup/'baseline_sha256.json').read_text())
    rows = {}
    for name, original in baseline.items():
        path = REPO/name
        current = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        rows[name] = {'before': original, 'after': current, 'unchanged': current == original}
    changed = [name for name, row in rows.items() if not row['unchanged']]
    unexpected = sorted(set(changed)-ALLOWED)
    original_yaml = (args.backup/'imgo2_deploy/real/config/deployment.yaml').read_text()
    current_yaml = (REPO/'imgo2_deploy/real/config/deployment.yaml').read_text()
    yaml_preserved = current_yaml.endswith(original_yaml.split('\n', 1)[1])
    result = {'baseline_files': len(rows), 'unchanged_files': len(rows)-len(changed),
              'changed_files': changed, 'unexpected_changes': unexpected,
              'all_original_yaml_parameters_preserved': yaml_preserved, 'files': rows}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}, indent=2))
    if unexpected or not yaml_preserved:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
