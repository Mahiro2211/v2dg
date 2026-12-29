"""Check the frozen L2 recipe without importing ML dependencies or reading the data."""
import ast
import hashlib
import json
from pathlib import Path

from run import NOTEBOOK


def inspect_notebook():
    params, definitions = {}, {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        lines = source.splitlines(keepends=True)
        for node in ast.parse(source).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                code = "".join(lines[first - 1:node.end_lineno]).rstrip()
                definitions[node.name] = hashlib.sha256(code.encode()).hexdigest()
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            target = node.targets[0]
            if isinstance(target, ast.Name):
                params[target.id] = value
            elif isinstance(target, ast.Tuple):
                for name, item in zip(target.elts, value):
                    if isinstance(name, ast.Name):
                        params[name.id] = item
    return json.loads(json.dumps(params, default=str)), definitions


def main():
    baseline = json.loads(Path(__file__).with_name("L2_baseline.json").read_text(encoding="utf-8"))
    params, definitions = inspect_notebook()
    for key, values in [("constants", params), ("source_sha256", definitions)]:
        changed = [name for name, expected in baseline[key].items() if values.get(name) != expected]
        if changed:
            raise SystemExit(f"Changed {key}: {', '.join(changed)}")
        print(f"Matched {len(baseline[key])} {key} entries")


if __name__ == "__main__":
    main()
