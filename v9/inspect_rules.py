"""Enumerate numeric comparison expressions for code review. This is not a parameter count."""

import ast
import csv
from pathlib import Path

FILES = ("columns.py", "resegment.py", "fields.py", "engine.py", "policy.py")


def inspect(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(
            isinstance(n, ast.Constant) and type(n.value) in (int, float)
            for n in ast.walk(node)
        ):
            yield node.lineno, ast.unparse(node)


def main():
    directory = Path(__file__).resolve().parent
    dest = directory.parent / "v9res"
    dest.mkdir(exist_ok=True)
    with (dest / "numeric_rules.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as out:
        writer = csv.writer(out)
        writer.writerow(["module", "line", "numeric_comparison"])
        for name in FILES:
            for line, s in sorted(
                inspect((directory / name).read_text(encoding="utf8"))
            ):
                writer.writerow([name, line, s])


if __name__ == "__main__":
    main()
