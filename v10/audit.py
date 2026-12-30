"""Enumerate review sites in replaced modules. Not a count of manual parameters."""

import ast
import csv

from runtime import ROOT

REPLACED = {
    "v92": {
        "v8": "seven calibrate region gridocr joint tableprep readlatin",
        "v9": "columns engine fields policy resegment",
    },
    "v10": {"v10": "geometry distributions classify flow optical document"},
    "v101": {
        "v10": "geometry distributions classify flow optical document margins revised"
    },
}


def inspect(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare):
            constants = [
                n.value
                for n in ast.walk(node)
                if isinstance(n, ast.Constant) and type(n.value) in (int, float)
            ]
            if constants:
                kind = (
                    "float comparison"
                    if any(isinstance(x, float) for x in constants)
                    else "integer comparison"
                )
                yield node.lineno, kind, ast.unparse(node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"sub", "subn", "replace", "translate"}:
                yield node.lineno, "rewrite call", ast.unparse(node)


def sites():
    for revision, folders in REPLACED.items():
        for folder, names in folders.items():
            for name in names.split():
                filename = f"{folder}/{name}.py"
                s = (ROOT / filename).read_text(encoding="utf8")
                for line, kind, expr in sorted(inspect(s)):
                    yield revision, filename, line, kind, expr


def main():
    target = ROOT / "v10res"
    target.mkdir(exist_ok=True)
    with (target / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["version", "file", "line", "kind", "expression"])
        out.writerows(sites())


if __name__ == "__main__":
    main()
