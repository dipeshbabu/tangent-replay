"""Create a new, local source and input manifest. Never replaces an existing run."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = ("transfer", "ranking", "components", "reports")


def freeze(root):
    root = root.resolve()
    if root.name not in SUITES:
        raise ValueError("Unknown benchmark")
    if (root / "records").exists() or any(root.glob("*.claim")):
        raise FileExistsError("Use a fresh directory before collecting data")
    code = root / "bench" if root.name == "transfer" else root
    files = [*code.glob("*.py"), *code.glob("*.sh"), code / "models.json"]
    models = json.loads((code / "models.json").read_bytes())
    inputs = root / "assignments"
    if root.name == "transfer":
        plan = code / "plan.json"
        files.append(plan)
        models = {
            row[0] for jobs in json.loads(plan.read_bytes()).values() for row in jobs
        }
    if root.name == "ranking":
        files.append(code / "policy.json")
    if root.name in {"reports", "components"}:
        files.append(inputs / "provenance.json")
    files.extend(inputs / (name + ".json") for name in models)
    digests = {}
    for path in sorted(files):
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or indirect input: {path.relative_to(root)}")
        payload = path.read_bytes()
        if path.suffix == ".json" and not json.loads(payload):
            raise ValueError(f"Empty input: {path.name}")
        digests[path.relative_to(root).as_posix()] = hashlib.sha256(payload).hexdigest()
    target = root / "freeze.json"
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(digests, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return hashlib.sha256(target.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    args = parser.parse_args()
    print(freeze(HERE / args.suite))
