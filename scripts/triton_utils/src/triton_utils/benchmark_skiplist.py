"""The benchmark workflow runs this by path before installing Python packages, so it uses only the stdlib."""
import json
import os
from pathlib import Path


def parse_skip_input(text: str) -> set[str]:
    # Older callers pass Python-style single-quoted lists; leave input that has double quotes alone.
    if '"' not in text:
        text = text.replace("'", '"')
    keys = json.loads(text or "[]")
    if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
        raise TypeError("skip_benchmarks must be a list of strings")
    return set(keys)


def read_skiplist(path: Path) -> set[str]:
    keys = (line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {key for key in keys if key}


def resolve(skiplist_dir: Path, runner_label: str, skip_input: str) -> list[str]:
    skips = parse_skip_input(skip_input)
    # Match existing file names instead of building a path from the label.
    runner_files = [path for path in skiplist_dir.glob("*.txt") if path.stem == runner_label.lower()]
    for path in [skiplist_dir / "all.txt", *runner_files]:
        skips |= read_skiplist(path)
    return sorted(skips)


if __name__ == "__main__":
    resolved = resolve(Path("scripts/skiplist/benchmarks"), os.environ["RUNNER_LABEL"], os.environ["SKIP_BENCHMARKS"])
    print(f"skip_benchmarks={json.dumps(resolved)}")
