"""Report copies of upstream files whose original changed since the copy recorded its hash.

A copy names its original in two comment lines, anywhere in the file:

    copied-from: <path of the original>
    copied-from-sha256: <sha256 of the original's content>

Without options, every copy whose original changed is reported with the commits that changed it. After porting what
applies to a copy, `--update <copy>...` records its new hashes. `--headers-only` (the pre-commit hook) only checks that
each header is complete and names an existing original. `--changed-since <rev>` (CI) reports only the copies that
differ from <rev> or whose original does. Staged files are hashed, so line-ending conversion in the checkout does not
affect the check.
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys

SCRIPT = "scripts/check_copied_sources.py"
HEADER = re.compile(rb"copied-from: *(\S+)[ \t]*\r?\n[^\n]*copied-from-sha256: *([0-9a-f]{64})\b")


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, check=False)
    return result.stdout if result.returncode == 0 else None


def staged(path):
    return git("show", f":{path}")


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def copies():
    result = subprocess.run([
        "git", "grep", "--cached", "-l", "-z", "-e", "copied-from:", "-e", "copied-from-sha256:", "--", ".",
        f":!{SCRIPT}", ":!scripts/test_check_copied_sources.py"
    ], capture_output=True, check=False)
    if result.returncode > 1:  # 1 means no file matches
        sys.exit(result.stderr.decode())
    return [path for path in result.stdout.decode().split("\0") if path]


def commits_since(original, recorded):
    """The commits that changed original after its newest version with the recorded hash, or a hint."""
    if git("rev-parse", "--is-shallow-repository") == b"true\n":
        return ["(shallow clone: fetch the full history to list the commits)"]
    for commit in (git("log", "--format=%H", "--", original) or b"").decode().split():
        content = git("show", f"{commit}:{original}")
        if content is not None and sha256(content) == recorded:
            return git("log", "--format=%h %s", f"{commit}..HEAD", "--", original).decode().splitlines()
    return ["(no version of the original in this history has the recorded hash)"]


def update(copy):
    """Record the current hashes in the working-tree copy, keeping its unstaged changes."""

    def rehash(match):
        current = staged(match.group(1).decode())
        if current is None:
            return match.group(0)
        return match.group(0)[:match.start(2) - match.start(0)] + sha256(current).encode()

    with open(copy, "rb") as file:
        content = file.read()
    with open(copy, "wb") as file:
        file.write(HEADER.sub(rehash, content))
    print(f"updated {copy}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headers-only", action="store_true",
                      help="only check that each header is complete and names an existing file")
    mode.add_argument("--changed-since", metavar="REV",
                      help="only report copies that differ from REV or whose original does")
    mode.add_argument("--update", nargs="+", metavar="COPY",
                      help="record the current hashes of these copies' originals")
    return parser.parse_args()


def check(copy, args, changed):
    """Print the problems of one copy and return (broken header or missing original, behind its original)."""
    content = staged(copy)
    headers = HEADER.findall(content)
    broken = content.count(b"copied-from:") != len(headers) or content.count(b"copied-from-sha256:") != len(headers)
    if broken:
        print(f"{copy}: each copied-from: <path> line needs a copied-from-sha256: <64 hex digits> line right below it")
    behind = outdated = False
    for path, recorded in headers:
        original, recorded = path.decode(), recorded.decode()
        current = staged(original)
        if current is None:
            print(f"{copy}: {original} does not exist")
            broken = True
        elif not args.headers_only and sha256(current) != recorded:
            outdated = True
            if args.update or (changed is not None and not {copy, original} & changed):
                continue
            print(f"{original} has changed since {copy} recorded its hash:")
            for line in commits_since(original, recorded):
                print(f"  {line}")
            behind = True
    if outdated and copy in (args.update or ()):
        update(copy)
    return broken, behind


def main():
    args = parse_args()
    toplevel = git("rev-parse", "--show-toplevel")
    if toplevel is None:
        sys.exit("not in a git repository")
    toplevel = os.path.realpath(toplevel.decode().strip())
    if args.update:
        args.update = [os.path.relpath(os.path.realpath(path), toplevel).replace(os.sep, "/") for path in args.update]
    os.chdir(toplevel)
    found = copies()
    unknown = set(args.update or ()) - set(found)
    if unknown:
        sys.exit("no copied-from header in " + ", ".join(sorted(unknown)))
    changed = None
    if args.changed_since:
        diff = git("diff", "--cached", "--name-only", "-z", args.changed_since)
        if diff is None:
            sys.exit(f"cannot compare with {args.changed_since}")
        changed = set(diff.decode().split("\0"))
    results = {copy: check(copy, args, changed) for copy in found}
    behind = [copy for copy, (_, is_behind) in results.items() if is_behind]
    if behind:
        print(f"Port what applies to these copies, then run: python3 {SCRIPT} --update " + " ".join(behind))
    return 1 if behind or any(broken for broken, _ in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
