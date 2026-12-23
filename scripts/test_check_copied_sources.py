import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("check_copied_sources.py")
ZERO_HASH = "0" * 64
# Isolate the temporary repository from the user's git configuration (signing, hooks, identity).
ENV = {
    **os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.com", "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.com"
}


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, env=ENV, check=True, capture_output=True)


def check(repo, *args):
    return subprocess.run([sys.executable, SCRIPT, *args], cwd=repo, env=ENV, capture_output=True, text=True,
                          check=False)


def reported(result):
    return [line.split()[0] for line in result.stdout.splitlines() if " has changed since " in line]


@pytest.fixture(name="repo")
def repo_fixture(tmp_path):
    """copy_a.cpp and copy_b.cpp, both behind a.cpp and b.cpp after the last commit."""
    git(tmp_path, "init", "-q")
    for name in ("a", "b"):
        (tmp_path / f"{name}.cpp").write_text(f"int {name};\n")
        (tmp_path / f"copy_{name}.cpp").write_text(f"// copied-from: {name}.cpp\n"
                                                   f"// copied-from-sha256: {ZERO_HASH}\nint {name};\n")
    git(tmp_path, "add", "-A")
    assert check(tmp_path, "--update", "copy_a.cpp", "copy_b.cpp").returncode == 0
    git(tmp_path, "commit", "-qam", "copies in sync")
    for name in ("a", "b"):
        (tmp_path / f"{name}.cpp").write_text(f"int {name} = 1;\n")
    git(tmp_path, "commit", "-qam", "upstream changes both originals")
    return tmp_path


def test_update_changes_only_the_named_copy(repo):
    copy_b = (repo / "copy_b.cpp").read_text()
    with open(repo / "copy_a.cpp", "a", encoding="utf-8") as file:
        file.write("// unstaged edit\n")
    assert check(repo, "--update", "copy_a.cpp").returncode == 0
    assert (repo / "copy_a.cpp").read_text().endswith("// unstaged edit\n")
    assert (repo / "copy_b.cpp").read_text() == copy_b
    git(repo, "add", "-A")
    assert reported(check(repo)) == ["b.cpp"]


def test_changed_since_reports_only_what_a_pr_touches(repo):
    assert reported(check(repo, "--changed-since", "HEAD~1")) == ["a.cpp", "b.cpp"]
    with open(repo / "copy_a.cpp", "a", encoding="utf-8") as file:
        file.write("// an Intel change\n")
    git(repo, "commit", "-qam", "touch copy_a")
    result = check(repo, "--changed-since", "HEAD~1")
    assert result.returncode == 1 and reported(result) == ["a.cpp"]
    assert result.stdout.rstrip().endswith("--update copy_a.cpp")
    (repo / "README").write_text("unrelated\n")
    git(repo, "add", "README")
    git(repo, "commit", "-qm", "unrelated")
    assert check(repo, "--changed-since", "HEAD~1").returncode == 0
