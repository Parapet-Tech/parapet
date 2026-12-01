from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_no_data_commit.py"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


class RangeModeTests(unittest.TestCase):
    """--range checks every commit in the range, not just the end state."""

    def setUp(self) -> None:
        self.repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.repo)
        git(self.repo, "init", "-q")
        (self.repo / "scripts").mkdir()
        shutil.copy(SCRIPT, self.repo / "scripts/check_no_data_commit.py")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "base")
        self.base = git(self.repo, "rev-parse", "HEAD")

    def commit(self, path: str, delete: bool = False) -> None:
        target = self.repo / path
        if delete:
            git(self.repo, "rm", "-q", path)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("x\n")
            git(self.repo, "add", path)
        git(self.repo, "commit", "-qm", path)

    def run_range(self, revs: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "scripts/check_no_data_commit.py", "--range", revs],
            cwd=self.repo, capture_output=True, text=True,
        )

    def test_clean_range_passes(self) -> None:
        self.commit("parapet/src/lib.rs")
        result = self.run_range(f"{self.base}..HEAD")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_blocked_path_in_range_fails(self) -> None:
        self.commit("parapet-runner/runs/out.jsonl")
        result = self.run_range(f"{self.base}..HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn("parapet-runner/runs/out.jsonl", result.stderr)

    def test_blocked_path_added_then_deleted_still_fails(self) -> None:
        self.commit("schema/eval/staging/rows.yaml")
        self.commit("schema/eval/staging/rows.yaml", delete=True)
        result = self.run_range(f"{self.base}..HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn("schema/eval/staging/rows.yaml", result.stderr)

    def test_blocked_path_before_range_is_not_reported(self) -> None:
        self.commit("TheWall/raw.jsonl")
        mid = git(self.repo, "rev-parse", "HEAD")
        self.commit("docs/readme.md")
        result = self.run_range(f"{mid}..HEAD")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_new_branch_form_with_not_remotes(self) -> None:
        self.commit("curated/set.jsonl")
        result = self.run_range("HEAD --not --remotes=origin")
        self.assertEqual(result.returncode, 1)
        self.assertIn("curated/set.jsonl", result.stderr)

    def test_non_ascii_and_spaced_blocked_paths_fail(self) -> None:
        self.commit("schema/eval/malicious/caf\u00e9 rows.yaml")
        self.commit("curated/tab\tname.jsonl")
        result = self.run_range(f"{self.base}..HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn("schema/eval/malicious/caf\u00e9 rows.yaml", result.stderr)
        self.assertIn("curated/tab\tname.jsonl", result.stderr)

    def test_staged_mode_reports_non_ascii_blocked_path(self) -> None:
        target = self.repo / "TheWall/\u00fcber.jsonl"
        target.parent.mkdir(parents=True)
        target.write_text("x\n")
        git(self.repo, "add", "-A")
        result = subprocess.run(
            [sys.executable, "scripts/check_no_data_commit.py"],
            cwd=self.repo, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("TheWall/\u00fcber.jsonl", result.stderr)

    def test_blocked_path_introduced_by_merge_commit_fails(self) -> None:
        git(self.repo, "checkout", "-qb", "side")
        self.commit("docs/side.md")
        git(self.repo, "checkout", "-q", "-")
        self.commit("docs/main.md")
        git(self.repo, "merge", "-q", "--no-commit", "side")
        target = self.repo / "parapet-runner/runs/evil.jsonl"
        target.parent.mkdir(parents=True)
        target.write_text("x\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "merge")
        result = self.run_range(f"{self.base}..HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn("parapet-runner/runs/evil.jsonl", result.stderr)

    def test_range_and_all_are_exclusive(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/check_no_data_commit.py", "--all", "--range", "HEAD"],
            cwd=self.repo, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
