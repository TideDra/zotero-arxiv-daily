import os
from pathlib import Path
import re
import subprocess
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

from zotero_arxiv_daily.history.delivery_state import Store, branch_store, open_store

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(TestCase):
    def test_raw_actions_yaml(self):
        yaml = (ROOT / ".github/workflows/main.yml").read_text()
        self.assertEqual(re.findall(r"^([a-z]+):", yaml, re.M),
                         ["name", "on", "concurrency", "permissions", "jobs"])
        for line in ["  workflow_dispatch:", "  schedule:", "  group: arxiv-delivery",
                     "  cancel-in-progress: false", "  queue: max", "      contents: write",
                     "          ref: ${{ github.sha }}", "          ref: ${{ vars.REF }}",
                     "          repository: ${{ vars.REPOSITORY || github.repository }}"]:
            self.assertIn(line, yaml.splitlines())
        self.assertEqual(yaml.count("persist-credentials: false"), 3)
        self.assertNotIn("actions: write", yaml.split("  calculate-and-send:")[1])

        self.assertIn("permissions: {}", yaml.splitlines())
        self.assertEqual(re.findall(r"^      (\w+: (?:write|read))$", yaml, re.M),
                         ["actions: write", "contents: read", "contents: write"])
        self.assertIn("if: steps.source.outputs.dir == 'configured'", yaml)
        route, jobs = yaml.split("  rss:\n")
        rss, tracked = jobs.split("  calculate-and-send:\n")
        self.assertIn("permissions: {}", route.split("  route:")[1])
        self.assertIn("needs.route.outputs.mode == 'rss'", rss)
        self.assertIn("needs.route.outputs.mode == 'tracked'", tracked)
        self.assertNotIn("contents: write", rss)
        self.assertNotIn("github.token", rss)
        self.assertNotIn("STATE_KEY", rss)
        self.assertIn("contents: write", tracked)
        self.assertIn("STATE_KEY: ${{ secrets.STATE_KEY }}", tracked)
        self.assertIn("DELIVERY_TOKEN: ${{ github.token }}", tracked)
        self.assertIn("REQUIRE_LEDGER: '1'", tracked)
        self.assertNotIn("vars.REPOSITORY", tracked)
        self.assertNotIn("vars.REF", tracked)
        self.assertNotIn("working-directory:", tracked)

    def test_all_workflow_events_and_branch_guards(self):
        folder = ROOT / ".github/workflows"
        triggers = {"main.yml": ["workflow_dispatch", "schedule"], "test.yml": ["workflow_dispatch"],
                    "ci.yml": ["workflow_dispatch", "push", "pull_request"]}
        self.assertEqual({x.name for x in folder.glob("*.y*ml")}, set(triggers))
        for file, expected in triggers.items():
            raw = (folder / file).read_text()
            block = re.split(r"^\S", raw.split("\non:\n", 1)[1], maxsplit=1, flags=re.M)[0]
            self.assertEqual(re.findall(r"^  ([a-z_]+):", block, re.M), expected)
            if file == "ci.yml":
                self.assertIn("uv run pytest tests", raw)
                self.assertNotIn("secrets.", raw)
                self.assertNotIn("run-digest", raw)
                self.assertNotIn(": write", raw)
                continue
            self.assertNotIn("cat config/custom.yaml", raw)
            guard = "    if: github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"
            self.assertEqual(raw.count(guard), raw.count("    runs-on:"))
            self.assertIn(guard, raw.split("  calculate-and-send:\n")[1])
            if file == "test.yml":
                self.assertIn("  contents: read", raw)
                self.assertNotIn(": write", raw)
                self.assertIn("persist-credentials: false", raw)

    def test_fetch_head_change_is_a_real_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch("zotero_arxiv_daily.history.delivery_state.subprocess.run") as run:
            run.side_effect = [Mock(stdout=text) for text in
                               ("", "", "abc refs/heads/arxiv-delivery-state", "",
                                "delivery.json", "changed")]
            with self.assertRaisesRegex(RuntimeError, "changed during fetch"):
                branch_store(tmp, "fake", "test")
            self.assertEqual(run.call_args.args[0], ["git", "rev-parse", "FETCH_HEAD"])

    def test_concurrent_creation_detected_before_send(self):
        with tempfile.TemporaryDirectory() as tmp, patch("zotero_arxiv_daily.history.delivery_state.subprocess.run") as run:
            run.side_effect = [Mock(stdout=text) for text in
                               ("", "", "", "new refs/heads/arxiv-delivery-state")]
            store = Store(tmp, "test", branch_store(tmp, "fake", "test"))
            with self.assertRaisesRegex(RuntimeError, "changed during delivery"):
                store.check_current()

    def test_writes_only_to_dispatching_fork(self):
        env = dict(GITHUB_REPOSITORY="me/fork", GITHUB_SERVER_URL="https://github.com",
                   GITHUB_ACTIONS="true", DELIVERY_TOKEN="test", REPOSITORY="other/project")
        with patch.dict(os.environ, env, clear=True), patch("zotero_arxiv_daily.history.delivery_state.branch_store") as branch:
            with open_store(".", "secret"):
                self.assertEqual(branch.call_args.args[1], "https://github.com/me/fork.git")
                self.assertNotIn("DELIVERY_TOKEN", os.environ)

    def test_git_failure_cannot_look_like_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp, patch("zotero_arxiv_daily.history.delivery_state.subprocess.run") as run:
            run.side_effect = [Mock(stdout=""), Mock(stdout=""),
                               subprocess.CalledProcessError(128, "git ls-remote")]
            with self.assertRaises(subprocess.CalledProcessError):
                branch_store(tmp, "fake", "test")

    def test_local_git_read_without_push(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote = Path(tmp) / "fixture"
            local = Path(tmp) / "runner"
            remote.mkdir()
            local.mkdir()

            def git(cwd, *args):
                return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

            git(remote, "init", "-q", "-b", "arxiv-delivery-state")
            data = {"days": {}, "version": 1, "start": "2026-01-01"}
            Store(remote, "fixture").save(data)
            git(remote, "add", "delivery.json")
            git(remote, "-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                "-c", "commit.gpgSign=false", "commit", "-qm", "fixture")
            branch_store(local, remote.as_uri(), "")
            self.assertEqual(git(local, "rev-parse", "HEAD"), git(remote, "rev-parse", "HEAD"))
            self.assertEqual(Store(local, "fixture").read(), data)

    def test_embedding_key_only_for_fork_code(self):
        yaml = (ROOT / ".github/workflows/main.yml").read_text()
        rss, tracked = yaml.split("  calculate-and-send:\n")
        self.assertIn("EMBEDDING_API_KEY: ${{ steps.source.outputs.dir == '.' && secrets.EMBEDDING_API_KEY || '' }}", rss)
        self.assertIn("EMBEDDING_API_KEY: ${{ secrets.EMBEDDING_API_KEY }}", tracked)
        self.assertNotIn("EMBEDDING_API_KEY", (ROOT / ".github/workflows/ci.yml").read_text())
