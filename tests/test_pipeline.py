"""Run the real CLI and ledger with fake external dependencies."""
from datetime import date
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from delivery_state import Store

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(folder.name, "test")
        self.env = dict(STATE_DIR=folder.name, STATE_KEY="test", RECEIVER="test@example.org",
                        ARXIV_QUERY="cs.AI", MAX_PAPER_NUM="1", LANGUAGE="Chinese")
        modules = "arxiv dotenv pyzotero recommender construct_email tqdm loguru gitignore_parser paper llm feedparser"
        self.mods = {name: Mock() for name in modules.split()}
        zot = self.mods["pyzotero"].zotero.Zotero.return_value
        zot.everything.side_effect = [[], [{"data": {"abstractNote": "corpus", "collections": []}}]]
        self.mods["arxiv"].Client.return_value.results.return_value = [
            SimpleNamespace(arxiv_id="2401.12345"), SimpleNamespace(arxiv_id="2401.12346")]
        self.mods["paper"].ArxivPaper.side_effect = lambda x: x
        self.mods["recommender"].rerank_paper.side_effect = lambda papers, _: papers[::-1]
        self.mail = self.mods["construct_email"]

    def cli(self, *args):
        with patch.dict(os.environ, self.env, clear=True), patch.dict(sys.modules, self.mods), \
                patch.object(sys, "argv", ["main.py", *args]), \
                patch("archive_query.search_day", return_value=["2401.12345", "2401.12346"]), \
                patch("archive_query.urlopen", side_effect=AssertionError("unexpected network")):
            with self.assertRaises(SystemExit) as stop:
                runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
            self.assertEqual(stop.exception.code, 0)

    def test_manual_rerank_llm_render_then_restart(self):
        self.env.update(START_DATE="2024-01-01", END_DATE="2024-01-01")
        self.cli("--resume")
        self.mods["llm"].set_global_llm.assert_called_once_with(lang="Chinese")
        self.mods["recommender"].rerank_paper.assert_called_once()
        chosen = self.mail.render_email.call_args.args[0]
        self.assertEqual([p.arxiv_id for p in chosen], ["2401.12346"])
        self.assertEqual(self.mail.send_email.call_args.kwargs["digest_day"], "2024-01-01")
        self.cli("--resume")
        self.mail.send_email.assert_called_once()
        self.assertEqual(len(self.store.read()["days"]), 1)

    def test_render_failure(self):
        self.mail.render_email.side_effect = RuntimeError("LLM unavailable")
        with self.assertRaisesRegex(RuntimeError, "LLM unavailable"):
            self.cli("--start_date", "2024-01-01", "--end_date", "2024-01-01")
        self.mail.send_email.assert_not_called()
        self.assertFalse(self.store.file.exists())

    def test_uninitialized_rss(self):
        self.env.pop("STATE_KEY")
        self.mods["feedparser"].parse.return_value = SimpleNamespace(
            feed=SimpleNamespace(title="cs.AI"), entries=[])
        self.cli()
        self.mods["feedparser"].parse.assert_called_once_with("https://rss.arxiv.org/atom/cs.AI")
        self.mail.send_email.assert_not_called()
        self.assertFalse(self.store.file.exists())

    def test_tracked_rss_first_then_same_and_new_ids(self):
        self.env.update(AUTO_START_DATE="2024-01-01")
        self.mods["feedparser"].parse.return_value = SimpleNamespace(
            feed=SimpleNamespace(title="cs.AI"), entries=[
                SimpleNamespace(id="oai:arXiv.org:2401.12345v2", arxiv_announce_type="new"),
                SimpleNamespace(id="oai:arXiv.org:2401.12346", arxiv_announce_type="cross")])
        self.mods["arxiv"].Client.return_value.results.side_effect = [
            [SimpleNamespace(arxiv_id="2401.12345")], [SimpleNamespace(arxiv_id="2401.12346")]]
        with patch("replay.stable_through", return_value=date(2024, 1, 1)):
            self.cli("--daily")
        self.assertEqual([c.kwargs["digest_day"] for c in self.mail.send_email.call_args_list],
                         [None, "2024-01-01"])
        self.assertEqual([c.args[0][0].arxiv_id for c in self.mail.render_email.call_args_list],
                         ["2401.12345", "2401.12346"])
        self.assertEqual(len(self.store.read()["rss"]), 1)

    def test_key_only_tracks_rss_without_guessing_origin(self):
        self.mods["feedparser"].parse.return_value = SimpleNamespace(
            feed=SimpleNamespace(title="cs.AI"), entries=[
                SimpleNamespace(id="oai:arXiv.org:" + pid, arxiv_announce_type="new")
                for pid in ("2401.12345", "2401.12346")])
        self.cli("--daily")
        self.cli("--daily")
        self.mail.send_email.assert_called_once()
        self.assertIsNone(self.store.read()["start"])
        self.assertEqual(self.store.read()["days"], {})

    def test_default_cli_with_key_cannot_bypass_ledger(self):
        self.mods["feedparser"].parse.return_value = SimpleNamespace(
            feed=SimpleNamespace(title="cs.AI"), entries=[
                SimpleNamespace(id="oai:arXiv.org:" + pid, arxiv_announce_type="new")
                for pid in ("2401.12345", "2401.12346")])
        self.cli()
        self.cli()
        self.mail.send_email.assert_called_once()
        self.assertEqual(len(self.store.read()["rss"]), 1)

    def test_state_changed_during_render_blocks_smtp(self):
        self.store.check_current = Mock(side_effect=RuntimeError("remote changed"))
        with patch("delivery_state.open_store") as opened:
            opened.return_value.__enter__.return_value = self.store
            with self.assertRaisesRegex(RuntimeError, "remote changed"):
                self.cli("--start_date", "2024-01-01", "--end_date", "2024-01-01")
        self.mail.render_email.assert_called_once()
        self.mail.send_email.assert_not_called()
        self.assertFalse(self.store.file.exists())
