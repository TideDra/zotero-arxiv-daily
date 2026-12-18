"""Deployment contract: exercise both v1-style settings and the previous fork's receipts."""
import json
import hmac
import os
from pathlib import Path
from types import SimpleNamespace as NS
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from datetime import date

from zotero_arxiv_daily.history.options import configure, validate
from zotero_arxiv_daily.history.delivery_state import Store
from zotero_arxiv_daily.history.replay import daily, replay


def config():
    return NS(
        executor=NS(debug="false", source=["arxiv"], send_empty="0",
                    max_paper_num="12", reranker="local"),
        email=NS(sender="test", receiver="user", sender_password="fake", smtp_server="host",
                 smtp_port="465"),
        zotero=NS(user_id=42, api_key="fake"),
        source=NS(arxiv=NS(category=["cs.LG", "cs.AI"], include_cross_list="false")),
        llm=NS(api=NS(key="fake", base_url="https://example.invalid/v1"),
               api_mode="response", generation_kwargs=NS(model="example")))


class Settings(unittest.TestCase):
    def test_custom_oc_env_strings(self):
        cfg = config()
        with patch.dict(os.environ, {"CUSTOM_CONFIG":"custom", "SMTP_PORT":"587",
                                    "ARXIV_QUERY":"cs.CL", "MAX_PAPER_NUM":"99"}, clear=True):
            configure(cfg)
            validate(cfg)
        self.assertIs(cfg.executor.send_empty, False)
        self.assertIs(cfg.source.arxiv.include_cross_list, False)
        self.assertIs(cfg.executor.debug, False)
        self.assertEqual(cfg.email.smtp_port, 465)
        self.assertEqual(cfg.executor.max_paper_num, 12)
        self.assertEqual(cfg.source.arxiv.category, ["cs.AI", "cs.LG"])

    def test_blank_required_fields(self):
        for section, attr in [("email","sender_password"), ("email","receiver"),
                              ("zotero","api_key"), ("llm.api","key"), ("llm.api","base_url")]:
            cfg = config()
            with self.subTest(section=section, attr=attr), self.assertRaises(ValueError):
                setattr(cfg.llm.api if section == "llm.api" else getattr(cfg, section), attr, "")
                validate(cfg)

    def test_invalid_limits_and_flags(self):
        for name, value in [("max_paper_num", "0"), ("max_paper_num", "-2"),
                            ("send_empty","flase"), ("source","arxiv"),
                            ("source",["arxiv","arxiv"])]:
            cfg = config()
            setattr(cfg.executor, name, value)
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                validate(cfg)

    def test_invalid_categories(self):
        for cats in ["cs.AI", ["cs.AI+cs.LG"], [""]]:
            cfg = config()
            cfg.source.arxiv.category = cats
            with self.assertRaises(ValueError):
                validate(cfg)

    def test_missing_embedding_config(self):
        cfg = config()
        cfg.executor.reranker = "api"
        cfg.reranker = NS(api=NS(key="", base_url="https://api.invalid", model="m", batch_size=None))
        with self.assertRaisesRegex(ValueError,"reranker.api.key"):
            validate(cfg)

    def test_route_cannot_downgrade(self):
        script = Path(__file__).resolve().parents[1] / ".github/run-digest.sh"
        proc = subprocess.run(["bash", script], env={"PATH":"/bin:/usr/bin","REQUIRE_LEDGER":"1"},
                              capture_output=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(b"cannot fall back", proc.stderr)


class LegacyLedger(unittest.TestCase):
    def test_combined_receipts_survive_roundtrip(self):
        def mac(text):
            return hmac.digest(b"old-key", text.encode(), "sha256").hex()
        a,b,c,d = [f"2512.0000{i}" for i in range(1,5)]
        state = dict(version=1, scope=mac("scope:user|cs.AI+cs.LG"), start="2025-12-31",
                     rss=[mac(a)], rss_omitted=[mac(b)], days={
                         "2025-12-31": {"status":"provisional", "ids":[mac(c)]}})
        data = json.dumps(state, sort_keys=True, separators=(",",":"))
        with tempfile.TemporaryDirectory() as folder:
            store = Store(folder, "old-key")
            store.file.write_text(json.dumps({"data":data, "mac":mac(data)}))
            args = ("cs.LG+cs.AI", "user", 1)
            rank = Mock(side_effect=lambda ids:[NS(arxiv_id=x) for x in ids])
            send = Mock()
            daily(store, *args, lambda _: [a+"v2", b, c], rank, send)
            send.assert_not_called()
            replay(store, date(2026,1,8), *args, lambda *_:[a,b,c,d], rank, send)
            rank.assert_called_once_with([d])
            send.assert_called_once()
            after = Store(folder,"old-key").read()
            self.assertEqual(after["rss"], state["rss"])
            self.assertEqual(after["days"]["2025-12-31"], {"status":"sent", "ids":[mac(c), mac(d)]})

    def test_unscoped_old_receipts_cannot_be_reassigned(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(folder,"key")
            store.save(dict(version=1, days={}, start=None, rss=["hash"]))
            with self.assertRaisesRegex(ValueError,"no delivery scope"):
                daily(store, "cs.AI", "other", 1, Mock(), Mock(), Mock())
