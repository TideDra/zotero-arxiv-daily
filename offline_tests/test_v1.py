"""Exercise the real adapter, receipt format, Paper, HTML and SMTP call without network."""
import os
import sys
import json
import hmac
import smtplib
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from zotero_arxiv_daily.history import integration
from zotero_arxiv_daily.history.options import configure, options
from zotero_arxiv_daily.history.delivery_state import Store
from test_archive import feed, entry, A, B, D

NOW = date(2024, 3, 8)
DAY = D.isoformat()


def atom(pid):
    return entry(pid).replace("</entry>", f"""<title>Paper {pid}</title>
    <summary>New method</summary><author><name>Author</name></author></entry>""")


class V1Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name
        self.store = Store(self.folder, "secret")
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        deps = {name: Mock() for name in ("tiktoken", "openai", "loguru", "omegaconf",
                                         "pymupdf", "pymupdf.layout", "pymupdf4llm")}
        def encode(text, *, disallowed_special="all"):
            # Model tiktoken's default rejection with one character per test token.
            if disallowed_special and any(t in text for t in ("<|endoftext|>", "<|endofprompt|>")):
                raise ValueError("disallowed special token")
            return list(text)

        deps["tiktoken"].encoding_for_model.return_value = NS(encode=encode, decode="".join)
        self.enterContext(patch.dict(sys.modules, deps))
        self.smtp = self.enterContext(patch.object(smtplib, "SMTP")).return_value
        self.smtp.sendmail.return_value = {}
        self.enterContext(patch.object(smtplib, "SMTP_SSL", side_effect=AssertionError("no network")))
        self.llm = Mock()
        self.llm.chat.completions.create.return_value = NS(choices=[NS(message=NS(content="TLDR"))])
        self.arxiv = Mock()
        self.arxiv.raw_announcements.return_value = [
            NS(entry_id="https://arxiv.org/abs/"+A+"v3", title="RSS", summary="abstract",
               authors=[NS(name="Ann")], pdf_url="https://arxiv.org/pdf/"+A)]
        self.arxiv.full_text.return_value = None
        self.cfg = NS(source=NS(arxiv=NS(category=["cs.AI"])), executor=NS(
            debug=False, send_empty=False, max_paper_num=1),
            email=NS(receiver="user", sender="test", sender_password="test",
                     smtp_server="example.invalid", smtp_port=587),
            llm={"api_mode": "chat_completion", "generation_kwargs": {"model": "test"}})
        self.exe = NS(config=self.cfg, openai_client=self.llm,
                      retrievers={"arxiv": self.arxiv}, filter_corpus=lambda c:c,
                      fetch_zotero_corpus=Mock(return_value=["corpus"]),
                      reranker=NS(rerank=Mock(side_effect=lambda papers, _:papers[::-1])))
        self.xml = feed(2, atom(A)+atom(B))
        def archive(day, cats, **kw):
            return real(day, cats, fetch=lambda *_: self.xml, **kw)
        real = integration.search_day
        self.search = self.enterContext(patch.object(integration, "search_day", side_effect=archive))

    def run_mode(self, **kw):
        os.environ["STATE_KEY"] = "secret"
        integration.run_tracked(self.exe, today=NOW, directory=self.folder, **kw)

    def test_daily_before_replay_then_restart(self):
        self.run_mode(auto_start=DAY)
        self.exe.fetch_zotero_corpus.assert_called_once()
        self.assertEqual([c.args[0] for c in self.arxiv.full_text.call_args_list], [A, B])
        self.assertEqual(self.smtp.sendmail.call_count, 2)
        self.assertIn(DAY, self.smtp.sendmail.call_args.args[2])
        self.run_mode(auto_start=DAY)
        self.search.assert_called_once()
        self.assertEqual(self.smtp.sendmail.call_count, 2)

    def test_manual_rank_before_fulltext_and_shared_receipts(self):
        self.run_mode(start=DAY, end=DAY)
        self.arxiv.raw_announcements.assert_not_called()
        self.arxiv.full_text.assert_called_once_with(B, "Paper "+B)
        self.assertEqual(len(self.exe.reranker.rerank.call_args.args[0]), 2)
        self.run_mode()
        self.smtp.sendmail.assert_called_once()

    def test_legacy_signed_receipt(self):
        def mac(text):
            return hmac.digest(b"secret", text.encode(), "sha256").hex()
        data = json.dumps({"version":1, "days":{}, "start":None, "rss":[mac(A)],
                           "scope":mac("scope:user|cs.AI")})
        Path(self.folder, "delivery.json").write_text(json.dumps({"data":data, "mac":mac(data)}))
        self.run_mode()
        self.smtp.sendmail.assert_not_called()
        self.run_mode(start=DAY, end=DAY)
        self.arxiv.full_text.assert_called_once_with(B, "Paper "+B)

    def test_bad_page_does_not_commit(self):
        self.xml = feed(3, atom(A)+atom(B))
        with self.assertRaises(ValueError):
            self.run_mode(start=DAY, end=DAY)
        self.assertFalse(self.store.file.exists())
        self.smtp.sendmail.assert_not_called()

    def test_replay_literal_tokens_in_both_prompts(self):
        marker = "<|endoftext|> and <|endofprompt|>"
        self.arxiv.full_text.return_value = marker + "x" * 5000
        create = self.llm.chat.completions.create
        create.side_effect = [NS(choices=[NS(message=NS(content=value))])
                              for value in ("TLDR", '["Lab"]')]
        self.run_mode(start=DAY, end=DAY)
        self.run_mode(start=DAY, end=DAY)
        prompts = [call.kwargs["messages"][-1]["content"] for call in create.call_args_list]
        self.assertEqual(list(map(len, prompts)), [4000, 2000])
        for prompt in prompts:
            self.assertIn(marker, prompt)
        self.smtp.sendmail.assert_called_once()

    def test_rss_literal_token_in_abstract(self):
        abstract = "We study <|endoftext|> in training data."
        self.arxiv.raw_announcements.return_value[0].summary = abstract
        self.run_mode()
        create = self.llm.chat.completions.create
        create.assert_called_once()
        self.assertIn(abstract, create.call_args.kwargs["messages"][-1]["content"])
        self.smtp.sendmail.assert_called_once()

    def test_llm_failure_not_converted_to_abstract(self):
        self.llm.chat.completions.create.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.run_mode()
        self.smtp.sendmail.assert_not_called()
        self.assertFalse(self.store.file.exists())

    def test_smtp_failure_retries(self):
        self.smtp.sendmail.side_effect = [smtplib.SMTPException(), {}]
        with self.assertRaises(smtplib.SMTPException):
            self.run_mode()
        self.assertFalse(self.store.file.exists())
        self.run_mode()
        self.assertEqual(len(self.store.read()["rss"]), 1)

    def test_debug_isolation(self):
        self.cfg.executor.debug = True
        with self.assertRaises(ValueError):
            self.run_mode()
        self.arxiv.raw_announcements.assert_not_called()

    def test_external_source_daily_only(self):
        from zotero_arxiv_daily.protocol import Paper
        self.arxiv.raw_announcements.return_value = []
        external = Mock()
        external.retrieve_papers.return_value = [
            Paper("chemrxiv", "Title", ["Author"], "Text", "https://example.invalid/1",
                  pdf_url="https://example.invalid/1.pdf")]
        self.exe.retrievers["chemrxiv"] = external
        self.run_mode()
        self.run_mode()
        self.smtp.sendmail.assert_called_once()
        self.run_mode(start=DAY, end=DAY)
        self.assertEqual(external.retrieve_papers.call_count, 2)

    def test_legacy_options(self):
        os.environ.update(ARXIV_QUERY="cs.AI+cs.LG", SMTP_PORT="465", MAX_PAPER_NUM="-1",
                          SEND_EMPTY="false")
        configure(self.cfg)
        self.assertEqual(self.cfg.source.arxiv.category, ["cs.AI", "cs.LG"])
        self.assertEqual(self.cfg.email.smtp_port, 465)
        self.assertEqual(self.cfg.executor.max_paper_num, -1)
        self.assertFalse(self.cfg.executor.send_empty)
        self.assertIsNone(options(False))
        os.environ["START_DATE"] = DAY
        with self.assertRaises(ValueError):
            options(False)
        os.environ["STATE_KEY"] = "key"
        with self.assertRaises(ValueError):
            options(False)
        os.environ["END_DATE"] = DAY
        self.assertEqual(options(False)["end"], DAY)

    def test_legacy_actions_require_explicit_target(self):
        os.environ.update(DELIVERY_WORKFLOW="1", SMTP_PORT="465", SMTP_SERVER="smtp.test")
        self.cfg.llm = NS(api=NS())
        with self.assertRaisesRegex(ValueError, "CUSTOM_CONFIG"):
            configure(self.cfg)
        os.environ["ARXIV_QUERY"] = "cs.AI"
        with self.assertRaisesRegex(ValueError, "OPENAI_API_BASE"):
            configure(self.cfg)
        os.environ["OPENAI_API_BASE"] = "https://provider.invalid/v1"
        configure(self.cfg)
        self.assertEqual(self.cfg.llm.api.base_url, "https://provider.invalid/v1")
        os.environ["USE_LLM_API"] = "false"
        with self.assertRaisesRegex(ValueError, "llama.cpp"):
            configure(self.cfg)

    def test_custom_config_has_precedence(self):
        os.environ.update(CUSTOM_CONFIG="explicit", ARXIV_QUERY="cs.CL", SMTP_PORT="465")
        configure(self.cfg)
        self.assertEqual(self.cfg.source.arxiv.category, ["cs.AI"])
        self.assertEqual(self.cfg.email.smtp_port, 587)

    def test_pre_send_race_and_no_ledger(self):
        with patch.object(integration, "open_store") as opened:
            opened.return_value.__enter__.return_value = self.store
            self.store.check_current = Mock(side_effect=RuntimeError("changed"))
            with self.assertRaisesRegex(RuntimeError, "changed"):
                self.run_mode()
        self.smtp.sendmail.assert_not_called()
        self.assertFalse(self.store.file.exists())

    def test_rss_success_survives_failed_history(self):
        self.xml = feed(2, atom(B))
        with self.assertRaises(ValueError):
            self.run_mode(auto_start=DAY)
        self.smtp.sendmail.assert_called_once()
        self.assertEqual(self.store.read()["days"], {})
        self.xml = feed(2, atom(A)+atom(B))
        self.run_mode(auto_start=DAY)
        self.assertEqual(self.smtp.sendmail.call_count, 2)
        self.assertIn(DAY, self.smtp.sendmail.call_args.args[2])

    def test_v1_entrypoint_routes_legacy_and_tracked(self):
        import runpy
        self.cfg.llm = NS(api=NS(key="fake", base_url="https://mock.invalid/v1"),
                          api_mode="response", generation_kwargs=NS(model="model"))
        self.cfg.zotero = NS(user_id=123, api_key="fake")
        self.cfg.executor.source = ["arxiv"]
        self.cfg.executor.reranker = "local"
        self.cfg.source.arxiv.include_cross_list = False
        hydra = Mock()
        hydra.main.return_value = lambda func: func
        executor = Mock()
        stubs = {"hydra":hydra, "dotenv":Mock(), "zotero_arxiv_daily.executor":executor}
        with patch.dict(sys.modules, stubs), patch.object(integration, "run_tracked") as tracked:
            module = runpy.run_module("zotero_arxiv_daily.main", run_name="v1_entry")
            module["main"](self.cfg)
            executor.Executor.return_value.run.assert_called_once()
            tracked.assert_not_called()
            os.environ.update(STATE_KEY="secret", START_DATE=DAY, END_DATE=DAY)
            module["main"](self.cfg)
            self.assertEqual(tracked.call_args.kwargs["start"], DAY)
            self.assertEqual(tracked.call_args.kwargs["end"], DAY)
            executor.Executor.return_value.run.assert_called_once()

    def test_bad_scope_rejected_before_fetch(self):
        self.run_mode()
        self.cfg.email.receiver = "someone-else"
        with self.assertRaisesRegex(ValueError, "another receiver"):
            self.run_mode()
        self.arxiv.raw_announcements.assert_called_once()
        self.smtp.sendmail.assert_called_once()

    def test_invalid_origin_does_not_partially_send(self):
        with self.assertRaisesRegex(ValueError, "YYYY"):
            self.run_mode(auto_start="20240229")
        self.arxiv.raw_announcements.assert_not_called()
        self.smtp.sendmail.assert_not_called()
        self.assertFalse(self.store.file.exists())

    def test_invalid_rss_link_does_not_create_receipt(self):
        self.arxiv.raw_announcements.return_value[0].entry_id = "https://example.invalid/abs/" + A
        with self.assertRaisesRegex(ValueError,"announcement link"):
            self.run_mode()
        self.assertFalse(self.store.file.exists())
        self.smtp.sendmail.assert_not_called()
