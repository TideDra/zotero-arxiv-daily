"""Integration boundaries use local fixtures only. No network or installed app packages."""
from types import SimpleNamespace as NS
import importlib.util
from pathlib import Path
import shutil
import smtplib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from zotero_arxiv_daily.history.delivery_state import branch_store, Store

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_routing(self):
        fake = self.path / "uv"
        fake.write_text('#!/bin/sh\necho "$* ${DELIVERY_TOKEN:-none}"\n')
        fake.chmod(0o700)
        for opts in [{}, {"START_DATE": "bad"}, {"END_DATE": "bad"},
                     {"AUTO_START_DATE": "2024-02-28"}, {"STATE_KEY": "key"}]:
            env = dict(PATH=f"{self.path}:/bin:/usr/bin", DELIVERY_TOKEN="test", **({"STATE_KEY": "key"} | opts if opts else {} ))
            output = subprocess.check_output(["bash", ROOT / ".github/run-digest.sh"],
                                             env=env, text=True)
            expected = "run --frozen src/zotero_arxiv_daily/main.py " + ("test" if opts else "none")
            self.assertEqual(output.strip(), expected)

    def test_missing_key_blocks_manual_run(self):
        proc = subprocess.run(["bash", ROOT / ".github/run-digest.sh"],
                              env={"START_DATE":"2026-01-01","PATH":"/bin:/usr/bin"},
                              capture_output=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(b"STATE_KEY", proc.stderr)

    def test_configured_source_or_fallback(self):
        def select(**env):
            return subprocess.check_output(["/bin/bash", ROOT / ".github/select-source.sh"],
                                           cwd=self.path, env=env, text=True,
                                           stderr=subprocess.PIPE).strip()
        self.assertEqual(select(), ".")
        dest = self.path / "configured"
        dest.mkdir()
        for file in ROOT.glob("*.py"):
            shutil.copy(file, self.path)
            shutil.copy(file, dest)
        self.assertEqual(select(REF="dev", MODE="rss"), "configured")
        self.assertEqual(select(REF="dev", MODE="replay"), ".")
        self.assertEqual(select(REF="dev"), ".")
        # Even identical replay sources can import an unverified dependency.
        (dest / "llm.py").write_text("raise RuntimeError('untrusted module')")
        self.assertEqual(select(REPOSITORY="owner/repo", MODE="replay"), ".")
        (dest / "main.py").write_text("old")
        self.assertEqual(select(REPOSITORY="owner/repo"), ".")
        self.assertEqual(select(REPOSITORY="owner/repo", MODE="rss"), "configured")

    def test_fresh_runners_and_race(self):
        # Only simulate remote operations. No git push subprocess is executed.
        remote = {}
        def command(argv, **options):
            args = argv[1:]
            path = Path(options["cwd"]) / "delivery.json"
            result = ""
            if args[0] == "ls-remote":
                result = "abc refs/heads/arxiv-delivery-state" if remote else ""
            elif args[0] == "ls-tree":
                result = "delivery.json"
            elif args[0] == "show":
                result = remote["data"]
            elif args[0] == "push":
                self.assertEqual(args, ["push", "origin", "HEAD:refs/heads/arxiv-delivery-state"])
                if remote.get("race"):
                    raise subprocess.CalledProcessError(1, argv)
                remote["data"] = path.read_text()
            elif args[0] == "rev-parse":
                result = "abc" if args[1] == "FETCH_HEAD" else "other"
            return Mock(stdout=result)
        with patch("zotero_arxiv_daily.history.delivery_state.subprocess.run", side_effect=command):
            for i in range(2):
                folder = self.path / str(i)
                folder.mkdir()
                store = Store(folder, "test", branch_store(folder, "fake", "token"))
                state = store.read()
                if i == 0:
                    state["start"] = "2026-01-01"
                    store.save(state)
                else:
                    self.assertEqual(state["start"], "2026-01-01")
                    remote["race"] = True
                    with self.assertRaisesRegex(RuntimeError, "push failed"):
                        store.save(state)
                    with self.assertRaisesRegex(RuntimeError, "Unconfirmed"):
                        store.read()

    def test_smtp_refusal_and_quit(self):
        spec = importlib.util.spec_from_file_location("mail_fixture", ROOT / "src/zotero_arxiv_daily/utils.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {m: Mock() for m in ("loguru","pymupdf","pymupdf.layout","pymupdf4llm","omegaconf")}):
            spec.loader.exec_module(module)
        with patch.object(smtplib, "SMTP") as smtp, patch.object(smtplib, "SMTP_SSL") as ssl:
            conn = smtp.return_value
            args = (NS(email=NS(sender="a@test", receiver="b@test", sender_password="pass",
                                smtp_server="example", smtp_port=587)), "html")
            conn.sendmail.return_value = {"b@test": (550, "rejected")}
            with self.assertRaises(smtplib.SMTPRecipientsRefused):
                module.send_email(*args)
            conn.sendmail.return_value = {}
            conn.quit.side_effect = smtplib.SMTPServerDisconnected()
            module.send_email(*args, digest_day="2026-01-01")
            self.assertIn("2026-01-01", conn.sendmail.call_args.args[2])
            ssl.assert_not_called()
