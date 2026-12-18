import os
import tempfile
import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock, patch

from zotero_arxiv_daily.history.delivery_state import Store, local_store, open_store
from zotero_arxiv_daily.history.replay import daily, interval, replay, stable_through

TODAY = date(2026, 1, 10)
A, B, C = "2512.12345", "2512.12346", "2512.12347"


def rank(ids):
    return [SimpleNamespace(arxiv_id=x) for x in reversed(ids)]


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(tmp.name, "test-key")
        self.mail = Mock()
        self.fetch = Mock(return_value=[A])

    def run_days(self, start=None, end=None, **kwargs):
        args = dict(store=self.store, today=TODAY, query="cs.LG+cs.AI", receiver="user",
                    limit=-1, search=self.fetch, rank=rank, deliver=self.mail,
                    start=start, end=end)
        replay(**(args | kwargs))

    def test_no_implicit_origin_even_after_manual(self):
        self.run_days("2025-12-31", "2025-12-31")
        with self.assertRaisesRegex(ValueError, "AUTO_START_DATE"):
            self.run_days()

    def test_invalid_dates_before_io(self):
        for a, b in [("2025-02-29", "2025-03-01"), ("2025-1-01", "2025-01-01"),
                     ("2025-01-01", None), (None, "2025-01-01"),
                     ("2026-01-02", "2026-01-01"), ("2026-01-10", "2026-01-10"),
                     ("2026-01-11", "2026-01-11")]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                self.run_days(a, b)
        self.fetch.assert_not_called()
        self.assertFalse(self.store.file.exists())

    def test_leap_day_and_year_boundary(self):
        self.assertEqual(interval({}, TODAY, "2024-02-29", "2024-03-01", None)[0],
                         date(2024, 2, 29))
        self.fetch.side_effect = [[A], [], [B]]
        self.run_days("2025-12-31", "2026-01-02")
        self.assertEqual([c.args[0] for c in self.fetch.call_args_list],
                         [date(2025, 12, 31), date(2026, 1, 1), date(2026, 1, 2)])
        self.assertEqual(self.mail.call_count, 2)

    def test_empty_then_next_day_and_restart(self):
        self.fetch.side_effect = [[], [A]]
        self.run_days(auto_start="2026-01-01")
        self.assertEqual(self.store.read()["days"]["2026-01-01"]["status"], "empty")
        self.run_days()  # stored origin
        self.mail.assert_called_once()
        self.assertEqual(self.fetch.call_count, 2)

    def test_recent_zero_not_closed_or_queried_automatically(self):
        self.assertEqual(stable_through(TODAY), date(2026, 1, 2))
        self.run_days(auto_start="2026-01-03")
        self.fetch.assert_not_called()
        self.fetch.return_value = []
        self.run_days("2026-01-03", "2026-01-09")
        self.assertFalse(self.store.file.exists())
        self.mail.assert_not_called()

    def test_late_arrival_after_provisional_send(self):
        self.fetch.side_effect = [[A], [A + "v2", B]]
        self.run_days("2026-01-03", "2026-01-03")
        self.assertEqual(self.store.read()["days"]["2026-01-03"]["status"], "provisional")
        self.run_days(auto_start="2026-01-03", today=date(2026, 1, 11))
        self.assertEqual([p.arxiv_id for p in self.mail.call_args.args[1]], [B])
        self.assertEqual(self.store.read()["days"]["2026-01-03"]["status"], "sent")

    def test_manual_window_leaves_gap_and_version_duplicates(self):
        self.fetch.side_effect = [[A + "v2", A], [A, B], [A]]
        self.run_days("2026-01-02", "2026-01-02")
        self.run_days(auto_start="2025-12-31")
        self.assertEqual([[p.arxiv_id for p in c.args[1]] for c in self.mail.call_args_list],
                         [[A], [B]])
        self.assertEqual(self.store.read()["days"]["2026-01-01"]["status"], "covered")

    def test_top_k_does_not_drain_tail_on_retry(self):
        self.fetch.side_effect = [[A, B], [A, B], [A, B, C]]
        for _ in range(3):
            self.run_days("2026-01-01", "2026-01-01", limit=1)
        self.assertEqual([c.args[1][0].arxiv_id for c in self.mail.call_args_list], [B, C])
        self.assertNotIn(A, self.store.file.read_text())
        self.assertNotIn("user", self.store.file.read_text())

    def test_failure_retries_only_unfinished_days(self):
        self.fetch.side_effect = [[A], [B], [B], [C]]
        self.mail.side_effect = [None, RuntimeError("smtp"), None, None]
        with self.assertRaisesRegex(RuntimeError, "smtp"):
            self.run_days(auto_start="2025-12-31")
        self.assertEqual(list(self.store.read()["days"]), ["2025-12-31"])
        self.run_days()
        self.assertEqual([c.args[1][0].arxiv_id for c in self.mail.call_args_list], [A, B, B, C])

    def test_bad_fetch_rank_or_render_preserves_state(self):
        for option in [{"search": Mock(side_effect=TimeoutError)}, {"rank": lambda ids: []},
                       {"deliver": Mock(side_effect=RuntimeError)}]:
            with self.assertRaises((TimeoutError, ValueError, RuntimeError)):
                self.run_days(auto_start="2026-01-01", **option)
            self.assertFalse(self.store.file.exists())

    def test_publish_failure_stops_next_day(self):
        self.store.publish = Mock(side_effect=RuntimeError("publish"))
        with self.assertRaisesRegex(RuntimeError, "publish"):
            self.run_days(auto_start="2026-01-01")
        self.fetch.assert_called_once()
        self.mail.assert_called_once()

    def test_corruption_scope_and_origin_fail_closed(self):
        self.run_days(auto_start="2026-01-02")
        for opts in [dict(receiver="other"), dict(query="cs.CL"), dict(auto_start="2025-01-01")]:
            with self.assertRaises(ValueError):
                self.run_days(**opts)
        self.store.file.write_text(self.store.file.read_text().replace("sent", "lost"))
        with self.assertRaises(ValueError):
            self.run_days()
        self.fetch.assert_called_once()

    def test_exclusive_local_writer(self):
        folder = self.store.file.parent
        with local_store(folder, "key"), self.assertRaises(BlockingIOError):
            with local_store(folder, "key"):
                self.fail()

    def test_runner_requires_token(self):
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}, clear=True):
            with self.assertRaisesRegex(ValueError, "TOKEN"), open_store(".", "key"):
                self.fail()

    def test_replay_then_rss_version_overlap(self):
        self.run_days("2026-01-02", "2026-01-02")
        daily(self.store, "cs.AI+cs.LG", "user", -1,
              lambda _: [A + "v2", B, B + "v3"], rank, self.mail)
        self.assertEqual([p.arxiv_id for p in self.mail.call_args.args[1]], [B])
        self.assertEqual(self.mail.call_count, 2)
        self.assertEqual(len(self.store.read()["days"]), 1)

    def test_rss_success_then_replay_failure_retry(self):
        def newsletter():
            daily(self.store, "cs.AI+cs.LG", "user", -1, lambda _: [A], rank, self.mail)
        newsletter()
        self.fetch.side_effect = [TimeoutError(), [A + "v2"]]
        with self.assertRaises(TimeoutError):
            self.run_days(auto_start="2026-01-02")
        self.assertEqual(self.store.read()["days"], {})
        newsletter()
        self.run_days(auto_start="2026-01-02")
        self.mail.assert_called_once()
        self.assertEqual(self.store.read()["days"]["2026-01-02"]["status"], "covered")

    def test_failed_rss_does_not_hide_paper(self):
        with self.assertRaises(RuntimeError):
            daily(self.store, "cs.AI+cs.LG", "user", -1, lambda _: [A], rank,
                  Mock(side_effect=RuntimeError("SMTP")))
        self.assertFalse(self.store.file.exists())
        self.run_days(auto_start="2026-01-02")
        self.mail.assert_called_once()

    def test_rss_tail_not_drained_by_automatic_history(self):
        daily(self.store, "cs.LG+cs.AI", "user", 1, lambda _: [A, B], rank, self.mail)
        self.fetch.return_value = [A, B + "v2"]
        self.run_days(auto_start="2026-01-02")
        self.mail.assert_called_once()
        self.assertEqual(self.store.read()["days"]["2026-01-02"],
                         {"status": "screened", "ids": []})
        self.run_days("2026-01-02", "2026-01-02")
        self.assertEqual([call.args[1][0].arxiv_id for call in self.mail.call_args_list], [B, A])

    def test_new_rss_batch_does_not_drain_old_tails(self):
        self.fetch.return_value = [A, B]
        self.run_days("2026-01-02", "2026-01-02", limit=1)
        for batch in [[A, B + "v3"], [A, B, C], [A, B]]:
            daily(self.store, "cs.LG+cs.AI", "user", 1, lambda _: batch, rank, self.mail)
        self.assertEqual([call.args[1][0].arxiv_id for call in self.mail.call_args_list], [B, C])

    def test_empty_notice_retry_does_not_close_a_date(self):
        for today in [TODAY, TODAY, date(2026, 1, 11)]:
            daily(self.store, "cs.LG+cs.AI", "user", 1, lambda _: [], rank, self.mail,
                  send_empty=True, today=today)
        self.assertEqual(self.mail.call_count, 2)
        self.assertEqual(self.store.read()["days"], {})
        self.assertIsNone(self.store.read()["start"])

    def test_failed_empty_notice_not_persisted(self):
        with self.assertRaises(RuntimeError):
            daily(self.store, "cs.LG+cs.AI", "user", 1, lambda _: [], rank,
                  Mock(side_effect=RuntimeError), send_empty=True, today=TODAY)
        self.assertFalse(self.store.file.exists())

    def test_provisional_receipt_survives_missing_paper(self):
        self.run_days("2026-01-03", "2026-01-03")
        before = self.store.file.read_bytes()
        self.fetch.return_value = []
        with self.assertRaisesRegex(ValueError, "missing previously"):
            self.run_days(today=date(2026, 1, 11), auto_start="2026-01-03")
        self.assertEqual(before, self.store.file.read_bytes())
