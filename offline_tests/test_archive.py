from datetime import date
import unittest
from unittest.mock import patch, MagicMock
from xml.etree.ElementTree import ParseError

from zotero_arxiv_daily.history.archive_query import request, categories, search_day, canonical

D = date(2024, 2, 29)
A, B = "2402.12345", "2402.12346"


def entry(pid=A, stamp="2024-02-29T00:00:00Z", cat="cs.AI"):
    return f"""<entry><id>https://arxiv.org/abs/{pid}v1</id>
    <published>{stamp}</published><x:primary_category term="{cat}"/></entry>"""


def feed(n, body="", offset=0, size=100):
    return f"""<feed xmlns="http://www.w3.org/2005/Atom"
    xmlns:o="http://a9.com/-/spec/opensearch/1.1/" xmlns:x="http://arxiv.org/schemas/atom">
    <o:totalResults>{n}</o:totalResults><o:startIndex>{offset}</o:startIndex>
    <o:itemsPerPage>{size}</o:itemsPerPage>{body}</feed>"""


class ArchiveTests(unittest.TestCase):
    def test_utc_midnights_and_primary_filter(self):
        def fetch(q, offset):
            self.assertIn("[202402290000 TO 202403010000]", q)
            self.assertIn("(cat:cs.AI OR cat:cs.LG)", q)
            return feed(4, entry() + entry("2402.00002", cat="cs.CL")
                        + entry(B, "2024-02-29T23:59:59Z")
                        + entry("2403.00001", "2024-03-01T00:00:00Z"))
        self.assertEqual(search_day(D, categories("cs.LG+cs.AI"), fetch), [A, B])

    def test_zero_requires_metadata(self):
        self.assertEqual(search_day(D, ["cs.AI"], lambda *_: feed(0)), [])
        for xml in ["", "<html/>", feed(0).replace("totalResults", "missing"),
                    feed(0, "<entry><title>Error</title></entry>"), feed(0, "<x:error/>"),
                    feed(0, "<o:totalResults>12</o:totalResults>"), feed(0, "<x:entry/>"),
                    feed(1), feed(1, entry(), 1), feed(1, entry(stamp="2024-02-28T00:00:00Z")),
                    feed(1, entry().replace("primary_category", "other"))]:
            with self.subTest(xml=xml), self.assertRaises((ValueError, ParseError)):
                search_day(D, ["cs.AI"], lambda *_: xml)

    def test_paging(self):
        for second in [feed(2, entry(B), 1), feed(3, entry(B), 1), feed(2, entry(), 1),
                       feed(2, entry(B), 0), feed(2, "", 1)]:
            def fetch(q, offset):
                return second if offset else feed(2, entry(), size=1)
            if second == feed(2, entry(B), 1):
                self.assertEqual(search_day(D, ["cs.AI"], fetch), [A, B])
            else:
                with self.assertRaises(ValueError):
                    search_day(D, ["cs.AI"], fetch)

    @patch("zotero_arxiv_daily.history.archive_query.time.sleep")
    @patch("zotero_arxiv_daily.history.archive_query.urlopen")
    def test_network_retry_is_bounded(self, url, sleep):
        good = MagicMock()
        good.__enter__.return_value.status = 200
        good.__enter__.return_value.read.return_value = b"ok"
        url.side_effect = [TimeoutError(), good]
        self.assertEqual(request("query", 0), b"ok")
        self.assertEqual(url.call_count, 2)
        url.reset_mock()
        url.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            request("query", 0)
        self.assertEqual(url.call_count, 3)

    def test_lookup_and_categories(self):
        self.assertEqual(canonical("hep-th/9901001v12"), "hep-th/9901001")
        for q in ["", "cs.AI++cs.CL", "cs.AI OR all:x"]:
            with self.assertRaises(ValueError):
                categories(q)
    def test_cap_and_offset_validation(self):
        pages = {0: feed(3, entry() + entry(B), size=2),
                 2: feed(3, entry("2402.12347"), 2, size=1)}
        fetch = MagicMock(side_effect=lambda q, off: pages[off])
        self.assertEqual(search_day(D, ["cs.AI"], fetch), [A, B, "2402.12347"])
        self.assertEqual([call.args[1] for call in fetch.call_args_list], [0, 2])

    def test_nonmonotonic_ambiguous_or_contradictory_pages(self):
        for xml in [feed(1, entry(), size=0), feed(0, size=101),
                    feed(1, entry(cat="  ")),
                    feed(1, entry().replace("</entry>", "<id>2402.12345</id></entry>")),
                    feed(2, entry(stamp="2024-02-29T04:00:00Z") + entry(B))]:
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                search_day(D, ["cs.AI"], lambda *_: xml)

    def test_utc_offsets_and_adjacent_day(self):
        one = entry(A, "2024-03-01T07:59:59+08:00")
        two = entry(B, "2024-03-01T08:00:00+08:00")
        self.assertEqual(search_day(D, ["cs.AI"], lambda *_: feed(2, one + two)), [A])
        self.assertEqual(search_day(date(2024, 3, 1), ["cs.AI"], lambda *_: feed(1, two)), [B])

    def test_metadata_is_mandatory_in_tracked_search(self):
        for body in [entry(), entry().replace("</entry>", "<title>paper</title></entry>")]:
            with self.assertRaisesRegex(ValueError, "metadata"):
                search_day(D, ["cs.AI"], lambda *_: feed(1, body), metadata={})

    def test_duplicate_versions_fail_closed(self):
        body = entry() + entry().replace("v1", "v2")
        with self.assertRaisesRegex(ValueError, "Repeated entry"):
            search_day(D, ["cs.AI"], lambda *_: feed(2, body))
