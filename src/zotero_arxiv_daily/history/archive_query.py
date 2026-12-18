"""Complete, one-day arXiv searches. A missing page is never a zero count."""
from datetime import UTC, datetime, timedelta
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom",
      "o": "http://a9.com/-/spec/opensearch/1.1/",
      "x": "http://arxiv.org/schemas/atom"}
PAGE = 100
DAY = timedelta(days=1)


def categories(query):
    values = sorted(set((query or "").split("+")))
    if not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)?", v) for v in values):
        raise ValueError("Expected ARXIV_QUERY like cs.AI+cs.LG")
    return values


def canonical(value):
    value = re.sub(r"v\d+$", "", value.rsplit("/abs/", 1)[-1])
    if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[A-Za-z.-]+/\d{7})", value):
        raise ValueError("Invalid arXiv ID")
    return value


def request(query, offset):
    params = urlencode(dict(search_query=query, start=offset, max_results=PAGE,
                            sortBy="submittedDate", sortOrder="ascending"))
    for attempt in range(3):
        time.sleep(3.1 * 2**attempt)
        try:
            with urlopen("https://export.arxiv.org/api/query?" + params, timeout=60) as response:
                if response.status != 200:
                    raise ValueError("Unexpected arXiv status")
                return response.read()
        except HTTPError as exc:
            if attempt == 2 or exc.code not in (429, 500, 502, 503, 504):
                raise
            if exc.headers.get("Retry-After"):
                raise  # Leave server-directed delays to the next workflow run.
        except OSError:
            if attempt == 2:
                raise


def search_day(day, cats, fetch=request, *, metadata=None):
    # Include the following midnight in the API window, then enforce [start,end)
    # locally. This also includes submissions at 23:59:59.
    terms = " OR ".join(f"cat:{c}" if "." in c else f"cat:{c} OR cat:{c}.*" for c in cats)
    query = f"({terms}) AND submittedDate:[{day:%Y%m%d}0000 TO {day + DAY:%Y%m%d}0000]"
    seen, matches = set(), []
    previous_stamp = None
    total = None
    while total is None or len(seen) < total:
        root = ET.fromstring(fetch(query, len(seen)))
        if (root.tag != "{%s}feed" % NS["a"]
                or any(node.tag.split("}")[-1].lower() == "error" for node in root.iter())
                or "error" in root.findtext("a:title", "", NS).lower()):
            raise ValueError("Invalid arXiv feed")

        def metric(name):
            nodes = root.findall("o:" + name, NS)
            if len(nodes) != 1 or not (nodes[0].text or "").strip().isdigit():
                raise ValueError("Missing or ambiguous arXiv pagination")
            return int(nodes[0].text)

        count, start, size = map(metric, ("totalResults", "startIndex", "itemsPerPage"))
        entries = root.findall("a:entry", NS)
        if (sum(node.tag.split("}")[-1] == "entry" for node in root) != len(entries)
                or count > 30000 or start != len(seen)
                or total not in (None, count) or size > PAGE
                or (count and not size) or len(entries) != min(size, count - start)):
            raise ValueError("Incomplete or inconsistent arXiv pagination")
        total = count
        for item in entries:
            if any(len(item.findall(key, NS)) != 1
                   for key in ("a:id", "a:published", "x:primary_category")):
                raise ValueError("Missing or ambiguous arXiv entry fields")
            pid = canonical(item.findtext("a:id", "", NS))
            if pid in seen:
                raise ValueError("Repeated entry in paginated search")
            seen.add(pid)
            stamp = datetime.fromisoformat(item.findtext("a:published", "", NS))
            if stamp.tzinfo is None:
                raise ValueError("Missing submission timezone")
            stamp = stamp.astimezone(UTC)
            if previous_stamp is not None and stamp < previous_stamp:
                raise ValueError("Inconsistent submittedDate ordering")
            previous_stamp = stamp
            primary = item.find("x:primary_category", NS)
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)?", primary.get("term", "")):
                raise ValueError("Missing primary category")
            if stamp.date() == day + DAY and stamp.hour == stamp.minute == 0:
                continue
            if stamp.date() != day:
                raise ValueError("Result outside requested range")
            category = primary.get("term")
            if category in cats or category.split(".")[0] in cats:
                matches.append(pid)
                if metadata is not None:
                    title = item.findtext("a:title", "", NS).strip()
                    abstract = item.findtext("a:summary", "", NS).strip()
                    authors = [node.text.strip() for node in item.findall("a:author/a:name", NS)
                               if node.text and node.text.strip()]
                    if not title or not abstract or not authors:
                        raise ValueError("Incomplete historical paper metadata")
                    metadata[pid] = (title, abstract, authors)
    return matches
