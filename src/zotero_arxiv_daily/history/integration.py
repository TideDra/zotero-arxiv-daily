"""Bridge the v1 executor to the existing v1 delivery ledger, one batch at a time."""
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from hashlib import sha256
import os
from urllib.parse import urlsplit

from .archive_query import canonical, search_day
from .delivery_state import open_store
from .replay import daily, replay, interval


@dataclass
class Candidate:
    arxiv_id: str
    paper: object


def run_tracked(executor, *, start=None, end=None, auto_start=None, resume=False,
                directory=".delivery", today=None):
    from ..construct_email import render_email
    from ..protocol import Paper
    from ..utils import send_email

    config = executor.config
    if config.executor.debug:
        raise ValueError("Debug must not read or update the delivery ledger")
    arxiv = executor.retrievers.get("arxiv")
    if arxiv is None:
        raise ValueError("Tracked delivery requires arxiv in executor.source")
    categories = config.source.arxiv.category
    if isinstance(categories, str) or not categories:
        raise ValueError("Set source.arxiv.category to a list of categories")
    query = "+".join(categories)
    receiver = config.email.receiver
    limit = config.executor.max_paper_num
    today = today or datetime.now(UTC).date()
    batch = {}

    @cache
    def corpus():
        result = executor.filter_corpus(executor.fetch_zotero_corpus())
        if not result:
            raise ValueError("No Zotero papers available for ranking")
        return result

    def add(pid, paper):
        if not paper.title.strip() or not paper.abstract.strip():
            raise ValueError("Missing paper title or abstract")
        batch.setdefault(pid, paper)

    def rss(_query):
        batch.clear()
        for item in arxiv.raw_announcements():
            link = urlsplit(item.entry_id)
            if link.hostname not in ("arxiv.org", "www.arxiv.org", "export.arxiv.org") or not link.path.startswith("/abs/"):
                raise ValueError("Invalid arXiv announcement link")
            pid = canonical(link.path)
            add(pid, Paper(source="arxiv", title=item.title, abstract=item.summary,
                           authors=[a.name for a in item.authors], url=item.entry_id,
                           pdf_url=item.pdf_url))
        for source, retriever in executor.retrievers.items():
            if source == "arxiv":
                continue
            for paper in retriever.retrieve_papers():
                if not paper.url:
                    raise ValueError("Missing external paper URL")
                key = sha256((source + "|" + paper.url).encode()).hexdigest()
                add("external:" + key, paper)
        return list(batch)

    def archive(day, cats):
        batch.clear()
        metadata = {}
        ids = search_day(day, cats, metadata=metadata)
        for pid in ids:
            title, abstract, authors = metadata[pid]
            add(pid, Paper(source="arxiv", title=title, abstract=abstract, authors=authors,
                           url=f"https://arxiv.org/abs/{pid}", pdf_url=f"https://arxiv.org/pdf/{pid}"))
        return ids

    def rank(ids):
        candidates = [batch[pid] for pid in ids]
        keys = {id(batch[pid]): pid for pid in ids}
        ranked = executor.reranker.rerank(candidates, corpus())
        return [Candidate(keys[id(p)], p) for p in ranked]

    def deliver(day, selected):
        papers = []
        for candidate in selected:
            paper = candidate.paper
            if paper.source == "arxiv":
                paper.full_text = arxiv.full_text(candidate.arxiv_id, paper.title)
            # The regular pipeline tolerates LLM errors. A tracked digest must
            # fail before SMTP if generation failed, so the date remains open.
            paper.generate_tldr(executor.openai_client, config.llm, strict=True)
            if not paper.tldr or not paper.tldr.strip():
                raise ValueError("Empty LLM summary")
            paper.generate_affiliations(executor.openai_client, config.llm)
            papers.append(paper)
        html = render_email(papers)
        store.check_current()
        send_email(config, html, digest_day=day.isoformat() if day else None)

    with open_store(directory, os.environ.pop("STATE_KEY", "")) as store:
        if auto_start and not (start or end or resume):
            # Validate before RSS side effects, without persisting an origin.
            interval(store.read(), today, None, None, auto_start)
        if not (start or end or resume):
            daily(store, query, receiver, limit, rss, rank, deliver, config.executor.send_empty, today)
            if not auto_start:
                return
        replay(store, today, query, receiver, limit, archive, rank, deliver, start, end, auto_start)
