import arxiv

def _get_pdf_url_patch(links) -> str:
    """
    Finds the PDF link among a result's links and returns its URL.
    Should only be called once for a given `Result`, in its constructor.
    After construction, the URL should be available in `Result.pdf_url`.
    """
    pdf_urls = [link.href for link in links if "pdf" in link.href]
    if len(pdf_urls) == 0:
        return None
    return pdf_urls[0]

arxiv.Result._get_pdf_url = _get_pdf_url_patch

import argparse
import os
import sys
from dotenv import load_dotenv
if os.getenv("GITHUB_ACTIONS") != "true":
    load_dotenv(override=False)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pyzotero import zotero
from recommender import rerank_paper
from construct_email import render_email, send_email
from tqdm import trange,tqdm
from loguru import logger
from gitignore_parser import parse_gitignore
from tempfile import mkstemp
from paper import ArxivPaper
from llm import set_global_llm
import feedparser
from datetime import UTC, datetime
from functools import cache

from archive_query import hydrate, search_day
from delivery_state import open_store
from replay import daily, replay

def get_zotero_corpus(id:str,key:str) -> list[dict]:
    zot = zotero.Zotero(id, 'user', key)
    collections = zot.everything(zot.collections())
    collections = {c['key']:c for c in collections}
    corpus = zot.everything(zot.items(itemType='conferencePaper || journalArticle || preprint'))
    corpus = [c for c in corpus if c['data']['abstractNote'] != '']
    def get_collection_path(col_key:str) -> str:
        if p := collections[col_key]['data']['parentCollection']:
            return get_collection_path(p) + '/' + collections[col_key]['data']['name']
        else:
            return collections[col_key]['data']['name']
    for c in corpus:
        paths = [get_collection_path(col) for col in c['data']['collections']]
        c['paths'] = paths
    return corpus

def filter_corpus(corpus:list[dict], pattern:str) -> list[dict]:
    _,filename = mkstemp()
    with open(filename,'w') as file:
        file.write(pattern)
    matcher = parse_gitignore(filename,base_dir='./')
    new_corpus = []
    for c in corpus:
        match_results = [matcher(p) for p in c['paths']]
        if not any(match_results):
            new_corpus.append(c)
    os.remove(filename)
    return new_corpus


def rss_ids(query):
    feed = feedparser.parse(f"https://rss.arxiv.org/atom/{query}")
    if 'Feed error for query' in feed.feed.title:
        raise Exception(f"Invalid ARXIV_QUERY: {query}.")
    if getattr(feed, "bozo", False) or getattr(feed, "status", 200) >= 400:
        raise ValueError("Invalid RSS response")
    return [i.id.removeprefix("oai:arXiv.org:") for i in feed.entries
            if i.arxiv_announce_type == "new"]


def get_arxiv_paper(query:str, debug:bool=False) -> list[ArxivPaper]:
    client = arxiv.Client(num_retries=10,delay_seconds=10)
    if not debug:
        papers = []
        all_paper_ids = rss_ids(query)
        bar = tqdm(total=len(all_paper_ids),desc="Retrieving Arxiv papers")
        for i in range(0,len(all_paper_ids),20):
            search = arxiv.Search(id_list=all_paper_ids[i:i+20])
            batch = [ArxivPaper(p) for p in client.results(search)]
            bar.update(len(batch))
            papers.extend(batch)
        bar.close()

    else:
        logger.debug("Retrieve 5 arxiv papers regardless of the date.")
        search = arxiv.Search(query='cat:cs.AI', sort_by=arxiv.SortCriterion.SubmittedDate)
        papers = []
        for i in client.results(search):
            papers.append(ArxivPaper(i))
            if len(papers) == 5:
                break

    return papers



parser = argparse.ArgumentParser(description='Recommender system for academic papers')

def add_argument(*args, **kwargs):
    def get_env(key:str,default=None):
        # handle environment variables generated at Workflow runtime
        # Unset environment variables are passed as '', we should treat them as None
        v = os.environ.get(key)
        if v == '' or v is None:
            return default
        return v
    parser.add_argument(*args, **kwargs)
    arg_full_name = kwargs.get('dest',args[-1][2:])
    env_name = arg_full_name.upper()
    env_value = get_env(env_name)
    if env_value is not None:
        #convert env_value to the specified type
        if kwargs.get('type') == bool:
            env_value = env_value.lower() in ['true','1']
        else:
            env_value = kwargs.get('type')(env_value)
        parser.set_defaults(**{arg_full_name:env_value})


def run_replay(args):
    @cache
    def corpus():
        items = get_zotero_corpus(args.zotero_id, args.zotero_key)
        if args.zotero_ignore:
            items = filter_corpus(items, args.zotero_ignore)
        if not items:
            raise ValueError("No Zotero papers available for ranking")
        return items

    client = arxiv.Client(num_retries=3, delay_seconds=10)

    def lookup(ids):
        return (ArxivPaper(result) for result in client.results(arxiv.Search(id_list=ids)))

    def rank(ids):
        return rerank_paper(hydrate(ids, lookup), corpus())

    @cache
    def configure_llm():
        if args.use_llm_api:
            set_global_llm(api_key=args.openai_api_key, base_url=args.openai_api_base,
                           model=args.model_name, lang=args.language)
        else:
            set_global_llm(lang=args.language)

    def deliver(day, papers):
        if papers:
            configure_llm()
        html = render_email(papers)
        # Rendering can take an hour. Recheck the branch after it, before SMTP.
        store.check_current()
        send_email(args.sender, args.receiver, args.sender_password, args.smtp_server,
                   args.smtp_port, html, digest_day=day.isoformat() if day else None)

    with open_store(args.state_dir, os.environ.pop("STATE_KEY", "")) as store:
        today = datetime.now(UTC).date()
        if args.daily:
            daily(store, args.arxiv_query, args.receiver, args.max_paper_num,
                  rss_ids, rank, deliver, args.send_empty, today)
            if not args.auto_start_date:
                return
        replay(store, today, args.arxiv_query, args.receiver,
               args.max_paper_num, search_day, rank, deliver,
               args.start_date, args.end_date, args.auto_start_date)


if __name__ == '__main__':
    
    add_argument('--zotero_id', type=str, help='Zotero user ID')
    add_argument('--zotero_key', type=str, help='Zotero API key')
    add_argument('--zotero_ignore',type=str,help='Zotero collection to ignore, using gitignore-style pattern.')
    add_argument('--send_empty', type=bool, help='If get no arxiv paper, send empty email',default=False)
    add_argument('--max_paper_num', type=int, help='Maximum number of papers to recommend',default=100)
    add_argument('--arxiv_query', type=str, help='Arxiv search query')
    add_argument('--smtp_server', type=str, help='SMTP server')
    add_argument('--smtp_port', type=int, help='SMTP port')
    add_argument('--sender', type=str, help='Sender email address')
    add_argument('--receiver', type=str, help='Receiver email address')
    add_argument('--sender_password', type=str, help='Sender email password')
    add_argument(
        "--use_llm_api",
        type=bool,
        help="Use OpenAI API to generate TLDR",
        default=False,
    )
    add_argument(
        "--openai_api_key",
        type=str,
        help="OpenAI API key",
        default=None,
    )
    add_argument(
        "--openai_api_base",
        type=str,
        help="OpenAI API base URL",
        default="https://api.openai.com/v1",
    )
    add_argument(
        "--model_name",
        type=str,
        help="LLM Model Name",
        default="gpt-4o",
    )
    add_argument(
        "--language",
        type=str,
        help="Language of TLDR",
        default="English",
    )
    parser.add_argument('--debug', action='store_true', help='Debug mode')
    parser.add_argument("--daily", action="store_true", help="Tracked RSS, then optional catch-up")
    parser.add_argument("--resume", action="store_true", help="Use the delivery ledger")
    add_argument("--start_date", type=str)
    add_argument("--end_date", type=str)
    add_argument("--auto_start_date", type=str)
    add_argument("--state_dir", type=str, default=".delivery")
    args = parser.parse_args()
    if not (args.debug or args.resume or args.start_date or args.end_date):
        args.daily = bool(args.daily or args.auto_start_date or os.getenv("STATE_KEY"))
    if args.daily and (args.resume or args.start_date or args.end_date):
        parser.error("Daily and manual replay modes are mutually exclusive")
    if args.debug and (args.daily or args.resume or args.start_date or args.end_date):
        parser.error("Debug cannot send a replay")
    if args.use_llm_api and not args.openai_api_key:
        parser.error("USE_LLM_API requires OPENAI_API_KEY")
    if args.debug:
        logger.remove()
        logger.add(sys.stdout, level="DEBUG")
        logger.debug("Debug mode is on.")
    else:
        logger.remove()
        logger.add(sys.stdout, level="INFO")

    if args.daily or args.resume or args.start_date or args.end_date:
        run_replay(args)
        sys.exit(0)

    logger.info("Retrieving Zotero corpus...")
    corpus = get_zotero_corpus(args.zotero_id, args.zotero_key)
    logger.info(f"Retrieved {len(corpus)} papers from Zotero.")
    if args.zotero_ignore:
        logger.info(f"Ignoring papers in:\n {args.zotero_ignore}...")
        corpus = filter_corpus(corpus, args.zotero_ignore)
        logger.info(f"Remaining {len(corpus)} papers after filtering.")
    logger.info("Retrieving Arxiv papers...")
    papers = get_arxiv_paper(args.arxiv_query, args.debug)
    if len(papers) == 0:
        logger.info("No new papers found. Yesterday maybe a holiday and no one submit their work :). If this is not the case, please check the ARXIV_QUERY.")
        if not args.send_empty:
          exit(0)
    else:
        logger.info("Reranking papers...")
        papers = rerank_paper(papers, corpus)
        if args.max_paper_num != -1:
            papers = papers[:args.max_paper_num]
        if args.use_llm_api:
            logger.info("Using OpenAI API as global LLM.")
            set_global_llm(api_key=args.openai_api_key, base_url=args.openai_api_base, model=args.model_name, lang=args.language)
        else:
            logger.info("Using Local LLM as global LLM.")
            set_global_llm(lang=args.language)

    html = render_email(papers)
    logger.info("Sending email...")
    send_email(args.sender, args.receiver, args.sender_password, args.smtp_server, args.smtp_port, html)
    logger.success("Email sent successfully! If you don't receive the email, please check the configuration and the junk box.")

