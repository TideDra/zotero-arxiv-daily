"""Compatibility for existing fork settings. Never print credentials or config."""
import os
from urllib.parse import urlsplit


def flag(value, name):
    if value is None:
        return False
    text = str(value).strip().lower()
    if text not in ("true", "false", "1", "0"):
        raise ValueError(f"{name} must be true/false or 1/0")
    return text in ("true", "1")


def validate(cfg):
    """Resolve the effective Hydra values before any external calls."""
    exe = cfg.executor
    exe.debug = flag(exe.debug, "executor.debug")
    exe.send_empty = flag(exe.send_empty, "executor.send_empty")
    exe.max_paper_num = int(str(exe.max_paper_num))
    if exe.max_paper_num != -1 and exe.max_paper_num <= 0:
        raise ValueError("max_paper_num must be positive or -1")
    if not exe.source or isinstance(exe.source, str) or len(set(exe.source)) != len(exe.source):
        raise ValueError("executor.source must be a list of distinct sources")
    if "arxiv" in exe.source:
        from .archive_query import categories
        source = cfg.source.arxiv
        if not source.category or isinstance(source.category, str):
            raise ValueError("source.arxiv.category must be a list")
        if any(not isinstance(c, str) or "+" in c for c in source.category):
            raise ValueError("Use one arXiv category per list item")
        source.category = categories("+".join(c.strip() for c in source.category))
        source.include_cross_list = flag(source.include_cross_list, "include_cross_list")
    cfg.email.smtp_port = int(str(cfg.email.smtp_port))
    if not 1 <= cfg.email.smtp_port <= 65535:
        raise ValueError("Invalid SMTP port")
    required = {"zotero.user_id":cfg.zotero.user_id, "zotero.api_key":cfg.zotero.api_key,
                "email.smtp_server":cfg.email.smtp_server, "email.sender":cfg.email.sender,
                "email.receiver":cfg.email.receiver, "email.sender_password":cfg.email.sender_password,
                "llm.api.key":cfg.llm.api.key, "llm.generation_kwargs.model":cfg.llm.generation_kwargs.model}
    if exe.reranker not in ("local", "api"):
        raise ValueError("Unknown executor.reranker")
    if exe.reranker == "api":
        api = cfg.reranker.api
        required.update({"reranker.api.key":api.key, "reranker.api.base_url":api.base_url,
                         "reranker.api.model":api.model})
        endpoint = urlsplit(api.base_url or "")
        if endpoint.scheme not in ("https", "http") or not endpoint.hostname:
            raise ValueError("Invalid reranker.api.base_url")
        if api.batch_size is not None:
            api.batch_size = int(str(api.batch_size))
            if api.batch_size < 1:
                raise ValueError("Invalid embedding batch size")
    for name, value in required.items():
        if value is None or not str(value).strip():
            raise ValueError(f"Missing required setting: {name}")
    if cfg.llm.api_mode not in ("chat_completion", "response"):
        raise ValueError("Unknown llm.api_mode")
    url = urlsplit(cfg.llm.api.base_url or "")
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("Set llm.api.base_url or OPENAI_API_BASE explicitly")



def options(debug):
    start, end, auto = (os.getenv(k) or None for k in ("START_DATE", "END_DATE", "AUTO_START_DATE"))
    resume = os.getenv("REPLAY_ONLY") == "1"
    if not (start or end or auto or resume or os.getenv("STATE_KEY")):
        return None
    if debug or not os.getenv("STATE_KEY"):
        raise ValueError("Tracked delivery requires STATE_KEY and debug=false")
    if bool(start) != bool(end):
        raise ValueError("Specify both start_date and end_date")
    return dict(start=start, end=end, auto_start=auto, resume=resume,
                directory=os.getenv("STATE_DIR") or ".delivery")


def configure(cfg):
    env = os.getenv
    if env("DEBUG"):
        cfg.executor.debug = flag(env("DEBUG"), "DEBUG")
    if env("CUSTOM_CONFIG"):
        return
    if env("USE_LLM_API") and not flag(env("USE_LLM_API"), "USE_LLM_API"):
        raise ValueError("v1 requires an OpenAI-compatible endpoint. Local llama.cpp cannot be silently replaced.")
    if env("ARXIV_QUERY"):
        cfg.source.arxiv.category = env("ARXIV_QUERY").split("+")
    if env("SMTP_SERVER"):
        cfg.email.smtp_server = env("SMTP_SERVER")
    if env("SMTP_PORT"):
        cfg.email.smtp_port = int(env("SMTP_PORT"))
    if env("MODEL_NAME"):
        cfg.llm.generation_kwargs.model = env("MODEL_NAME")
    if env("LANGUAGE"):
        cfg.llm.language = env("LANGUAGE")
    if env("MAX_PAPER_NUM"):
        cfg.executor.max_paper_num = int(env("MAX_PAPER_NUM"))
    if env("SEND_EMPTY"):
        cfg.executor.send_empty = flag(env("SEND_EMPTY"), "SEND_EMPTY")
    if env("ZOTERO_IGNORE"):
        patterns = [p.strip() for p in env("ZOTERO_IGNORE").splitlines()
                    if p.strip() and not p.strip().startswith("#")]
        if any(p.startswith("!") for p in patterns):
            raise ValueError("Migrate negated ZOTERO_IGNORE rules to explicit v1 collection filters")
        cfg.zotero.ignore_path = patterns
    if env("DELIVERY_WORKFLOW") == "1":
        if not env("ARXIV_QUERY") or not env("SMTP_SERVER") or not env("SMTP_PORT"):
            raise ValueError("Set CUSTOM_CONFIG or complete legacy arXiv and SMTP settings")
        if not (env("OPENAI_API_BASE") or "").strip():
            raise ValueError("Set OPENAI_API_BASE to the intended LLM service")
        cfg.llm.api.base_url = env("OPENAI_API_BASE")
