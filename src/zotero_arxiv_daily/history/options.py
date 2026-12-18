"""Compatibility for existing fork settings. Never print credentials or config."""
import os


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
        cfg.executor.debug = env("DEBUG").lower() in ("1", "true")
    if env("CUSTOM_CONFIG"):
        return
    if env("USE_LLM_API", "").lower() in ("0", "false"):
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
        cfg.executor.send_empty = env("SEND_EMPTY").lower() in ("1", "true")
    if env("ZOTERO_IGNORE"):
        patterns = [p.strip() for p in env("ZOTERO_IGNORE").splitlines()
                    if p.strip() and not p.strip().startswith("#")]
        if any(p.startswith("!") for p in patterns):
            raise ValueError("Migrate negated ZOTERO_IGNORE rules to explicit v1 collection filters")
        cfg.zotero.ignore_path = patterns
    if env("DELIVERY_WORKFLOW") == "1":
        if not env("ARXIV_QUERY") or not env("SMTP_SERVER") or not env("SMTP_PORT"):
            raise ValueError("Set CUSTOM_CONFIG or complete legacy arXiv and SMTP settings")
        cfg.llm.api.base_url = env("OPENAI_API_BASE") or "https://api.openai.com/v1"
