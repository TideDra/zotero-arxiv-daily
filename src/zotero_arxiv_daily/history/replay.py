"""Manual and scheduled delivery use the same per-day receipts."""
from datetime import UTC, date, datetime
import re

from .archive_query import DAY, canonical, categories
from .delivery_state import digest


# Today plus the seven most recent completed UTC days are still mutable.
HOLD_DAYS = 7


def stable_through(today):
    return today - (HOLD_DAYS + 1) * DAY


def parse_day(value):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("Expected YYYY-MM-DD")
    parsed = date.fromisoformat(value)
    if parsed < date(1991, 1, 1):
        raise ValueError("Date precedes the arXiv archive")
    return parsed


def interval(state, today, start, end, auto_start):
    if start or end:
        if not (start and end):
            raise ValueError("Specify both start_date and end_date")
        first, last = parse_day(start), parse_day(end)
        if first > last or last >= today:
            raise ValueError("Choose an ordered range of completed UTC days")
        return first, last
    if not (auto_start or state["start"]):
        raise ValueError("First automatic run needs AUTO_START_DATE")
    if state["start"] and auto_start and auto_start != state["start"]:
        raise ValueError("Automatic start already recorded. Use a manual range for older dates.")
    first = parse_day(state["start"] or auto_start)
    if first >= today:
        raise ValueError("AUTO_START_DATE must precede today (UTC)")
    state["start"] = first.isoformat()
    return first, stable_through(today)


def load_scope(store, query, receiver, limit):
    if not receiver or (limit != -1 and limit < 1):
        raise ValueError("Require a receiver and positive MAX_PAPER_NUM or -1")
    cats = categories(query)
    state = store.read()
    scope = digest(store.key, "scope:" + receiver + "|" + "+".join(cats))
    if "scope" not in state and (state["days"] or state.get("rss") or state.get("rss_omitted")):
        raise ValueError("Existing ledger has no delivery scope")
    if state.setdefault("scope", scope) != scope:
        raise ValueError("Ledger belongs to another receiver or category set")
    sent = {pid for receipt in state["days"].values() for pid in receipt["ids"]}
    sent.update(state.get("rss", []))
    screened = {pid for receipt in state["days"].values() for pid in receipt.get("omitted", [])}
    screened.update(state.get("rss_omitted", []))
    return state, cats, sent, screened


def daily_id(value):
    if re.fullmatch(r"external:[a-f0-9]{64}", value):
        return value
    return canonical(value)


def top_k(pending, rank, limit):
    ranked = rank(pending)
    ranked_ids = [daily_id(p.arxiv_id) for p in ranked]
    if len(ranked_ids) != len(pending) or set(ranked_ids) != set(pending):
        raise ValueError("Ranking omitted or duplicated papers")
    chosen = ranked if limit == -1 else ranked[:limit]
    return chosen, ranked_ids[:len(chosen)], ranked_ids[len(chosen):]


def daily(store, query, receiver, limit, fetch, rank, deliver, send_empty=False, today=None):
    """Save only an RSS delivery receipt. An announcement cannot close a submission day."""
    state, _, sent, screened = load_scope(store, query, receiver, limit)
    ids = list(dict.fromkeys(daily_id(pid) for pid in fetch(query)))
    if not ids:
        label = (today or datetime.now(UTC).date()).isoformat()
        if send_empty and state.get("empty_notice") != label:
            deliver(None, [])
            state["empty_notice"] = label
            store.save(state)
        return
    batch = digest(store.key, "rss:" + ",".join(sorted(ids)))
    if batch == state.get("last_batch"):
        return
    excluded = sent | screened
    pending = [pid for pid in ids if digest(store.key, pid) not in excluded]
    if not pending:
        return
    chosen, selected, tail = top_k(pending, rank, limit)
    deliver(None, chosen)
    state.setdefault("rss", []).extend(digest(store.key, pid) for pid in selected)
    if tail:
        state.setdefault("rss_omitted", []).extend(digest(store.key, pid) for pid in tail)
    state["last_batch"] = batch
    store.save(state)


def replay(store, today, query, receiver, limit, search, rank, deliver,
           start=None, end=None, auto_start=None):
    state, cats, sent, screened = load_scope(store, query, receiver, limit)
    day, last = interval(state, today, start, end, auto_start)
    days = state["days"]
    cutoff = stable_through(today)
    print(f"UTC submission dates {day} through {last}, stable through {cutoff}")
    while day <= last:
        label = day.isoformat()
        previous = days.get(label)
        # Never derive the cursor from max(days). Manual ranges can leave gaps.
        if previous and previous["status"] != "provisional" and not start:
            day += DAY
            continue
        ids = list(dict.fromkeys(canonical(pid) for pid in search(day, cats)))
        fingerprints = {pid: digest(store.key, pid) for pid in ids}
        old = previous["ids"] if previous else []
        omitted = set(previous.get("omitted", [])) if previous else set()
        if not set(old).issubset(fingerprints.values()):
            raise ValueError(f"{label} missing previously delivered papers, check archive")
        # Manual replay can reconsider RSS exclusions. Automatic catch-up must
        # not send a second top-K from the same successfully screened cohort.
        pending = [pid for pid, fp in fingerprints.items()
                   if fp not in sent and fp not in omitted and (start or fp not in screened)]
        selected = []
        if pending:
            chosen, picked, tail = top_k(pending, rank, limit)
            selected = [fingerprints[pid] for pid in picked]
            omitted.update(fingerprints[pid] for pid in tail)
            deliver(day, chosen)  # Raises on rendering, login or delivery failure.
        elif day > cutoff:
            print(f"{label} still mutable, no new delivery, left open")
            day += DAY
            continue

        if day > cutoff:
            status = "provisional"
        elif old or selected:
            status = "sent"
        else:
            status = "empty"
            if ids:
                status = "covered" if all(fp in sent for fp in fingerprints.values()) else "screened"
        receipt = {"status": status, "ids": old + selected}
        if omitted:
            receipt["omitted"] = sorted(omitted)
        if previous != receipt:
            days[label] = receipt
            store.save(state)
            sent.update(selected)
            screened.update(omitted)
        print(f"{label} {status}, {len(selected)} sent", flush=True)
        day += DAY
