"""
Label / catalog / decode helpers — the small pure functions shared by every other op.

`label_of` reads the STRUCTURED `meta.label` (never text-parses); `parse_tools` is the
INFERENCE decoder (model free text -> tool names). They are deliberately separate.
"""
from __future__ import annotations

import json
import re

# A tool name written as its own catalog header line: "[verify_email]". Captures the FULL
# name (may contain spaces / hyphens), which is why it is line-anchored, not an inline match.
_CATALOG_HEADER = re.compile(r"(?m)^\[([^\]\n]+)\]\s*$")

# An IDENTIFIER tool name written as an inline "[name]" token anywhere in the text (not just as
# a header line). Distinct from _CATALOG_HEADER: identifiers only, matched mid-line — used by
# the synthetic-multitool gate and by augment's post-rename verification.
_CATALOG_INLINE = re.compile(r"\[([A-Za-z][A-Za-z0-9_]*)\]")


def label_of(rec: dict) -> list[str]:
    """The ground-truth tool list for one record, read from the structured `meta.label`.

    Falls back to parsing the assistant message only for legacy rows with no meta.label.
    Always returns a list ([] for the no-tool case).

    >>> label_of({"meta": {"label": ["verify_email"]}})
    ['verify_email']
    """
    l = (rec.get("meta") or {}).get("label")
    if l is None:
        c = rec["messages"][2]["content"].strip()
        l = json.loads(c) if c.startswith("[") else [c]
    return list(l or [])


def catalog(system: str) -> list[str]:
    """The tool names offered in a system prompt (one ``[name]`` header per line).

    Sorted longest-first (then alphabetically) so downstream regex replacement matches longer
    names before their prefixes. The secondary alphabetical key makes the order fully
    deterministic across processes (a bare `key=len` leaves equal-length names in
    hash-randomized set order). Names may contain spaces/hyphens.
    """
    return sorted(set(_CATALOG_HEADER.findall(system)), key=lambda s: (-len(s), s))


def catalog_headers(system: str) -> set[str]:
    """Raw set of catalog header names (unsorted). Used when only membership matters."""
    return set(_CATALOG_HEADER.findall(system))


def inline_catalog(system: str) -> set[str]:
    """Identifier tool names appearing as an inline ``[name]`` token anywhere (any position).

    Unlike `catalog`/`catalog_headers` (full-line ``[name]`` headers), this matches identifier
    names mid-text — the notion the synthetic-multitool gate and augment's post-rename check use.
    """
    return set(_CATALOG_INLINE.findall(system))


def label_distribution(records: list[dict]) -> dict[str, dict]:
    """Share of records by label size: no-tool / one / two / three / three-or-more.

    Computed from `meta.label`. Returns per bucket ``{"count": int, "pct": float}`` so
    multi-tool balance can be watched at a glance.
    """
    n = len(records)
    sizes = [len(label_of(r)) for r in records]
    buckets = {
        "0": sum(1 for s in sizes if s == 0),
        "1": sum(1 for s in sizes if s == 1),
        "2": sum(1 for s in sizes if s == 2),
        "3": sum(1 for s in sizes if s == 3),
        "3+": sum(1 for s in sizes if s >= 3),
    }
    return {k: {"count": c, "pct": round(c / n, 4) if n else 0.0} for k, c in buckets.items()}


def index_for_join(data_records, gen_rows):
    """Return ``(record_by_key, gen_key_fn)`` for joining prediction/flag rows back to data
    records. Prefers the stable ``src_idx`` when EVERY gen row carries one, else falls back to
    the positional ``idx`` (see §3a of the refactor plan). Keeps old positional-only prediction
    files working unchanged while newer files join by stable corpus id.

    Usage:  by_key, keyfn = index_for_join(data, gen_rows)
            record = by_key[keyfn(g)]     # for a gen/flag row g
    """
    if gen_rows and all(g.get("src_idx") is not None for g in gen_rows):
        return ({r.get("idx", i): r for i, r in enumerate(data_records)},
                lambda g: g["src_idx"])
    return ({i: r for i, r in enumerate(data_records)},
            lambda g: g["idx"])


def parse_tools(text: str) -> list[str]:
    """Decode a model's free-text output into tool names (was tools_from_text).

    Handles ["a","b"], [a, b], ['a','b'], ```json fences, multiline arrays. Takes the first
    [...] group and splits on COMMA so names with spaces/hyphens stay intact. Returns [] for
    no-tool / no bracket group. INFERENCE decoder only — the label path uses label_of.
    """
    t = text.replace("```json", " ").replace("```", " ")
    m = re.search(r"\[([^\[\]]*)\]", t, re.DOTALL)
    if not m:
        return []
    parts = [p.strip(" \"'`\\\t\r\n") for p in m.group(1).split(",")]
    return [p for p in parts if p]


def norm(lst) -> set[str]:
    """Whitespace-stripped set of tool names, for order-insensitive comparison."""
    return set(x.strip() for x in lst)


def common_prefix_len(a, b) -> int:
    """Length of the shared leading prefix of two sequences."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i
