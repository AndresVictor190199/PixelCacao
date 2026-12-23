"""Deduplicate the open search cache. The text flag only prioritizes records."""

import collections
import html
import json
import re
import sys
from pathlib import Path

import search_open as s

d = Path(__file__).resolve().parent


def norm(t):
    return re.sub(r"[^\w]", "", re.sub("<[^>]+>", "", html.unescape(t)).casefold())


files = Path(sys.argv[1])
rows = []
for db in ["Europe PMC", "OpenAlex"]:
    for k, g in s.QUERIES.items():
        store = json.loads(
            (files / (db.replace(" ", "") + k + ".json")).read_text(encoding="utf8")
        )
        assert s.query(db, g, k) == store["q"]
        rows.extend(dict(r, search=k) for r in store["items"])
print("n", len(rows), collections.Counter(x["source"] for x in rows))
titles = collections.defaultdict(set)
for r in rows:
    if r["doi"]:
        titles[norm(r["title"])].add(r["doi"])
groups = collections.defaultdict(list)
for r in rows:
    t = norm(r["title"])
    linked = titles[t]
    groups[
        r["doi"] or (next(iter(linked)) if len(linked) == 1 else t or r["uid"])
    ].append(r)
out = []
for i, (k, rr) in enumerate(groups.items(), 1):
    r = max(rr, key=lambda row: len(row["abstract"]))
    text = html.unescape(r["title"] + " " + r["abstract"])
    both = r"(?i)(damage|lesion|disease|herbiv|severity|senescen|symptom|chloros|necros|foliar|ground cover|vegetation cover|canopy cover)"
    focus = r"(?i)(light(?:ing)? (?:condition|variation)|light intensity|illumination (?:variation|chang|inconsistenc|correction|condition)|brightness|perturbation|colou?r (?:jitter|correction|distortion|shift|drift|variation)|white balance|shadow|exposure settings|measurement error|uncertainty|repeatability)"
    flag = bool(re.search(both, text) and re.search(focus, text))
    out.append(
        {
            "id": i,
            "doi": next((x["doi"] for x in rr if x["doi"]), ""),
            "title": html.unescape(r["title"]),
            "year": r["year"],
            "sources": " | ".join(sorted({x["source"] for x in rr})),
            "queries": " | ".join(sorted({x["search"] for x in rr})),
            "record_ids": " | ".join(sorted({x["uid"] for x in rr})),
            "abstract_available": bool(r["abstract"]),
            "text_flag": flag,
        }
    )
print(
    "unique",
    len(out),
    "both db",
    sum(" | " in r["sources"] for r in out),
    "abstract",
    sum(r["abstract_available"] for r in out),
    "flag",
    sum(r["text_flag"] for r in out),
)
s.export(d / "open_records.csv", out)
