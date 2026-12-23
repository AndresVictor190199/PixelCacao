"""OpenAlex forward citations for three closely related studies. Run from this directory."""

import json
import sys
from pathlib import Path

from search_open import export, normalize, page

roots = {
    "W3080387087": "Ojeda-Martinez 2020",
    "W2769625730": "Sadeghi-Tehran 2017",
    "W2803767135": "Chopin 2018",
}
rows = []
for root, name in roots.items():
    for start, end in [("1900-01-01", "2022-12-31"), ("2023-01-01", "2026-12-11")]:
        q = f"cites:{root},from_publication_date:{start},to_publication_date:{end}"
        count, items, cursor = page("OpenAlex", q, "*")
        print(name, start, count, len(items), flush=True)
        if count != len(items):
            raise RuntimeError("Incomplete response. Split the date window.")
        for item in items:
            r = normalize("OpenAlex", item)
            rows.append(dict(seed=name, query=q, **r))
Path(sys.argv[1]).joinpath("citations.json").write_text(
    json.dumps(rows), encoding="utf8"
)
export(
    Path(__file__).parent / "citing_records.csv",
    [{k: v for k, v in r.items() if k != "abstract"} for r in rows],
)
