"""Repeat the open searches. Run with Python 3.11+ and requests. No proprietary records."""

import csv
import json
import re
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
DATE = "2026-12-11"
PLANT = (
    "(leaf OR leaves OR foliar OR canopy OR plant OR crop OR vegetation OR turfgrass)"
)
SCORE = '("disease severity" OR "symptom severity" OR "lesion area" OR "diseased area" OR "infected area" OR senescence OR chlorosis OR necrosis OR "green fraction" OR "green cover")'
IMAGE = '(RGB OR "image analysis" OR "digital image" OR "digital photography" OR segmentation OR "computer vision")'
LIGHT = '(illumination OR lighting OR "white balance" OR "color correction" OR "colour correction" OR "color calibration" OR "colour calibration" OR "color constancy" OR "colour constancy" OR "exposure settings" OR "color drift" OR "colour drift")'
ROBUST = '("minimum detectable change" OR "smallest detectable change" OR "minimal detectable change" OR "measurement uncertainty" OR "measurement error" OR "repeatability coefficient" OR "test-retest" OR "color perturbation" OR "colour perturbation")'
QUERIES = {
    "H1": [
        "(leaf OR leaves OR plant OR rosette OR rosettes OR Arabidopsis OR foliar OR canopy)",
        "(damage OR herbivory OR severity OR chlorosis OR necrosis OR senescence)",
        '(segmentation OR "image analysis" OR "image processing" OR "damaged area" OR "damage quantification" OR "automatic methods" OR "automatic method" OR "image acquisition")',
        '(lighting OR "illumination conditions" OR "white balance" OR "lighting conditions" OR "brightness and contrast" OR "illumination changes")',
    ],
    "H2": [
        "(leaf OR leaves OR plant OR rosette OR rosettes OR Arabidopsis OR foliar OR canopy)",
        "(damage OR herbivory OR severity OR chlorosis OR necrosis OR senescence)",
        '(segmentation OR "image analysis" OR "image processing" OR "damaged area" OR "damage quantification" OR "automatic methods" OR "automatic method" OR "image acquisition")',
        '(lighting OR "illumination conditions" OR "white balance" OR "lighting conditions" OR "brightness and contrast" OR "illumination changes")',
    ],
    "H3": [
        "(leaf OR leaves OR plant OR rosette OR rosettes OR Arabidopsis OR foliar OR canopy)",
        "(damage OR herbivory OR severity OR chlorosis OR necrosis OR senescence)",
        '(segmentation OR "image analysis" OR "image processing" OR "damaged area" OR "damage quantification" OR "automatic methods" OR "automatic method" OR "image acquisition")',
        '(lighting OR "illumination conditions" OR "white balance" OR "lighting conditions" OR "brightness and contrast" OR "illumination changes")',
    ],
    "I": [
        PLANT,
        '("leaf damage" OR "disease severity" OR "diseased area" OR "lesion area" OR "senescent fraction" OR "yellow pixels" OR "severity estimation")',
        "(RGB OR segmentation OR imaging OR images)",
        '("color jitter" OR "colour jitter" OR "lighting variations" OR "illumination variation" OR "illumination changes" OR "image perturbations" OR "color shift" OR "colour shift" OR "color variation" OR "color normalization" OR "colour normalisation" OR "color chart" OR "colour chart" OR ColorChecker OR "gray card" OR "grey card")',
    ],
    "A1": [PLANT, SCORE, IMAGE, LIGHT],
    "A2": [PLANT, SCORE, IMAGE, LIGHT],
    "E": [
        PLANT,
        '("canopy cover" OR "vegetation fraction" OR "fractional vegetation cover" OR "senescent vegetation")',
        IMAGE,
        "(illumination OR lighting OR brightness)",
    ],
    "F": [
        PLANT,
        '("disease severity" OR "lesion area" OR "disease quantification" OR "severity estimation" OR "diseased leaf area" OR "symptom quantification")',
        "(RGB OR digital OR segmentation OR imaging OR images)",
        '(brightness OR "light conditions" OR "light intensity" OR "color variability" OR "colour variability" OR "camera settings" OR "color variation" OR "colour variation" OR "color augmentation" OR "colour augmentation")',
    ],
    "G": [
        PLANT,
        "(senescence OR senescent OR chlorotic OR necrotic OR yellowing)",
        '(RGB OR "image analysis" OR segmentation)',
        '("color distortion" OR "colour distortion" OR "light conditions" OR "color standardization" OR "colour standardisation" OR "camera settings" OR "color variation" OR "colour variation" OR "color constancy" OR "colour constancy")',
    ],
    "B": [PLANT, SCORE, IMAGE, ROBUST],
    "C": [
        "(cacao OR cocoa OR Theobroma)",
        IMAGE,
        '(senescence OR chlorosis OR necrosis OR "disease severity" OR "lesion area")',
    ],
    "D": [
        PLANT,
        '(phenotyping OR "canopy cover" OR "vegetation fraction" OR "vegetation cover")',
        IMAGE,
        '("white balance" OR "color correction" OR "colour correction" OR "color calibration" OR "colour calibration" OR "exposure settings")',
    ],
}


def query(db, groups, key):
    start = "2025-01-01" if key in ("A2", "H2") else "1800-01-01"
    end = "2024-12-31" if key in ("A1", "H1") else DATE
    if key == "H2":
        end = "2025-12-31"
    if key == "H3":
        start = "2026-01-01"
    if db == "Europe PMC":
        return (
            " AND ".join("TITLE_ABS:" + g for g in groups)
            + f" AND FIRST_PDATE:[{start} TO {end}]"
        )
    return (
        "title_and_abstract.search:"
        + " AND ".join(groups)
        + ",to_publication_date:"
        + end
        + (",from_publication_date:" + start if start != "1800-01-01" else "")
    )


def page(db, q, cursor):
    if db == "Europe PMC":
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        params = {
            "query": q,
            "format": "json",
            "resultType": "core",
            "pageSize": 200,
            "cursorMark": cursor,
        }
    else:
        url = "https://api.openalex.org/works"
        params = {
            "filter": q,
            "select": "id,title,doi,publication_year,abstract_inverted_index",
            "cursor": cursor,
            "per_page": 100,
        }
    for i in range(3):
        resp = requests.get(url, params=params, timeout=65)
        if resp.status_code not in (429, 502, 503, 504):
            break
        time.sleep(3 + 5 * i)
    if not resp.ok:
        raise RuntimeError(f"{resp.status_code} {resp.text[:250]}")
    data = resp.json()
    if db == "Europe PMC":
        return (
            data["hitCount"],
            data["resultList"]["result"],
            data.get("nextCursorMark"),
        )
    return data["meta"]["count"], data["results"], data["meta"].get("next_cursor")


def normalize(db, item):
    if db == "Europe PMC":
        uid = item["source"] + ":" + item["id"]
        year = item.get("pubYear", "")
        abstract = re.sub("<[^>]+>", " ", item.get("abstractText") or "")
    else:
        uid = item["id"]
        year = item["publication_year"]
        abstract = " ".join(
            w
            for _, w in sorted(
                (i, w)
                for w, ii in (item.get("abstract_inverted_index") or {}).items()
                for i in ii
            )
        )
    doi = (item.get("doi") or "").lower().removeprefix("https://doi.org/")
    return {
        "source": db,
        "uid": uid,
        "year": year,
        "doi": doi,
        "title": item.get("title") or "",
        "abstract": abstract,
    }


def export(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run(cache):
    rows, logs = [], []
    cache.mkdir(exist_ok=True, parents=True)
    for db in ("Europe PMC", "OpenAlex"):
        for key, groups in QUERIES.items():
            q = query(db, groups, key)
            file = cache / (db.replace(" ", "") + key + ".json")
            result = []
            total = ""
            try:
                if file.exists():
                    stored = json.loads(file.read_text(encoding="utf8"))
                    if stored["q"] == q:
                        result, total = stored["items"], stored["total"]
                cursor = "*"
                while (
                    cursor
                    and (total == "" or len(result) < total)
                    and len(result) < 1000
                ):
                    total, items, cursor = page(db, q, cursor)
                    if not items:
                        break
                    result.extend(normalize(db, item) for item in items)
                    time.sleep(0.25)
                status = "complete" if len(result) == total else "partial"
                if status == "complete":
                    file.write_text(
                        json.dumps({"q": q, "items": result, "total": total}),
                        encoding="utf8",
                    )
            except (ValueError, KeyError, RuntimeError, OSError) as e:
                status = "partial" if result else "failed"
                print(str(e)[:270], flush=True)
            print(db, key, total, len(result), status, flush=True)
            logs.append(
                {
                    "database": db,
                    "search": key,
                    "hits": total,
                    "retrieved": len(result),
                    "status": status,
                    "query": q,
                }
            )
            for r in result:
                rows.append(
                    dict(
                        search=key,
                        **{k: v for k, v in r.items() if k != "abstract"},
                        has_abstract=bool(r["abstract"]),
                    )
                )
            export(HERE / "open_search_log.csv", logs)
            export(HERE / "open_hits.csv", rows)

    if any(log["status"] != "complete" for log in logs):
        raise SystemExit(
            "Incomplete retrieval. Inspect open_search_log.csv before screening."
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cache",
        type=Path,
        help="local directory for abstract screening, outside the manuscript",
    )
    run(ap.parse_args().cache)
