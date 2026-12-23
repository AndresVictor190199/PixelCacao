"""Private launcher included in each annotator ZIP alongside the point labeller."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import grid_point_labeler as tool

ROOT = Path(tool.HERE)
NAME = (ROOT / "annotator.txt").read_text(encoding="utf-8").strip()
tool.check_name("annotator", NAME)


def records(group, session="main"):
    folder = tool.annotation_dir(group, session, NAME)
    for image in tool.load_manifest(group)["images"]:
        point_file = Path(tool.pointset_dir(group)) / (image["stem"] + ".csv")
        if tool.sha256_file(point_file) != image["pointset_sha256"]:
            raise SystemExit(f"Changed point file: {point_file.name}")
        yield tool.ImageRecord(folder, image, group, session, NAME)


def complete(group, session="main"):
    items = list(records(group, session))
    for record in items:
        if not record.submitted or record.n_labelled() != len(record.points):
            raise SystemExit(f"Finish {group} ({session}) before continuing.")
    return items


def export_answers(items, suffix):
    output = ROOT / f"answers_{NAME}_{suffix}.zip"
    tmp = output.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for record in items:
            for filename in (record.csv_path, record.json_path):
                archive.write(filename, Path(filename).relative_to(ROOT))
    tmp.replace(output)
    print(f"Return this file privately: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ["practice", "feedback", "main", "status", "export"]
    if NAME == "Victor":
        choices.append("repeat")
    parser.add_argument("stage", choices=choices)
    stage = parser.parse_args().stage
    if stage == "status":
        return tool.main(["status"])
    if stage == "practice":
        list(records("calibration"))
        return tool.main(["annotate", "--annotator", NAME, "--set", "calibration"])
    practice = complete("calibration")
    if stage == "feedback":
        return tool.main(["calibrate", "--annotator", NAME])
    if stage == "main":
        list(records("heldout"))
        return tool.main(["annotate", "--annotator", NAME, "--set", "heldout"])
    main_records = complete("heldout")
    if stage == "repeat":
        last = max(datetime.fromisoformat(r.meta["submitted_utc"]) for r in main_records)
        if datetime.now(timezone.utc) < last + timedelta(days=7):
            raise SystemExit(f"Repeat opens on {(last + timedelta(days=7)).astimezone()}.")
        return tool.main(["annotate", "--annotator", NAME, "--set", "heldout", "--session", "repeat"])
    repeat_folder = Path(tool.annotation_dir("heldout", "repeat", NAME))
    if NAME == "Victor" and any(repeat_folder.glob("*.json")):
        export_answers(complete("heldout", "repeat"), "repeat")
    else:
        export_answers(practice + main_records, "main")


if __name__ == "__main__":
    raise SystemExit(main())
