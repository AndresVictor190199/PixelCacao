"""Build the guide and the three private, overlay-free rating packages."""
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

from build_pdfs import HERE, paths, print_pdf, render

GRID = paths.CLASSIFIER_GRID
ROOT = paths.CLASSIFIER


def package(name, guide):
    destination = HERE / f"PixelCacao_{name}.zip"
    temp = destination.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=2) as archive:
        archive.writestr("annotator.txt", name + "\n")
        archive.writestr("requirements.txt", "numpy==2.4.6\nopencv-python==5.0.0.93\nPySide6==6.12.0\n")
        archive.write(HERE / "rate.py", "rate.py")
        archive.write(guide, guide.name)
        sheets = sorted((GRID / "atlas").glob("atlas_*.jpg"))
        if len(sheets) != 8:
            raise ValueError("Generate all eight atlas sheets first")
        for path in [ROOT / "grid_point_labeler.py", GRID / "criteria.md", *sheets]:
            archive.write(path, path.relative_to(ROOT))
        for group, count, n_points in (("calibration", 2, 60), ("heldout", 6, 150)):
            folder = GRID / "pointsets" / group
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            images = []
            for item in manifest["images"]:
                photo = ROOT / item["photo"]
                points = folder / (item["stem"] + ".csv")
                for path, field in ((photo, "photo_sha256"), (points, "pointset_sha256")):
                    data = path.read_bytes()
                    if field == "pointset_sha256":
                        data = data.replace(b"\r\n", b"\n")
                    if hashlib.sha256(data).hexdigest() != item[field]:
                        raise ValueError(f"Unexpected content in {path}")
                    archive.writestr(path.relative_to(ROOT).as_posix(), data)
                if item["n_points"] != n_points:
                    raise ValueError(f"Incorrect point count for {photo.name}")
                blind = {k: item[k] for k in ("stem", "photo", "photo_sha256", "pointset_sha256", "n_points")}
                if group == "calibration":
                    mask = ROOT / item["reference_mask"]
                    archive.write(mask, mask.relative_to(ROOT))
                    blind["reference_mask"] = item["reference_mask"]
                images.append(blind)
            if len(images) != count:
                raise ValueError(f"Expected {count} images in {group}")
            filename = (folder / "manifest.json").relative_to(ROOT).as_posix()
            archive.writestr(filename, json.dumps(dict(set=group, images=images), indent=2))
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive checksum failure")
    temp.replace(destination)
    print(destination)


if __name__ == "__main__":
    guide = HERE / "annotator_guide.pdf"
    html = render("annotator_guide", {"ATLAS": (GRID / "atlas").as_uri()})
    print_pdf(html, guide)
    for annotator in ("Victor", "Gissel", "Sebastian"):
        package(annotator, guide)
