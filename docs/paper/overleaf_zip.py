"""Pack the built manuscript for Overleaf: the .tex, the bibliography, the class files and the figures it uses.

    py docs/paper/overleaf_zip.py        ->  docs/paper/PixelCacao_overleaf.zip

Run build_manuscript.py first. The ZIP holds the filled manuscript.tex, not the template, so
edits made in Overleaf have to be carried back to manuscript.template.tex before the next build.
"""
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
MS, OUT = HERE / "manuscript", HERE / "PixelCacao_overleaf.zip"

tex = (MS / "manuscript.tex").read_text(encoding="utf-8")
if "@@" in tex:
    raise SystemExit("[!] manuscript.tex has unfilled values: run build_manuscript.py")
files = ["manuscript.tex", "references.bib", "sn-jnl.cls", "sn-vancouver-num.bst",
         *sorted(set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)))]
with ZipFile(OUT, "w", ZIP_DEFLATED) as archive:
    first, rest = tex.split("\n", 1)
    if "do not edit" not in first:
        raise SystemExit("[!] The first line of manuscript.tex changed: check this script")
    archive.writestr("manuscript.tex", "%% Shared copy for editing. Figures and values come from the scripts of the project.\n" + rest)
    for name in files[1:]:
        archive.write(MS / name, name)
print(f"[OK] {OUT} ({len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB)")
