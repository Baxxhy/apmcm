"""Compile both XeLaTeX papers, and optionally package their standalone sources."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
DOCUMENTS = ("paper_en", "paper_zh")
FIGURES = ("q4_decision_figure", "fusion_evidence", "q1_acoustic_figure")
COMPILE_ERRORS = re.compile(
    r"Missing character:|There were undefined (?:references|citations)|"
    r"(?:Reference|Citation) .+? undefined|multiply defined|"
    r"Rerun to get (?:cross-references|outlines) right|Label\(s\) may have changed"
)


def compile_pdf(name, work):
    for iteration in range(4):
        result = subprocess.run(
            ["xelatex", "-no-shell-escape", "-halt-on-error", "-file-line-error",
             "-interaction=nonstopmode", f"-output-directory={work}", f"{name}.tex"],
            cwd=HERE, capture_output=True, text=True, errors="replace",
        )
        if result.returncode:
            raise SystemExit("\n".join(result.stdout.splitlines()[-32:]))
        log = (work / f"{name}.log").read_text(errors="replace")
        problems = [line for line in log.splitlines() if COMPILE_ERRORS.search(line)]
        if iteration > 0 and not problems:
            print(f"{name}.pdf compiled in {iteration + 1} passes")
            return
    raise SystemExit(name + ": " + "\n".join(problems))


def source_bundle():
    target = HERE / "apmcm_bilingual_source.zip"
    files = {name: HERE / name for name in (
        "paper_en.tex", "paper_zh.tex", "apmcm-paper.sty", "tables.tex",
        "references.tex", "build.py", "README.md",
    )}
    for figure in FIGURES:
        local_path = HERE / "figures" / f"{figure}.pdf"
        files[f"figures/{figure}.pdf"] = (local_path if local_path.is_file() else
                                         HERE.parent / "fusion_release" / "results" / local_path.name)
        files[f"figures/{figure}_zh.pdf"] = HERE / "figures" / f"{figure}_zh.pdf"
    with ZipFile(target, "w") as archive:
        for name, source in sorted(files.items()):
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, source.read_bytes())
    print(target.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", action="store_true", help="also create a standalone bilingual source ZIP")
    args = parser.parse_args()
    if not shutil.which("xelatex"):
        parser.exit(1, "XeLaTeX is required. See README.md for the TeX Live packages.\n")
    with tempfile.TemporaryDirectory(prefix="apmcm-xelatex-") as tmp:
        work = Path(tmp)
        for name in DOCUMENTS:
            compile_pdf(name, work)
        for name in DOCUMENTS:
            shutil.copyfile(work / f"{name}.pdf", HERE / f"{name}.pdf")
    if args.bundle:
        source_bundle()


if __name__ == "__main__":
    main()
