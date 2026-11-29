"""Build numbered bilingual copies and an unsigned control sheet in a local directory."""
import argparse
from io import BytesIO
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import fitz
from docx import Document
import build

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def source_archive():
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        names = subprocess.check_output(["git","ls-files","-z"], cwd=ROOT).decode().split("\0")
        for name in names:
            path = Path(name)
            if path.suffix in {".stan",".py",".R"} and "data" not in path.parts:
                archive.write(ROOT / path, name)
        archive.write(ROOT/"final_report/requirements.txt","final_report/requirements.txt")
    return buffer.getvalue()


def numbered_papers(team, dest, work):
    code = source_archive()
    with ZipFile(HERE/"apmcm_bilingual_source.zip") as z:
        z.extractall(work)
    build.HERE = work
    for lang in ("en","zh"):
        tex = work/f"paper_{lang}.tex"
        text = tex.read_text().replace(r"\usepackage{apmcm-paper}",r"\def\TeamNumber{C"+team+r"}\usepackage{apmcm-paper}")
        title = (f"2026 APMCM Summary Sheet" if lang=="en" else "2026 APMCM 中文摘要")
        title += r"\\ Team Number: " + team + r"\qquad Problem Chosen: C"
        text = re.sub(r"2026 APMCM \\enspace (?:Problem C \\enspace Research paper|C 题 \\enspace 中文研究稿)",lambda _:title,text)
        tex.write_text(text)
        chapter = work/f"sections/discussion_{lang}.tex"
        chapter.write_text(re.sub(r"\\href\{https://github.com/Baxxhy/apmcm/[^}]+\}\{[^}]+\}",
            "The complete project source is embedded in this PDF as analysis-source.zip." if lang=="en" else "完整项目代码见本 PDF 内嵌附件 analysis-source.zip。",chapter.read_text()))
        build.compile_pdf("paper_"+lang,work)
        target=dest/(f"C{team}.pdf" if lang=="en" else f"C{team}_中文研读.pdf")
        with fitz.open(work/f"paper_{lang}.pdf") as doc:
            assert len(doc)==25 and all("C"+team in page.get_text() for page in doc)
            assert team in doc[0].get_text() and "Problem Chosen: C" in doc[0].get_text()
            doc.embfile_add("analysis-source.zip",code,desc="Complete project source code")
            doc.save(target,deflate=True)
        with fitz.open(target) as doc:
            assert doc.embfile_get("analysis-source.zip")==code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("team")
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    if not re.fullmatch(r"apmcm26\d+",args.team):
        parser.error("Supply a registered 2026 APMCM team number.")
    dest=args.destination.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        numbered_papers(args.team,dest,work)
    sheet=Document(next((ROOT/"赛题与提交模板").glob("*Control Sheet.docx")))
    for paragraph in sheet.paragraphs:
        if "apmcm263XXXXX" in paragraph.text:
            start=next(i for i,run in enumerate(paragraph.runs) if "apmcm" in run.text)
            for run in paragraph.runs[start:]:
                run.text=""
            paragraph.runs[start].text=args.team
        if "Problem chosen is" in paragraph.text:
            paragraph.runs[-1].text="       C"
    assert any(args.team in p.text for p in sheet.paragraphs)
    sheet.save(dest/f"C{args.team}cns_unsigned.docx")


if __name__=="__main__":
    main()
