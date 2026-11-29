"""Render the English paper offline using Pandoc and a Chromium installation."""
import argparse
from html import escape
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
STYLE="""
@page {size:A4;margin:15mm 16mm; @top-right{content:"Page " counter(page) " of " counter(pages); font:8.5pt sans-serif;color:#43545d;}}
body { font:11pt/1.28 "DejaVu Serif",Georgia,serif; color:#172832; margin:0; }
h1,h2,h3 {font-family:"DejaVu Sans",Arial,sans-serif;color:#15465c;break-after:avoid;}
h1 {font-size:22pt;line-height:1.16;margin:0 0 8mm;}
h2 {font-size:15pt;border-bottom:1px solid #bdcfd5;padding-bottom:3pt;margin:12pt 0 8pt;}
h3 {font-size:11.3pt; margin:10pt 0 4pt;}
p {margin:5pt 0;} table {border-collapse:collapse;margin:8pt auto;width:100%;font:9.2pt/1.35 "DejaVu Sans",Arial,sans-serif;break-inside:avoid;}
th,td {padding:4pt 5pt;border-bottom:1px solid #d1dfe2;} th {background:#e4eff1;color:#194657;}
caption {caption-side:top;text-align:left;font-size:9.3pt;line-height:1.25;color:#29424c;padding:0 0 4pt;break-after:avoid;}
/* Keep each three-number acoustic summary together in the printed appendix. */
#appendix--acoustic-measurements ~ table td {padding-inline:2pt;}
#appendix--acoustic-measurements ~ table td:not(:first-child) {white-space:nowrap;}
thead {display:table-header-group;} tr {break-inside:avoid;}
img {max-width:100%;max-height:98mm;} figure {margin:9pt 0;text-align:center;break-inside:avoid;}
img[src$="fusion_evidence.png"] {width:100%;max-height:118mm;object-fit:contain;}
figcaption {text-align:left;font-size:9pt;color:#384c53;} a {color:#175777;} .newpage{break-before:page;}
code {font:9pt "DejaVu Sans Mono",monospace;} blockquote{border-left:2px solid #0072b2;padding-left:8pt;margin:4pt 0;}
"""


def run(browser=None, team_number=None):
    style = STYLE
    if team_number is not None:
        if not re.fullmatch(r"[A-Za-z0-9-]+", team_number):
            raise ValueError("The team number may contain letters, digits and hyphens.")
        style += ('@page { @top-left { content: "Team ' + team_number
                  + '"; font:8.5pt sans-serif; color:#43545d; } }')
    source=HERE/"Integrated_paper.md"
    html=subprocess.run(["pandoc","--from","gfm+raw_html","--to","html5",str(source)],
                        check=True,stdout=subprocess.PIPE,text=True).stdout
    html=re.sub(r'<p><img ([^>]*?)alt="([^"]+)"([^>]*)/?></p>',
                lambda m: '<figure><img '+m.group(1)+'alt="'+m.group(2)+'"'+m.group(3)+'><figcaption>'+m.group(2)+'</figcaption></figure>', html)
    # Keep each numbered table caption with the data when printing and reading.
    html = re.sub(
        r'<p>((?:<strong>)?Table\s+[A-Z]?\d+[.](?:(?!</p>).)*)</p>\s*(<table\b[^>]*>)',
        r'\2<caption>\1</caption>', html, flags=re.DOTALL)
    if browser is None:
        browser=next((p for n in ["chromium","google-chrome","chromium-browser"] if (p:=shutil.which(n))),None)
    if browser is None:
        candidates=sorted((Path.home()/".cache/ms-playwright").glob("chromium_headless_shell-*/**/chrome-headless-shell"))
        browser=candidates[-1] if candidates else None
    if not browser:
        raise SystemExit("Specify --browser with the path to a local Chromium executable.")
    with tempfile.TemporaryDirectory() as tmp:
        paper=Path(tmp)/"paper.html"
        paper.write_text('<!doctype html><meta charset="utf-8"><title>African penguin communication</title><base href="'+
                         escape(HERE.as_uri()+"/",quote=True)+'"><style>'+style+'</style>'+html)
        cmd=[str(browser),"--headless","--disable-gpu","--disable-background-networking","--no-pdf-header-footer",
             "--allow-file-access-from-files",f"--user-data-dir={tmp}/profile",
             f"--print-to-pdf={HERE/'Integrated_paper.pdf'}",paper.as_uri()]
        import os
        if hasattr(os,"geteuid") and os.geteuid()==0:
            cmd.insert(1,"--no-sandbox")
        subprocess.run(cmd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--team-number", help="Print the registered team number in the page header.")
    args = parser.parse_args()
    run(args.browser, args.team_number)
