"""Compile an isolated copy of Report/ and audit report-local project dependencies."""
import argparse
import json
import re
import shutil
import subprocess
import sys
import hashlib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--output",required=True)
    parser.add_argument("--compiler",default=str(ROOT/".tools/tectonic/bin/tectonic.exe"))
    args=parser.parse_args()
    report=ROOT/"Report"
    original=ROOT/"experiments/research_completion_20261104/report-template-original.zip"
    with zipfile.ZipFile(original) as archive:
        for name in ("cvpr.sty", "ieeenat_fullname.bst"):
            member=next(n for n in archive.namelist() if Path(n).name == name)
            assert archive.read(member) == (report/name).read_bytes(), f"Original CVPR resource changed: {name}"
    seen=set()
    def inspect(file):
        if file in seen: return
        seen.add(file)
        text=file.read_text(encoding="utf-8")
        # Strip comments; the preserved original template examples are not part of the input graph.
        text="\n".join(line.split("%",1)[0] for line in text.splitlines())
        for kind,value in re.findall(r"\\(input|include|bibliography|bibliographystyle|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}",text):
            if value.startswith(("/","\\")) or ".." in Path(value).parts or ":" in value:
                raise ValueError(f"External project dependency in {file}: {value}")
            suffix={"input":".tex","include":".tex","bibliography":".bib","bibliographystyle":".bst","includegraphics":".pdf"}[kind]
            target=report/value
            if not target.suffix: target=target.with_suffix(suffix)
            assert target.is_file(),f"Missing report dependency: {target}"
            if target.suffix == ".tex": inspect(target)
    inspect(report/"main.tex")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    standalone=ROOT/".tools"/f"report-standalone-{stamp}"
    shutil.copytree(report,standalone,ignore=shutil.ignore_patterns("*.aux","*.bbl","*.blg","*.brf","*.log","*.out","main.pdf"))
    command=[str(Path(args.compiler).resolve()),"main.tex","--keep-logs","--keep-intermediates","--untrusted","--only-cached","--makefile-rules","dependencies.mk"]
    result=subprocess.run(command,cwd=standalone,capture_output=True,text=True)
    (standalone/"build-console.log").write_text(result.stdout+result.stderr,encoding="utf-8")
    if result.returncode: raise RuntimeError(f"Standalone build failed: {standalone/'build-console.log'}")
    assert (standalone/"main.pdf").is_file()
    dependencies=(standalone/"dependencies.mk").read_text()
    normalized=dependencies.replace("\\","/").casefold()
    assert report.as_posix().casefold() not in normalized,"Standalone build accessed original Report assets"
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({"status":"passed","entrypoint":"Report/main.tex","local_tex_sources_checked":len(seen),
          "standalone_directory":str(standalone),"standalone_pdf":str(standalone/"main.pdf"),
          "dependency_trace":str(standalone/"dependencies.mk"),"original_report_assets_accessed":False,
          "cvpr_style_and_bibliography_style_unchanged":True,
          "report_pdf_sha256":hashlib.sha256((report/"main.pdf").read_bytes()).hexdigest(),
          "compiler":args.compiler,"note":"Compiler/standard TeX package cache are tools; all project-specific assets were copied with Report/."},indent=2),encoding="utf-8")
    print(f"Standalone CVPR build passed: {standalone/'main.pdf'}")


if __name__ == "__main__": main()
