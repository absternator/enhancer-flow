"""Package the shared manuscript and verify the ZIP in a clean directory."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import os
import subprocess
import shutil

from manuscript_files import manuscript_files

root = Path(__file__).resolve().parent
source = (root / "main.tex").read_text()
preamble = (root / "preprint.tex").read_text()
body = source.removeprefix("\\input{preamble}\n")
if source == body:
    raise ValueError("Expected the review preamble at the start of main.tex")
files = ["bib/references.bib", *(str(p.relative_to(root)) for p in manuscript_files(root))]

with TemporaryDirectory() as tmp:
    archive = Path(tmp) / "arxiv.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
        out.writestr("main.tex", preamble + body)
        for name in files:
            out.write(root / name, name)
    with ZipFile(archive) as src:
        src.extractall(tmp)
    subprocess.run(
        [os.environ.get("TECTONIC", "tectonic"), "--only-cached", "--keep-logs", "--reruns", "3", "main.tex"],
        cwd=tmp,
        check=True,
    )
    log = (Path(tmp) / "main.log").read_text()
    for issue in ("undefined references", "undefined citations", "Overfull", "multiply defined"):
        if issue in log:
            raise ValueError(issue)
    shutil.copyfile(Path(tmp) / "main.pdf", root / "arxiv.pdf")
    shutil.copyfile(archive, root / archive.name)
