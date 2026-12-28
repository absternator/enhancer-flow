"""Build and test the anonymous Overleaf project, then bundle replication files."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from manuscript_files import manuscript_files

paper = Path(__file__).resolve().parent
repo = paper.parent
files = [paper / name for name in ("main.tex", "preamble.tex", "bib/references.bib")]
files.extend(manuscript_files(paper))


def pack(destination, paths, root):
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root))
    with ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP verification failed")


with TemporaryDirectory() as tmp:
    work = Path(tmp)
    project = work / "icml2027-overleaf.zip"
    pack(project, files, paper)
    with ZipFile(project) as archive:
        archive.extractall(work)
    subprocess.run(
        [os.environ.get("TECTONIC", "tectonic"), "--only-cached", "--keep-logs", "--reruns", "3", "main.tex"],
        check=True,
        cwd=work,
    )
    log = (work / "main.log").read_text()
    for error in ("Overfull", "undefined", "multiply defined", "Missing character"):
        if error in log:
            raise ValueError(error)
    for path in (project, work / "main.pdf", work / "main.log"):
        shutil.copyfile(path, paper / path.name)
    extra = [
        paper / name
        for name in (
            "README.md",
            "main.pdf",
            "bib/verification.md",
            "build_checks.py",
            "build_results.py",
            "build_review.py",
            "manuscript_files.py",
            "correspondence.py",
            "figure_samples.py",
            "generated/figure_samples.npz",
            "test_correspondence.py",
            "digits_protocol.md",
            "fashion.py",
            "image_run.py",
            "image_unet.py",
            "image_extension.md",
            "collect_image_runs.py",
            "budget_analysis.py",
            "budget_selection.py",
            "plot_export.py",
            "svhn_run.py",
            "svhn_protocol.md",
            "svhn_analysis.py",
            "test_svhn.py",
            "generated/svhn_test.npz",
            "generated/budget_requests.npz",
            "fashion_protocol.md",
            "image_scores.py",
            "test_image_scores.py",
            "generated/digit_scores.npz",
            "generated/fashion_scores.npz",
            "audit.py",
            "test_audit.py",
            "generated/paired_scores.npz",
        )
    ]
    extra.extend(sorted(paper.glob("generated/*.csv")))
    extra.extend(sorted(paper.glob("figures/*.png")))
    extra.extend(
        repo / name
        for name in (
            "enhancer_flow/__init__.py",
            "enhancer_flow/eval/__init__.py",
            "enhancer_flow/eval/coordinate_bounds.py",
            "tests/eval/test_coordinate_bounds.py",
        )
    )
    source = work / "icml2027-source.zip"
    pack(source, files + extra, repo)
    shutil.copyfile(source, paper / source.name)
