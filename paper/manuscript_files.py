"""Shared LaTeX inputs for anonymous and named builds."""


def manuscript_files(root):
    # The spin-chain study and the superseded bounds table are separate from the paper.
    excluded = {
        "sections/coupling.tex",
        "appendix/spin.tex",
        "figures/spin_lags.pdf",
        "generated/spin.tex",
        "generated/bounds.tex",
    }
    for pattern in ("*.sty", "*.bst", "sections/*.tex", "appendix/*.tex", "figures/*.pdf", "generated/*.tex"):
        for path in sorted(root.glob(pattern)):
            if path.relative_to(root).as_posix() not in excluded:
                yield path
