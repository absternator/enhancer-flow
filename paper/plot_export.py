"""Keep plot lettering as vector paths, avoiding Type 3 figure fonts."""

from unittest.mock import patch


def save_plot(fig, path, **kwargs):
    from matplotlib.backend_bases import RendererBase
    from matplotlib.backends.backend_pdf import RendererPdf

    with patch.object(RendererPdf, "draw_text", RendererBase.draw_text):
        fig.savefig(path, **kwargs)
