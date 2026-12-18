"""Overlay de las cajas detectadas sobre el PDF renderizado.

Es la evidencia visual de la sustentación: cada monto se colorea según la
columna detectada, los renglones se numeran al margen, el ruido de ``$`` se
marca en rojo y lo que quedó fuera de la tabla, en gris.

Requiere el extra ``[viz]`` (``pypdfium2`` y ``matplotlib``).
"""

from __future__ import annotations

import logging
from pathlib import Path

from hocr_tables.layout import Layout
from hocr_tables.parser import Page
from hocr_tables.tokens import CURRENCY_NOISE, NOTE, NUM, YEAR

logger = logging.getLogger(__name__)

_COLUMN_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf")


def render_overlay(
    pdf_path: str | Path, layout: Layout, page: Page, output_path: str | Path
) -> Path:
    """Dibuja las cajas del layout sobre la primera página del PDF.

    Args:
        pdf_path: PDF de referencia del estado financiero.
        layout: Resultado de :func:`hocr_tables.layout.analyze_layout`.
        page: Dimensiones de la página según el hOCR (las cajas se escalan).
        output_path: Ruta del PNG de salida.

    Returns:
        La ruta del PNG escrito.
    """
    # Import perezoso: el motor no depende de estas librerías.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(pdf_path))
    pdf_page = document[0]
    width_points, _ = pdf_page.get_size()
    image = pdf_page.render(scale=page.width / width_points).to_pil()
    scale_x = image.width / page.width
    scale_y = image.height / page.height

    figure_width = 12 if page.is_landscape else 9
    figure, axes = plt.subplots(
        figsize=(figure_width, figure_width * image.height / image.width), dpi=150
    )
    axes.imshow(image)
    axes.set_axis_off()

    def draw(token: tuple, color: str, line_width: float = 1.2, fill: bool = False) -> None:
        """Dibuja la caja de un token, escalada al tamaño de la imagen."""
        axes.add_patch(
            patches.Rectangle(
                (token.x0 * scale_x, token.y0 * scale_y),
                (token.x1 - token.x0) * scale_x,
                (token.y1 - token.y0) * scale_y,
                linewidth=line_width,
                edgecolor=color,
                facecolor=color if fill else "none",
                alpha=0.35 if fill else 0.9,
            )
        )

    for token in layout.discarded.itertuples():
        draw(token, "#9e9e9e", line_width=0.6)

    for token in layout.tokens.itertuples():
        if token.categoria == NUM and token.column >= 0:
            color = _COLUMN_COLORS[(token.panel * 3 + token.column) % len(_COLUMN_COLORS)]
            draw(token, color, fill=True)
        elif token.categoria == CURRENCY_NOISE:
            draw(token, "#d62728", line_width=1.5)
        elif token.categoria in (YEAR, NOTE):
            draw(token, "#e377c2", line_width=1.5)
        else:
            draw(token, "#4d4d4d", line_width=0.5)

    for row, row_tokens in layout.tokens.groupby("row"):
        left = row_tokens["x0"].min() * scale_x
        middle = row_tokens["yc"].mean() * scale_y
        axes.text(
            left - 8 * scale_x,
            middle,
            str(row),
            fontsize=5,
            color="#d62728",
            ha="right",
            va="center",
        )

    for column in layout.columns:
        axes.axvline(column.x1 * scale_x, color="#2ca02c", linewidth=0.4, linestyle="--")
        top = layout.tokens["y0"].min() * scale_y
        axes.text(
            column.x1 * scale_x,
            top - 12 * scale_y,
            column.name,
            fontsize=5,
            color="#2ca02c",
            ha="right",
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)
    logger.info("Overlay escrito en %s", output)
    return output
