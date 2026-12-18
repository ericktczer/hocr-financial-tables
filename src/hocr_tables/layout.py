"""F3 + F4. Zona de la tabla, paneles, renglones y columnas de montos.

Todos los umbrales son relativos a la geometría del propio documento: la
altura mediana de las palabras (``h_med``) y el ancho de la página. No hay
coordenadas ni nombres de archivo en el código.

Orden de los pasos:
  1. Corrección de inclinación (pendiente mediana de las líneas del OCR).
  2. Zona de la tabla (del encabezado al último total).
  3. Paneles: huecos anchos en la ocupación en x de los tokens de texto.
  4. Renglones dentro de cada panel: cortes por huecos en y.
  5. Columnas de montos dentro de cada panel: cortes por huecos en el borde
     derecho (x1), que es donde se alinean los números.
  6. Encabezados: cada año se asigna a la columna con mayor traslape en x.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hocr_tables.parser import Page
from hocr_tables.tokens import CURRENCY_NOISE, NOTE, NUM, TEXT, YEAR

logger = logging.getLogger(__name__)

_HEADER_RE = re.compile(r"^(activo|pasivo)$", re.IGNORECASE)
_TOTAL_RE = re.compile(r"total", re.IGNORECASE)

# Factores relativos a la altura mediana de las palabras (h_med).
ROW_TOLERANCE = 0.75  # Desfase vertical máximo dentro de un renglón.
COLUMN_GAP = 1.0  # Hueco mínimo en x1 entre dos columnas de montos.
PANEL_GAP = 8.0  # Hueco mínimo en la ocupación de texto entre dos paneles.
COLUMN_ROLES = ("subtotal", "detalle", "subdetalle")


@dataclass
class AmountColumn:
    """Una columna de montos detectada dentro de un panel."""

    panel: int
    index: int
    x0: float
    x1: float
    header: str | None = None
    name: str = ""


@dataclass
class Layout:
    """Resultado de F3 + F4.

    Attributes:
        tokens: Tokens de la zona de la tabla con ``panel``, ``row`` y ``column``.
        discarded: Tokens fuera de la zona de la tabla (membrete, firmas, notas).
        columns: Columnas de montos detectadas, en orden de lectura.
        median_height: Altura mediana de las palabras, la unidad de los umbrales.
        skew: Pendiente corregida (dy/dx).
    """

    tokens: pd.DataFrame
    discarded: pd.DataFrame
    columns: list[AmountColumn] = field(default_factory=list)
    median_height: float = 0.0
    skew: float = 0.0


def analyze_layout(tokens: pd.DataFrame, page: Page) -> Layout:
    """Ejecuta F3 + F4 sobre los tokens clasificados.

    Args:
        tokens: Salida de :func:`hocr_tables.tokens.classify_tokens`.
        page: Dimensiones de la página.

    Returns:
        Un :class:`Layout` con renglones, paneles y columnas asignados.
    """
    median_height = float(tokens["h"].median())
    skew = estimate_skew(tokens)
    deskewed = tokens.assign(yc=tokens["yc"] - skew * (tokens["xc"] - page.width / 2))

    in_zone = table_zone_mask(deskewed, median_height)
    table = deskewed.loc[in_zone].copy()
    discarded = deskewed.loc[~in_zone].copy()
    if not discarded.empty:
        logger.info(
            "Fuera de la tabla (%d tokens): %s",
            len(discarded),
            " ".join(discarded.sort_values(["yc", "x0"])["text"].head(40)),
        )

    table["panel"] = assign_panels(table, median_height)
    table["row"] = -1
    table["column"] = -1
    columns: list[AmountColumn] = []
    row_offset = 0
    for panel_id, panel_tokens in table.groupby("panel", sort=True):
        rows = group_rows(panel_tokens, median_height)
        table.loc[panel_tokens.index, "row"] = rows + row_offset
        row_offset += int(rows.max()) + 1
        panel_columns, assignment = detect_columns(panel_tokens, int(panel_id), median_height)
        table.loc[assignment.index, "column"] = assignment
        columns.extend(panel_columns)

    period = _title_period(discarded, table)
    _name_columns(columns, table, period)
    return Layout(table, discarded, columns, median_height, skew)


def estimate_skew(tokens: pd.DataFrame) -> float:
    """Estima la inclinación como la mediana de la pendiente de las líneas del OCR.

    Solo se usan líneas con al menos 3 palabras y suficiente extensión en x.

    Returns:
        Pendiente ``dy/dx``; 0 si no hay líneas útiles o si es despreciable.
    """
    slopes = []
    for _, line in tokens.groupby("line_id"):
        if len(line) < 3 or np.ptp(line["xc"]) < 5 * line["h"].median():
            continue
        slope, _ = np.polyfit(line["xc"], line["yc"], 1)
        slopes.append(slope)
    if not slopes:
        return 0.0
    skew = float(np.median(slopes))
    # Una pendiente que mueve menos de 1/4 de h_med a lo ancho de la página no
    # cambia ningún agrupamiento: se ignora para no introducir ruido.
    return skew if abs(skew) > 1e-3 else 0.0


def table_zone_mask(tokens: pd.DataFrame, median_height: float) -> pd.Series:
    """Marca los tokens que pertenecen a la tabla.

    * Inicio: el primer renglón con un encabezado ``Activo``/``Pasivo`` o con un
      año que esté encima de una columna de montos (traslape en x con al menos
      2). El año del título ("Al 31 de diciembre de 2019 y 2018") no cuenta.
    * Fin: el último token que contiene "Total", más los montos sin etiqueta que
      le siguen (p. ej. el total de pasivo y capital sin texto) hasta el primer
      texto que aparece debajo (nota al pie, firmas).

    Returns:
        Serie booleana alineada con ``tokens``.
    """
    category = tokens["categoria"]
    text = tokens["text"]
    numbers = tokens[category == NUM]

    header_like = text.str.fullmatch(_HEADER_RE.pattern, case=False)
    aligned_year = (category == YEAR) & tokens.apply(
        lambda token: _overlaps_numbers_below(token, numbers), axis=1
    )
    top = tokens.loc[header_like | aligned_year, "yc"].min()
    if np.isnan(top):
        top = tokens["yc"].min()

    totals = tokens[text.str.contains(_TOTAL_RE) & (tokens["yc"] >= top)]
    bottom = totals["yc"].max() if not totals.empty else tokens["yc"].max()
    below = tokens[tokens["yc"] > bottom + ROW_TOLERANCE * median_height].sort_values("yc")
    for _, token in below.iterrows():
        if token["categoria"] in (TEXT, YEAR, NOTE):
            break
        bottom = token["yc"]

    margin = ROW_TOLERANCE * median_height
    return (tokens["yc"] >= top - margin) & (tokens["yc"] <= bottom + margin)


def _overlaps_numbers_below(token: pd.Series, numbers: pd.DataFrame) -> bool:
    """Indica si el token está encima de una columna de montos (≥ 2 montos)."""
    below = numbers[numbers["yc"] > token["yc"]]
    overlap = np.minimum(below["x1"], token["x1"]) - np.maximum(below["x0"], token["x0"])
    return bool((overlap > 0).sum() >= 2)


def assign_panels(tokens: pd.DataFrame, median_height: float) -> pd.Series:
    """Separa la tabla en paneles verticales (p. ej. Activo | Pasivo).

    Se buscan huecos anchos en la ocupación en x de los tokens de **texto**. Con
    todos los tokens no funciona: en un balance horizontal la columna de montos
    del panel izquierdo queda pegada a las etiquetas del derecho. Cada panel
    empieza en un bloque de etiquetas y abarca los montos a su derecha.

    Returns:
        Serie con el número de panel (0, 1, ...) de cada token.
    """
    labels = tokens[tokens["categoria"] == TEXT].sort_values("x0")
    starts = [float(tokens["x0"].min())]
    if not labels.empty:
        covered_until = labels["x1"].iloc[0]
        for x0, x1 in zip(labels["x0"].iloc[1:], labels["x1"].iloc[1:], strict=True):
            if x0 - covered_until > PANEL_GAP * median_height:
                starts.append(float(x0))
            covered_until = max(covered_until, x1)
    boundaries = np.array(starts[1:])
    panels = np.searchsorted(boundaries, tokens["x0"].to_numpy(), side="right")
    if len(starts) > 1:
        logger.info("Paneles detectados: %d, inicios en x=%s", len(starts), starts)
    return pd.Series(panels, index=tokens.index)


def group_rows(tokens: pd.DataFrame, median_height: float) -> pd.Series:
    """Agrupa tokens en renglones con cortes por huecos en ``yc``.

    Se ordena por ``yc`` y se abre un renglón nuevo cuando el salto respecto al
    token anterior supera ``ROW_TOLERANCE * h_med``. Es O(n log n).

    Returns:
        Serie con el número de renglón (0 = el de más arriba) de cada token.
    """
    ordered = tokens.sort_values("yc")
    jumps = ordered["yc"].diff().fillna(0) > ROW_TOLERANCE * median_height
    return jumps.cumsum().reindex(tokens.index).astype(int)


def detect_columns(
    tokens: pd.DataFrame, panel: int, median_height: float
) -> tuple[list[AmountColumn], pd.Series]:
    """Detecta las columnas de montos de un panel por su borde derecho.

    Los números van alineados a la derecha, así que se agrupa ``x1`` de los
    tokens ``NUM`` con cortes por huecos mayores a ``COLUMN_GAP * h_med``. Esto
    equivale a un DBSCAN 1D con ``min_samples=1`` y ``eps`` igual al umbral, sin
    depender de scikit-learn. Los grupos de un solo token se unen a la columna
    cuya extensión en x traslapan (p. ej. un ``0-`` mal alineado); si no
    traslapan ninguna, forman su propia columna.

    Returns:
        ``(columnas, asignación)``; la asignación es el índice de columna por
        token ``NUM`` del panel.
    """
    numbers = tokens[tokens["categoria"] == NUM].sort_values("x1")
    if numbers.empty:
        return [], pd.Series(dtype=int)
    cluster = (
        (numbers["x1"].diff().fillna(0) > COLUMN_GAP * median_height).cumsum().rename("cluster")
    )
    sizes = cluster.map(cluster.value_counts())

    spans = numbers[sizes > 1].groupby(cluster[sizes > 1]).agg(x0=("x0", "min"), x1=("x1", "max"))
    for token_index in numbers.index[sizes == 1]:
        x0, x1 = numbers.at[token_index, "x0"], numbers.at[token_index, "x1"]
        overlap = np.minimum(spans["x1"], x1) - np.maximum(spans["x0"], x0)
        if len(spans) and overlap.max() > 0:
            cluster.at[token_index] = overlap.idxmax()
    spans = numbers.groupby(cluster).agg(x0=("x0", "min"), x1=("x1", "max")).sort_values("x1")
    order = {label: position for position, label in enumerate(spans.index)}
    columns = [
        AmountColumn(panel=panel, index=order[label], x0=float(row.x0), x1=float(row.x1))
        for label, row in spans.iterrows()
    ]
    _assign_year_headers(columns, tokens)
    return columns, cluster.map(order)


def _assign_year_headers(columns: list[AmountColumn], tokens: pd.DataFrame) -> None:
    """Asigna cada año de encabezado a la columna con mayor traslape en x."""
    years = tokens[tokens["categoria"] == YEAR]
    for _, year in years.iterrows():
        overlaps = [min(column.x1, year["x1"]) - max(column.x0, year["x0"]) for column in columns]
        if overlaps and max(overlaps) > 0:
            columns[int(np.argmax(overlaps))].header = year["text"]


def _title_period(discarded: pd.DataFrame, table: pd.DataFrame) -> str | None:
    """Toma el año del título (arriba de la tabla) si las columnas no traen año."""
    top = table["yc"].min()
    years = discarded[(discarded["categoria"] == YEAR) & (discarded["yc"] < top)]
    return years["text"].iloc[-1] if not years.empty else None


def _name_columns(columns: list[AmountColumn], table: pd.DataFrame, period: str | None) -> None:
    """Nombra cada columna con su año o con ``<periodo>_<rol>``.

    El rol se cuenta desde la derecha de cada panel: la última columna es la de
    subtotales y las anteriores son de detalle.
    """
    for panel in {column.panel for column in columns}:
        panel_columns = sorted(
            (column for column in columns if column.panel == panel), key=lambda c: c.x1
        )
        for position, column in enumerate(reversed(panel_columns)):
            if column.header:
                column.name = column.header
                continue
            role = COLUMN_ROLES[min(position, len(COLUMN_ROLES) - 1)]
            base = period or "monto"
            column.name = base if len(panel_columns) == 1 else f"{base}_{role}"
    columns.sort(key=lambda column: (column.panel, column.x1))


def render_text_table(layout: Layout) -> str:
    """Representación en texto de renglones × columnas (para el CHECKPOINT 1)."""
    lines = []
    tokens = layout.tokens
    for panel, panel_tokens in tokens.groupby("panel"):
        panel_columns = [c for c in layout.columns if c.panel == panel]
        header = " | ".join(f"{c.name:>18}" for c in panel_columns)
        lines.append(f"--- panel {panel} ---")
        lines.append(f"{'ren':>4} {'etiqueta':<62} | {header}")
        for row, row_tokens in panel_tokens.groupby("row"):
            row_tokens = row_tokens.sort_values("x0")
            label = " ".join(row_tokens.loc[row_tokens["categoria"].isin([TEXT, YEAR]), "text"])
            notes = " ".join(row_tokens.loc[row_tokens["categoria"] == NOTE, "text"])
            cells = []
            for column in panel_columns:
                values = row_tokens.loc[
                    (row_tokens["categoria"] == NUM) & (row_tokens["column"] == column.index),
                    "text",
                ]
                cells.append(f"{' / '.join(values):>18}")
            noise = (row_tokens["categoria"] == CURRENCY_NOISE).sum()
            label = (label + (f" {notes}" if notes else ""))[:62]
            suffix = f"  ({noise}$)" if noise else ""
            lines.append(f"{row:>4} {label:<62} | {' | '.join(cells)}{suffix}")
    return "\n".join(lines)
