"""F5. Estructura semántica: conceptos, secciones, niveles y totales.

Convierte los renglones geométricos de F3/F4 en renglones de un estado
financiero:

* Une etiquetas que ocupan dos renglones (el segundo empieza en minúscula).
* Detecta encabezados de sección (renglones con texto y sin montos).
* Marca totales por palabra clave (``Total``, ``Suma``) o, si el renglón no
  tiene etiqueta, porque su monto es la suma de los renglones de arriba.
* Nombra los totales sin etiqueta a partir de su sección
  (``Total Activo circulante``) y los marca ``concepto_inferido``.
* Reasigna los montos sin etiqueta que no son totales a la etiqueta sin monto
  más cercana hacia arriba.

Las celdas que en el PDF tienen un guion y que el OCR no capturó se dejan
vacías: no se inventan datos. La validación (F6) las cuenta como 0.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hocr_tables.layout import AmountColumn, Layout
from hocr_tables.tokens import CURRENCY_NOISE, NOTE, NUM, TEXT, infer_decimals, parse_amount

logger = logging.getLogger(__name__)

# Vocabulario contable genérico (no depende de ningún archivo).
_TOTAL_RE = re.compile(r"\b(total|suma)\b", re.IGNORECASE)
_MAJOR_SECTION_RE = re.compile(r"^(activo|pasivo|pasivo y capital( contable)?)$", re.IGNORECASE)
_SUBTRACTION_RE = re.compile(r"^\(?\s*menos\b", re.IGNORECASE)

# Factores relativos a la altura mediana de las palabras.
INDENT_GAP = 1.0  # Diferencia mínima de sangría entre dos niveles.
CENTERED_TITLE = 10.0  # Más a la derecha que esto respecto a la sangría mínima = título centrado.
REASSIGN_DISTANCE = 4.0  # Distancia vertical máxima para reasignar un monto sin etiqueta.


@dataclass
class Statement:
    """Estado financiero reconstruido.

    Attributes:
        rows: Un renglón por concepto, con ``panel, seccion, concepto, nivel,
            es_total, concepto_inferido, nota, resta, reasignado`` y la posición.
        cells: Un registro por monto, con ``row_id, columna, valor, valor_raw,
            ambiguo, candidatas, bbox``.
        columns: Nombres de las columnas de montos, en orden de lectura.
        decimals: Decimales del documento (0 o 2).
    """

    rows: pd.DataFrame
    cells: pd.DataFrame
    columns: list[str] = field(default_factory=list)
    decimals: int = 0

    @property
    def tolerance(self) -> float:
        """Tolerancia de las identidades contables: 1 unidad o 1 centavo."""
        return 1.0 if self.decimals == 0 else 0.01


def build_statement(layout: Layout) -> Statement:
    """Ejecuta F5 sobre un layout.

    Args:
        layout: Salida de :func:`hocr_tables.layout.analyze_layout`.

    Returns:
        Un :class:`Statement` con renglones y celdas.
    """
    tokens = layout.tokens
    decimals = infer_decimals(tokens.loc[tokens["categoria"] == NUM, "text"])
    column_names = {(column.panel, column.index): column.name for column in layout.columns}
    ordered_names = list(dict.fromkeys(column.name for column in layout.columns))
    role_columns = {
        (column.panel, column.index): _depth(column, layout) for column in layout.columns
    }

    raw_rows, raw_cells = _collect_rows(tokens, column_names, decimals)
    rows = pd.DataFrame(raw_rows)
    cells = pd.DataFrame(raw_cells)
    # Profundidad de la columna (0 = subtotal) en tablas sin años; None con años.
    cells["profundidad"] = cells["column_key"].map(role_columns)
    rows, cells = _merge_multiline_labels(rows, cells)

    rows["nivel"] = _indent_levels(rows, layout.median_height)
    rows = _add_column_depth(rows, cells, role_columns)
    rows, cells = _detect_totals_and_sections(rows, cells, decimals, layout.median_height)
    rows["panel"] = _panel_names(rows)

    statement = Statement(
        rows=rows.reset_index(drop=True),
        cells=cells.reset_index(drop=True),
        columns=ordered_names,
        decimals=decimals,
    )
    logger.info(
        "Estructura: %d renglones, %d montos, %d totales (%d inferidos), %d reasignados",
        len(statement.rows),
        len(statement.cells),
        int(statement.rows["es_total"].sum()),
        int(statement.rows["concepto_inferido"].sum()),
        int(statement.rows["reasignado"].sum()),
    )
    return statement


def clean_label(words: list[str]) -> str:
    """Une palabras de una etiqueta y quita espacios antes de la puntuación."""
    label = " ".join(words)
    label = re.sub(r"\s+([,.:;)])", r"\1", label)
    label = re.sub(r"([(])\s+", r"\1", label)
    return label.strip()


def _depth(column: AmountColumn, layout: Layout) -> int | None:
    """Profundidad de una columna sin año: 0 = subtotal (la más a la derecha)."""
    if column.header:
        return None
    siblings = sorted((c for c in layout.columns if c.panel == column.panel), key=lambda c: c.x1)
    return len(siblings) - 1 - siblings.index(column)


def _collect_rows(
    tokens: pd.DataFrame, column_names: dict, decimals: int
) -> tuple[list[dict], list[dict]]:
    """Arma un registro por renglón geométrico y uno por monto."""
    rows, cells = [], []
    for (panel, row), row_tokens in tokens.groupby(["panel", "row"], sort=True):
        row_tokens = row_tokens.sort_values("x0")
        category = row_tokens["categoria"]
        labels = row_tokens[category == TEXT]
        numbers = row_tokens[(category == NUM) & (row_tokens["column"] >= 0)]
        notes = row_tokens.loc[category == NOTE, "text"]
        has_noise = bool((category == CURRENCY_NOISE).any())
        if labels.empty and numbers.empty:
            continue
        row_id = f"{panel}-{row}"
        rows.append(
            {
                "row_id": row_id,
                "panel_index": int(panel),
                "concepto": clean_label(labels["text"].tolist()),
                "label_x0": float(labels["x0"].min()) if not labels.empty else np.nan,
                "starts_lower": bool(not labels.empty and labels["text"].iloc[0][:1].islower()),
                "yc": float(row_tokens["yc"].mean()),
                "nota": " ".join(notes),
                "tiene_signo_pesos": has_noise,
                "concepto_inferido": False,
                "reasignado": False,
            }
        )
        for _, token in numbers.iterrows():
            parsed = parse_amount(token["text"], decimals)
            cells.append(
                {
                    "row_id": row_id,
                    "column_key": (int(panel), int(token["column"])),
                    "columna": column_names[(int(panel), int(token["column"]))],
                    "valor": parsed.value,
                    "valor_raw": token["text"],
                    "ambiguo": parsed.ambiguous,
                    "candidatas": parsed.candidates,
                    "bbox": f"{token['x0']} {token['y0']} {token['x1']} {token['y1']}",
                }
            )
    return rows, cells


def _merge_multiline_labels(
    rows: pd.DataFrame, cells: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Une una etiqueta sin montos con el renglón siguiente si este empieza en minúscula.

    Ejemplo: "Efectivo, equivalentes de efectivo" + "y efectivo restringido".
    No se usa la sangría como criterio: un encabezado como "Activo circulante:"
    también va seguido de renglones con más sangría y no debe unirse con ellos.
    """
    with_amounts = set(cells["row_id"])
    rows = rows.sort_values(["panel_index", "yc"]).reset_index(drop=True)
    drop = []
    for position in range(len(rows) - 1):
        current, following = rows.iloc[position], rows.iloc[position + 1]
        if (
            current["panel_index"] == following["panel_index"]
            and current["row_id"] not in with_amounts
            and current["concepto"]
            and following["starts_lower"]
            and not current["concepto"].endswith(":")
        ):
            rows.at[position + 1, "concepto"] = f"{current['concepto']} {following['concepto']}"
            rows.at[position + 1, "label_x0"] = current["label_x0"]
            rows.at[position + 1, "nota"] = (current["nota"] + " " + following["nota"]).strip()
            drop.append(position)
            logger.info("Etiqueta multirenglón: %r", rows.at[position + 1, "concepto"])
    return rows.drop(index=drop).reset_index(drop=True), cells


def _indent_levels(rows: pd.DataFrame, median_height: float) -> pd.Series:
    """Agrupa la sangría (x0 de la etiqueta) en niveles, por panel.

    Los cortes son huecos mayores a ``INDENT_GAP * h_med``. Los títulos
    centrados (muy a la derecha de la sangría mínima) son nivel 0.
    """
    levels = pd.Series(0, index=rows.index, dtype=int)
    for _, panel_rows in rows.groupby("panel_index"):
        x0 = panel_rows["label_x0"].dropna()
        if x0.empty:
            continue
        leftmost = x0.min()
        regular = x0[x0 - leftmost <= CENTERED_TITLE * median_height].sort_values()
        level = (regular.diff().fillna(0) > INDENT_GAP * median_height).cumsum()
        levels.loc[level.index] = level.astype(int)
    return levels


def _add_column_depth(rows: pd.DataFrame, cells: pd.DataFrame, depths: dict) -> pd.DataFrame:
    """En tablas sin años por columna, la columna del monto también indica nivel.

    Un monto en la columna de detalle está un nivel debajo de uno en la de
    subtotales (p. ej. "TITULOS CON FINES DE NEGOCIACION" bajo "INVERSIONES").
    """
    cell_depth = cells["column_key"].map(depths).dropna()
    if cell_depth.empty:
        return rows
    # Un renglón con detalle y subtotal (el subtotal cierra el bloque en ese mismo
    # renglón) toma el nivel de su monto de detalle, el más profundo.
    per_row = cell_depth.groupby(cells.loc[cell_depth.index, "row_id"]).max()
    rows["nivel"] = rows["nivel"] + rows["row_id"].map(per_row).fillna(0).astype(int)
    return rows


def _detect_totals_and_sections(
    rows: pd.DataFrame, cells: pd.DataFrame, decimals: int, median_height: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Marca totales, asigna secciones y reasigna montos sin etiqueta.

    Para detectar un total sin etiqueta se lleva, por columna, la lista de
    montos "pendientes": cuando un total cuadra con la suma de los últimos k
    pendientes (k ≥ 2), esos k se reemplazan por el total. Así un total general
    se compara contra los subtotales y no contra todas las cuentas.
    """
    tolerance = (1.0 if decimals == 0 else 0.01) + 1e-6
    rows = rows.sort_values(["panel_index", "yc"]).reset_index(drop=True)
    rows["es_total"] = False
    rows["resta"] = rows["concepto"].str.match(_SUBTRACTION_RE)
    rows["seccion"] = ""

    for _, panel_rows in rows.groupby("panel_index", sort=True):
        pending: dict[str, list[float]] = {}
        root, subsection = "", ""
        # Subsección vigente antes de cada encabezado, por si resulta que el
        # "encabezado" era una cuenta cuyo monto quedó un renglón abajo.
        subsection_before: dict[int, str] = {}
        for index in panel_rows.index:
            label = rows.at[index, "concepto"]
            row_cells = cells[cells["row_id"] == rows.at[index, "row_id"]]
            values = dict(zip(row_cells["columna"], row_cells["valor"], strict=True))
            values = {name: value for name, value in values.items() if value is not None}
            section_label = _section_path(root, subsection)

            if not values:
                if not label:
                    continue
                if _MAJOR_SECTION_RE.match(label.rstrip(":").strip()):
                    root, subsection = label.rstrip(":").strip(), ""
                    rows.at[index, "seccion"] = root
                elif not rows.at[index, "tiene_signo_pesos"]:
                    # Un encabezado "MENOS: ..." matiza la sección vigente, no abre otra.
                    if not (_SUBTRACTION_RE.match(label) and subsection):
                        subsection_before[index] = subsection
                        subsection = label.rstrip(":").strip()
                    rows.at[index, "seccion"] = _section_path(root, subsection)
                else:
                    rows.at[index, "seccion"] = section_label
                continue

            signed = {
                name: -abs(value) if rows.at[index, "resta"] and value > 0 else value
                for name, value in values.items()
            }
            is_keyword_total = bool(_TOTAL_RE.search(label))
            matches = _matching_suffix(pending, signed, tolerance)

            if not label and not matches:
                target = _reassign_target(rows, cells, index, median_height)
                if target is not None:
                    cells.loc[cells["row_id"] == rows.at[index, "row_id"], "row_id"] = rows.at[
                        target, "row_id"
                    ]
                    rows.at[target, "reasignado"] = True
                    rows.at[index, "concepto"] = None
                    if target in subsection_before:
                        subsection = subsection_before.pop(target)
                        rows.at[target, "seccion"] = _section_path(root, subsection)
                    for name, value in signed.items():
                        pending.setdefault(name, []).append(value)
                    logger.info("Monto sin etiqueta reasignado a %r", rows.at[target, "concepto"])
                    continue

            rows.at[index, "seccion"] = section_label
            if is_keyword_total or (not label and matches):
                rows.at[index, "es_total"] = True
                if not label:
                    rows.at[index, "concepto"] = f"Total {subsection or root}".strip()
                    rows.at[index, "concepto_inferido"] = True
                elif subsection and not _content_words(subsection) <= _content_words(label):
                    # "TOTAL PASIVO" no es el total de la última subsección.
                    rows.at[index, "seccion"] = root
                for name, value in signed.items():
                    suffix = matches.get(name)
                    stack = pending.setdefault(name, [])
                    if suffix:
                        del stack[-suffix:]
                    stack.append(value)
                subsection = ""
            else:
                for name, value in signed.items():
                    pending.setdefault(name, []).append(value)

    rows = rows[rows["concepto"].notna()].copy()
    # "resta" solo tiene sentido en renglones con monto.
    rows["resta"] = rows["resta"] & rows["row_id"].isin(set(cells["row_id"]))
    return rows, cells


def _content_words(text: str) -> set[str]:
    """Palabras de más de 2 letras, en minúsculas (ignora "de", "a", "y")."""
    return {word for word in re.findall(r"\w+", text.lower()) if len(word) > 2}


def _section_path(root: str, subsection: str) -> str:
    """Ruta de la sección: ``Activo > Activo circulante``."""
    return " > ".join(part for part in (root, subsection) if part)


def _matching_suffix(
    pending: dict[str, list[float]], values: dict[str, float], tolerance: float
) -> dict[str, int]:
    """Para cada columna, el menor k ≥ 2 tal que la suma de los últimos k pendientes cuadra.

    Returns:
        ``{columna: k}`` solo si **todas** las columnas con monto cuadran.
    """
    found = {}
    for name, value in values.items():
        stack = pending.get(name, [])
        sums = np.cumsum(stack[::-1])
        hits = np.flatnonzero(np.abs(sums - value) <= tolerance)
        hits = hits[hits >= 1]
        if hits.size == 0:
            return {}
        found[name] = int(hits[0]) + 1
    return found


def _reassign_target(
    rows: pd.DataFrame, cells: pd.DataFrame, index: int, median_height: float
) -> int | None:
    """Busca hacia arriba la etiqueta más cercana sin montos, en el mismo panel."""
    with_amounts = set(cells["row_id"])
    panel = rows.at[index, "panel_index"]
    y = rows.at[index, "yc"]
    candidates = rows[
        (rows["panel_index"] == panel)
        & (rows["yc"] < y)
        & (y - rows["yc"] <= REASSIGN_DISTANCE * median_height)
        & rows["concepto"].fillna("").astype(bool)
        & ~rows["row_id"].isin(with_amounts)
    ]
    return None if candidates.empty else int(candidates["yc"].idxmax())


def _panel_names(rows: pd.DataFrame) -> pd.Series:
    """Nombre del panel: su primer encabezado principal, si hay más de un panel."""
    if rows["panel_index"].nunique() == 1:
        return pd.Series("principal", index=rows.index)
    names = {}
    for panel, panel_rows in rows.groupby("panel_index"):
        majors = panel_rows["concepto"].str.rstrip(":").str.strip()
        majors = majors[majors.str.match(_MAJOR_SECTION_RE)]
        names[panel] = majors.iloc[0].capitalize() if not majors.empty else f"panel_{panel}"
    return rows["panel_index"].map(names)


def render_statement(statement: Statement) -> str:
    """Representación en texto del estado reconstruido (para revisión)."""
    wide = statement.cells.pivot_table(
        index="row_id", columns="columna", values="valor_raw", aggfunc="first"
    )
    lines = []
    for _, row in statement.rows.iterrows():
        values = [
            str(wide.at[row["row_id"], name])
            if row["row_id"] in wide.index
            and name in wide.columns
            and pd.notna(wide.at[row["row_id"], name])
            else ""
            for name in statement.columns
        ]
        flags = "T" if row["es_total"] else " "
        flags += "*" if row["concepto_inferido"] else " "
        flags += "R" if row["reasignado"] else " "
        flags += "-" if row["resta"] else " "
        indent = "  " * int(row["nivel"])
        concept = f"{indent}{row['concepto']}"[:58]
        cells = " | ".join(f"{value:>16}" for value in values)
        lines.append(f"{row['panel'][:9]:<9} {flags} {concept:<58} | {cells}  [{row['seccion']}]")
    header = " | ".join(f"{name:>16}" for name in statement.columns)
    return f"{'panel':<9} {'flag'} {'concepto':<58} | {header}\n" + "\n".join(lines)
