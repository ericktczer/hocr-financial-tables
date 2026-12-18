"""F8. Escritura de los CSV ancho y largo.

Ambos van en UTF-8 con BOM (``utf-8-sig``) para que Excel muestre los acentos, y
los montos sin separadores de miles, con los decimales del documento.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from hocr_tables.structure import Statement

logger = logging.getLogger(__name__)

ENCODING = "utf-8-sig"
ROW_COLUMNS = ["panel", "seccion", "concepto", "nivel", "es_total", "nota"]
LONG_COLUMNS = [
    "archivo",
    *ROW_COLUMNS,
    "columna",
    "valor",
    "valor_raw",
    "corregido",
    "metodo_correccion",
    "validacion",
    "bbox",
]


def wide_table(
    statement: Statement, standard_concepts: dict[str, str] | None = None
) -> pd.DataFrame:
    """Tabla ancha: un renglón por concepto y una columna por columna de montos.

    Args:
        statement: Estado validado (salida de F6).
        standard_concepts: ``{row_id: categoria}`` opcional del LLM; si se da,
            agrega la columna ``concepto_estandar`` después de ``concepto``.

    Returns:
        El DataFrame en el orden de lectura del documento. Las celdas sin monto
        (incluidas las que en el PDF llevan "-") quedan vacías.
    """
    rows = statement.rows
    amounts = statement.cells.pivot_table(
        index="row_id", columns="columna", values="valor", aggfunc="first"
    ).reindex(columns=statement.columns)
    amounts.columns.name = None
    table = rows[["row_id", *ROW_COLUMNS]].join(amounts, on="row_id")
    return _with_standard(table, standard_concepts).drop(columns="row_id")


def long_table(
    statement: Statement, file_name: str, standard_concepts: dict[str, str] | None = None
) -> pd.DataFrame:
    """Tabla larga (tidy): un renglón por monto.

    ``es_total`` se evalúa por celda (ver :func:`_cell_is_total`).

    Args:
        statement: Estado validado (salida de F6).
        file_name: Valor de la columna ``archivo``.
        standard_concepts: ``{row_id: categoria}`` opcional del LLM.

    Returns:
        El DataFrame con las columnas de :data:`LONG_COLUMNS` (más
        ``concepto_estandar`` si se pidió), ordenado como el documento.
    """
    order = {row_id: position for position, row_id in enumerate(statement.rows["row_id"])}
    column_order = {name: position for position, name in enumerate(statement.columns)}
    cells = statement.cells.assign(
        _row=statement.cells["row_id"].map(order),
        _column=statement.cells["columna"].map(column_order),
    ).sort_values(["_row", "_column"])
    table = cells.merge(statement.rows[["row_id", *ROW_COLUMNS]], on="row_id", how="left")
    table["es_total"] = _cell_is_total(table)
    table.insert(0, "archivo", file_name)
    table = _with_standard(table[["row_id", *LONG_COLUMNS]], standard_concepts)
    return table.drop(columns="row_id").reset_index(drop=True)


def write_csvs(
    statement: Statement,
    output_dir: str | Path,
    stem: str,
    file_name: str,
    standard_concepts: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """Escribe ``<stem>_wide.csv`` y ``<stem>_long.csv``.

    Args:
        statement: Estado validado.
        output_dir: Carpeta de salida (se crea si no existe).
        stem: Nombre base de los archivos.
        file_name: Archivo de origen, para la columna ``archivo``.
        standard_concepts: ``{row_id: categoria}`` opcional del LLM.

    Returns:
        Las rutas del CSV ancho y del largo.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    number_format = f"%.{statement.decimals}f"
    wide_path = output_dir / f"{stem}_wide.csv"
    long_path = output_dir / f"{stem}_long.csv"
    wide_table(statement, standard_concepts).to_csv(
        wide_path, index=False, encoding=ENCODING, float_format=number_format
    )
    long_table(statement, file_name, standard_concepts).to_csv(
        long_path, index=False, encoding=ENCODING, float_format=number_format
    )
    logger.info("CSV escritos: %s, %s", wide_path, long_path)
    return wide_path, long_path


def _cell_is_total(table: pd.DataFrame) -> pd.Series:
    """``es_total`` por monto, no por renglón.

    En tablas con columnas por rol (1E) un renglón puede traer su propio monto
    de detalle y, a la derecha, el subtotal del bloque que cierra: solo la celda
    de la columna menos profunda del renglón es el total. En tablas con años
    (sin profundidad) todas las celdas de un renglón total son totales.
    """
    depth = table["profundidad"]
    shallowest = depth.groupby(table["row_id"]).transform("min")
    return table["es_total"].astype(bool) & (depth.isna() | (depth == shallowest))


def _with_standard(table: pd.DataFrame, standard_concepts: dict[str, str] | None) -> pd.DataFrame:
    """Inserta ``concepto_estandar`` después de ``concepto`` si hay mapeo."""
    if not standard_concepts:
        return table
    table = table.copy()
    position = table.columns.get_loc("concepto") + 1
    table.insert(position, "concepto_estandar", table["row_id"].map(standard_concepts))
    return table
