"""F8. Escritura de los CSV.

Dos familias de salida:

* **Auditoría** (las que pide el ejercicio): ``<nombre>_wide.csv`` replica la
  tabla visual y ``<nombre>_long.csv`` tiene un renglón por monto con su
  procedencia (texto OCR, caja, validación, corrección).
* **Análisis**: ``<nombre>_analitico.csv`` y el consolidado ``balances.csv``,
  con un renglón por partida y periodo, **sin totales** y con el signo contable
  aplicado, de modo que sumar por sección reproduce los totales del documento.

Todos van en UTF-8 con BOM (``utf-8-sig``) para que Excel muestre los acentos, y
los montos sin separadores de miles, con los decimales del documento.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hocr_tables.structure import Statement

logger = logging.getLogger(__name__)

ENCODING = "utf-8-sig"
ROW_COLUMNS = ["panel", "seccion", "subseccion", "concepto", "nivel", "es_total", "nota"]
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
ANALYTIC_COLUMNS = [
    "archivo",
    "seccion",
    "subseccion",
    "concepto",
    "concepto_estandar",
    "periodo",
    "valor",
]
CONSOLIDATED_NAME = "balances.csv"
_SECTION_SEPARATOR = " > "
_PERIOD_RE = re.compile(r"^((?:19|20)\d{2})(?:_|$)")


@dataclass
class CsvPaths:
    """Rutas de los CSV de un archivo."""

    wide: Path
    long: Path
    analytic: Path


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
    rows = _row_frame(statement)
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
    table = _cells_with_rows(statement)
    table.insert(0, "archivo", file_name)
    table = _with_standard(table[["row_id", *LONG_COLUMNS]], standard_concepts)
    return table.drop(columns="row_id").reset_index(drop=True)


def analytic_table(
    statement: Statement, file_name: str, standard_concepts: dict[str, str] | None = None
) -> pd.DataFrame:
    """Tabla para análisis: un renglón por partida y periodo, sin totales.

    * Solo entran montos que no son total ni subtotal (las "hojas"). Una cuenta
      sin desglose, como EFECTIVO en 1E, sí entra.
    * Los renglones que restan ("(Menos) Depreciación acumulada") van en
      negativo, así que la suma por sección es igual al total del documento.
    * ``periodo`` es el año de la columna: en tablas por rol (``2021_detalle``,
      ``2021_subtotal``) ambas columnas se juntan en ``2021``.
    * No lleva metadatos del OCR (caja, nivel, corrección): esos están en el
      CSV largo.

    Args:
        statement: Estado validado (salida de F6).
        file_name: Valor de la columna ``archivo``.
        standard_concepts: ``{row_id: categoria}`` opcional del LLM; sin él,
            ``concepto_estandar`` queda vacía.

    Returns:
        El DataFrame con las columnas de :data:`ANALYTIC_COLUMNS`.
    """
    table = _cells_with_rows(statement)
    leaves = table[~table["es_total"] & table["valor"].notna()].copy()
    subtracts = leaves["resta"].astype(bool) & (leaves["valor"] > 0)
    leaves["valor"] = leaves["valor"].where(~subtracts, -leaves["valor"])
    leaves["periodo"] = leaves["columna"].map(_period)
    leaves["concepto_estandar"] = leaves["row_id"].map(standard_concepts or {})
    leaves.insert(0, "archivo", file_name)
    return leaves[ANALYTIC_COLUMNS].reset_index(drop=True)


def write_csvs(
    statement: Statement,
    output_dir: str | Path,
    stem: str,
    file_name: str,
    standard_concepts: dict[str, str] | None = None,
) -> CsvPaths:
    """Escribe ``<stem>_wide.csv``, ``<stem>_long.csv`` y ``<stem>_analitico.csv``.

    Args:
        statement: Estado validado.
        output_dir: Carpeta de salida (se crea si no existe).
        stem: Nombre base de los archivos.
        file_name: Archivo de origen, para la columna ``archivo``.
        standard_concepts: ``{row_id: categoria}`` opcional del LLM.

    Returns:
        Las rutas de los tres CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    number_format = f"%.{statement.decimals}f"
    paths = CsvPaths(
        wide=output_dir / f"{stem}_wide.csv",
        long=output_dir / f"{stem}_long.csv",
        analytic=output_dir / f"{stem}_analitico.csv",
    )
    wide_table(statement, standard_concepts).to_csv(
        paths.wide, index=False, encoding=ENCODING, float_format=number_format
    )
    long_table(statement, file_name, standard_concepts).to_csv(
        paths.long, index=False, encoding=ENCODING, float_format=number_format
    )
    analytic_table(statement, file_name, standard_concepts).to_csv(
        paths.analytic, index=False, encoding=ENCODING, float_format=number_format
    )
    logger.info("CSV escritos: %s, %s, %s", paths.wide, paths.long, paths.analytic)
    return paths


def write_consolidated(analytic_paths: list[Path], output_dir: str | Path) -> Path:
    """Junta los CSV analíticos de varios archivos en ``balances.csv``.

    Se leen como texto para conservar los decimales de cada documento (0 en
    1C y 3T, 2 en 1E).

    Args:
        analytic_paths: Rutas de ``<nombre>_analitico.csv``.
        output_dir: Carpeta de salida.

    Returns:
        La ruta del consolidado.
    """
    tables = [pd.read_csv(path, encoding=ENCODING, dtype=str) for path in analytic_paths]
    output = Path(output_dir) / CONSOLIDATED_NAME
    pd.concat(tables, ignore_index=True).to_csv(output, index=False, encoding=ENCODING)
    logger.info("Consolidado: %s (%d archivos)", output, len(tables))
    return output


def _row_frame(statement: Statement) -> pd.DataFrame:
    """Renglones con la ruta de sección separada en ``seccion`` y ``subseccion``."""
    rows = statement.rows.copy()
    parts = rows["seccion"].str.split(_SECTION_SEPARATOR, n=1, expand=True)
    rows["seccion"] = parts[0]
    rows["subseccion"] = parts[1].fillna("") if parts.shape[1] > 1 else ""
    return rows


def _cells_with_rows(statement: Statement) -> pd.DataFrame:
    """Un renglón por monto, en orden de lectura, con los datos de su renglón."""
    order = {row_id: position for position, row_id in enumerate(statement.rows["row_id"])}
    column_order = {name: position for position, name in enumerate(statement.columns)}
    cells = statement.cells.assign(
        _row=statement.cells["row_id"].map(order),
        _column=statement.cells["columna"].map(column_order),
    ).sort_values(["_row", "_column"])
    rows = _row_frame(statement)[["row_id", *ROW_COLUMNS, "resta"]]
    table = cells.merge(rows, on="row_id", how="left")
    table["es_total"] = _cell_is_total(table)
    return table


def _period(column_name: str) -> str:
    """Año de una columna de montos (``2021_detalle`` → ``2021``); vacío si no hay."""
    match = _PERIOD_RE.match(column_name)
    return match.group(1) if match else ""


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
