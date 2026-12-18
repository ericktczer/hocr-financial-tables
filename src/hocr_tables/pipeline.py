"""Orquestación de F1–F8: de un archivo hOCR a los CSV y el reporte."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hocr_tables.export import write_csvs
from hocr_tables.layout import Layout, analyze_layout
from hocr_tables.parser import Page, merge_fragments, read_hocr
from hocr_tables.structure import Statement, build_statement
from hocr_tables.tokens import classify_tokens
from hocr_tables.validation import ValidationReport, validate, write_report

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("output")


def hocr_to_csv(
    hocr_path: str | Path,
    output_dir: str | Path | None = None,
    use_llm: bool = False,
) -> Path:
    """Reconstruye la tabla del estado financiero contenido en un archivo hOCR.

    Escribe ``<nombre>_wide.csv`` y ``<nombre>_long.csv`` (auditoría),
    ``<nombre>_analitico.csv`` (análisis, sin totales) y el reporte de
    validación ``<nombre>_reporte.md``, y devuelve la ruta del CSV ancho.

    Args:
        hocr_path: Archivo hOCR (Google Document AI).
        output_dir: Carpeta de salida; por omisión ``output/``.
        use_llm: Si es ``True``, activa la capa opcional de Gemini: revisa los
            bloques que no cuadran (la propuesta se revalida con código) y
            agrega la columna ``concepto_estandar``. Sin API key o sin el
            paquete ``google-genai`` se continúa sin LLM.

    Returns:
        La ruta del CSV ancho.
    """
    result = process(hocr_path, output_dir, use_llm)
    return result.wide_path


@dataclass
class Result:
    """Productos intermedios y finales de un archivo, para la CLI y los tests."""

    statement: Statement
    layout: Layout
    page: Page
    report: ValidationReport
    wide_path: Path
    long_path: Path
    analytic_path: Path
    report_path: Path


def process(
    hocr_path: str | Path,
    output_dir: str | Path | None = None,
    use_llm: bool = False,
) -> Result:
    """Igual que :func:`hocr_to_csv`, pero devuelve todos los productos.

    Args:
        hocr_path: Archivo hOCR.
        output_dir: Carpeta de salida; por omisión ``output/``.
        use_llm: Activa la capa LLM opcional.

    Returns:
        Un :class:`Result` con el layout, el estado, el reporte y las rutas.
    """
    hocr_path = Path(hocr_path)
    output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    stem = hocr_path.stem

    words, page = read_hocr(hocr_path)
    layout = analyze_layout(classify_tokens(merge_fragments(words)), page)
    statement = build_statement(layout)

    reviewer = None
    standard_concepts = None
    if use_llm:
        # Import perezoso: el motor determinístico no depende de la capa LLM.
        from hocr_tables.llm import map_to_standard, review_block

        reviewer = review_block
    report = validate(statement, hocr_path.name, reviewer=reviewer)
    if use_llm:
        standard_concepts = _standard_concepts(statement, map_to_standard)

    paths = write_csvs(statement, output_dir, stem, hocr_path.name, standard_concepts)
    report_path = write_report(report, output_dir / f"{stem}_reporte.md")
    return Result(
        statement, layout, page, report, paths.wide, paths.long, paths.analytic, report_path
    )


def _standard_concepts(
    statement: Statement, mapper: Callable[[list[str]], dict[str, str]]
) -> dict[str, str] | None:
    """``{row_id: categoria}`` a partir del concepto y su sección."""
    rows = statement.rows
    keys = rows["concepto"] + " [sección: " + rows["seccion"] + "]"
    mapping = mapper(keys.tolist())
    if not mapping:
        return None
    return dict(zip(rows["row_id"], keys.map(mapping), strict=True))
