"""Demostración de la autocorrección con errores de OCR simulados.

Los tres estados reales cuadran al 100 % con el motor determinístico, así que
la autocorrección y el revisor LLM nunca se activan con ellos. Este script
altera **en memoria** un monto de 1C y corre la validación completa con
``review_block`` como revisor. Escribe el resultado en ``docs/demo_llm.md``.

Escenarios:

* **A.** Un 6 leído como 8. Solo una corrección de un dígito hace cuadrar todo
  el documento, así que el código la aplica sin preguntar al LLM.
* **B.** Un error con varias correcciones de un dígito igual de válidas: el
  código no puede elegir y pregunta a Gemini. Su propuesta se acepta solo si
  cuadra y es una confusión de dígitos plausible.

No modifica ``data/`` ni ``output/``. A Gemini solo se manda el bloque que no
cuadra (conceptos, texto OCR, valores y coordenadas); la respuesta queda en
``.cache/llm/`` para que la demostración sea reproducible sin API key.

Uso::

    uv run python scripts/demo_llm.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from hocr_tables.layout import analyze_layout
from hocr_tables.llm import review_block
from hocr_tables.parser import merge_fragments, read_hocr
from hocr_tables.structure import build_statement
from hocr_tables.tokens import classify_tokens
from hocr_tables.validation import ValidationReport, validate

logger = logging.getLogger("demo_llm")

HOCR_PATH = Path("data/1C_5.hocr")
OUTPUT_PATH = Path("docs/demo_llm.md")


@dataclass
class Scenario:
    """Un error simulado: el monto real de una celda se reemplaza por otro."""

    name: str
    description: str
    concept: str
    column: str
    true_value: float
    misread_value: float


SCENARIOS = [
    Scenario(
        name="A",
        description="un 6 leído como 8; una sola corrección cuadra el documento",
        concept="Participación de los trabajadores en las utilidades",
        column="2018",
        true_value=166380,
        misread_value=186380,
    ),
    Scenario(
        name="B",
        description="varias correcciones de un dígito cuadran; decide el LLM",
        concept="Pagos anticipados",
        column="2019",
        true_value=17289,
        misread_value=11289,
    ),
]


def run_scenario(scenario: Scenario) -> list[str]:
    """Simula el error, valida con el revisor LLM y devuelve el texto Markdown."""
    words, page = read_hocr(HOCR_PATH)
    statement = build_statement(analyze_layout(classify_tokens(merge_fragments(words)), page))
    rows = statement.rows.set_index("row_id")
    cells = statement.cells
    match = cells.index[
        (cells["row_id"].map(rows["concepto"]) == scenario.concept)
        & (cells["columna"] == scenario.column)
        & ((cells["valor"] - scenario.true_value).abs() < 0.005)
    ]
    if len(match) != 1:
        raise SystemExit(f"No se encontró {scenario.concept} [{scenario.column}] en {HOCR_PATH}")
    cell = match[0]
    true_raw = cells.at[cell, "valor_raw"]
    cells.at[cell, "valor"] = scenario.misread_value
    cells.at[cell, "valor_raw"] = f"{scenario.misread_value:,.0f}"
    cells.at[cell, "candidatas"] = (scenario.misread_value,)
    cells.at[cell, "ambiguo"] = False
    logger.info(
        "Escenario %s: %s [%s] %s → %s",
        scenario.name,
        scenario.concept,
        scenario.column,
        true_raw,
        cells.at[cell, "valor_raw"],
    )

    report = validate(statement, f"{HOCR_PATH.name} (escenario {scenario.name})", review_block)
    cells = statement.cells  # validate puede reemplazar la tabla de celdas.
    final_value = cells.at[cell, "valor"]
    method = cells.at[cell, "metodo_correccion"] or "ninguno"
    recovered = abs(final_value - scenario.true_value) < 0.005
    logger.info("Escenario %s: %s (%s)", scenario.name, f"{final_value:,.0f}", method)
    return [
        f"## Escenario {scenario.name}: {scenario.description}",
        "",
        "| | |",
        "|---|---|",
        f"| Monto alterado | {scenario.concept} [{scenario.column}] |",
        f"| Valor real (PDF) | {scenario.true_value:,.0f} |",
        f"| Lectura simulada | {scenario.misread_value:,.0f} |",
        f"| Valor final | {final_value:,.0f} |",
        f"| Método de corrección | `{method}` |",
        f"| Validación | `{cells.at[cell, 'validacion']}` |",
        f"| ¿Recuperó el valor real? | {'sí' if recovered else '**no**'} |",
        "",
        *_report_sections(report),
    ]


def _report_sections(report: ValidationReport) -> list[str]:
    """Las secciones del reporte que importan para la demo, un nivel más abajo."""
    keep = ("## Correcciones", "## Revisiones del LLM", "## Pendientes")
    lines, inside = [], False
    for line in report.to_markdown().splitlines():
        if line.startswith("## "):
            inside = line.startswith(keep)
        if inside:
            lines.append("#" + line if line.startswith("## ") else line)
    return [*lines, ""]


def main() -> None:
    """Corre los escenarios y escribe ``docs/demo_llm.md``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in ("parser", "tokens", "layout", "structure"):
        logging.getLogger(f"hocr_tables.{name}").setLevel(logging.WARNING)
    lines = [
        "# Demostración de la autocorrección y del revisor LLM",
        "",
        "Generado por `scripts/demo_llm.py`. Los tres estados reales cuadran sin",
        "correcciones, así que aquí se simulan errores de OCR alterando **en memoria**",
        "un monto de 1C. Orden de la autocorrección: checksum de lecturas ambiguas →",
        "única confusión de dígitos que cuadra todo el documento → revisor LLM, cuya",
        "propuesta se acepta solo si cuadra y es una confusión de dígitos plausible.",
        "",
    ]
    for scenario in SCENARIOS:
        lines += run_scenario(scenario)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Escrito %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
