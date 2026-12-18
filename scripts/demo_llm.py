"""Demostración del revisor LLM con un error de OCR simulado.

Los tres estados reales cuadran al 100 % con el motor determinístico, así que
el revisor nunca se activa con ellos. Este script altera en memoria un monto de
1C (``166.380`` → ``186.380``, la confusión 6/8 típica del OCR), corre la
validación con ``review_block`` y escribe el resultado en ``docs/demo_llm.md``.

No modifica ``data/`` ni ``output/``. A Gemini solo se manda el bloque que no
cuadra (conceptos y montos de "Pasivo circulante"); la respuesta queda en
``.cache/llm/`` para que la demostración sea reproducible sin API key.

Uso::

    uv run python scripts/demo_llm.py
"""

from __future__ import annotations

import logging
from pathlib import Path

from hocr_tables.layout import analyze_layout
from hocr_tables.llm import review_block
from hocr_tables.parser import merge_fragments, read_hocr
from hocr_tables.structure import build_statement
from hocr_tables.tokens import classify_tokens
from hocr_tables.validation import validate

logger = logging.getLogger("demo_llm")

HOCR_PATH = Path("data/1C_5.hocr")
OUTPUT_PATH = Path("docs/demo_llm.md")
TRUE_VALUE = 166380.0
CORRUPTED_RAW = "186.380"
CORRUPTED_VALUE = 186380.0


def main() -> None:
    """Corrompe un monto, valida con el revisor LLM y documenta el resultado."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    words, page = read_hocr(HOCR_PATH)
    statement = build_statement(analyze_layout(classify_tokens(merge_fragments(words)), page))

    cells = statement.cells
    target = cells.index[cells["valor"] == TRUE_VALUE]
    if len(target) != 1:
        raise SystemExit(f"Se esperaba un solo monto {TRUE_VALUE:,.0f} en {HOCR_PATH}")
    cell = target[0]
    concept = statement.rows.set_index("row_id").at[cells.at[cell, "row_id"], "concepto"]
    column = cells.at[cell, "columna"]
    true_raw = cells.at[cell, "valor_raw"]
    cells.at[cell, "valor"] = CORRUPTED_VALUE
    cells.at[cell, "valor_raw"] = CORRUPTED_RAW
    cells.at[cell, "candidatas"] = (CORRUPTED_VALUE,)
    cells.at[cell, "ambiguo"] = False
    logger.info("Simulado: %s [%s] %s → %s", concept, column, true_raw, CORRUPTED_RAW)

    report = validate(statement, f"{HOCR_PATH.name} (error simulado)", reviewer=review_block)

    final_value = cells.at[cell, "valor"]
    method = cells.at[cell, "metodo_correccion"] or "ninguno"
    status = cells.at[cell, "validacion"]
    lines = [
        "# Demostración del revisor LLM",
        "",
        "Generado por `scripts/demo_llm.py`. Los tres estados reales cuadran sin LLM, así",
        "que aquí se simula un error de OCR alterando **en memoria** un monto de 1C.",
        "",
        "| | |",
        "|---|---|",
        f"| Monto alterado | {concept} [{column}] |",
        f"| Texto OCR real | `{true_raw}` ({TRUE_VALUE:,.0f}) |",
        f"| Lectura simulada | `{CORRUPTED_RAW}` (confusión 6 → 8) |",
        f"| Valor final | {final_value:,.0f} |",
        f"| Método | `{method}` |",
        f"| Validación | `{status}` |",
        f"| ¿Recuperó el valor real? | {'sí' if final_value == TRUE_VALUE else 'no'} |",
        "",
        "La autocorrección por checksum no puede resolverlo (la lectura no es ambigua),",
        "así que el bloque que no cuadra se manda a Gemini. Su propuesta se vuelve a",
        "validar con código y solo se acepta si cuadra.",
        "",
        "## Reporte de validación con el error simulado",
        "",
        report.to_markdown().split("\n", 2)[2],
    ]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Resultado: %s (%s) → %s", f"{final_value:,.0f}", method, OUTPUT_PATH)


if __name__ == "__main__":
    main()
