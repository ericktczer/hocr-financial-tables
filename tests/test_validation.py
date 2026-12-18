"""Pruebas de F6: identidades contables y autocorrección por checksum."""

import pandas as pd

from hocr_tables.structure import Statement
from hocr_tables.tokens import parse_amount
from hocr_tables.validation import FAILED, VALIDATED, validate


def _statement(items: list[tuple[str, str, bool]]) -> Statement:
    """Estado de una columna con renglones ``(concepto, texto_ocr, es_total)``."""
    rows, cells = [], []
    for position, (concept, raw, is_total) in enumerate(items):
        row_id = f"0-{position}"
        rows.append(
            {
                "row_id": row_id,
                "panel_index": 0,
                "panel": "principal",
                "seccion": "Activo",
                "concepto": concept,
                "nivel": 1,
                "es_total": is_total,
                "concepto_inferido": False,
                "resta": False,
                "reasignado": False,
                "nota": "",
                "yc": 100.0 * position,
            }
        )
        parsed = parse_amount(raw, 0)
        cells.append(
            {
                "row_id": row_id,
                "columna": "2019",
                "valor": parsed.value,
                "valor_raw": raw,
                "ambiguo": parsed.ambiguous,
                "candidatas": parsed.candidates,
                "profundidad": None,
                "bbox": "0 0 1 1",
            }
        )
    return Statement(pd.DataFrame(rows), pd.DataFrame(cells), ["2019"], 0)


def test_checksum_picks_the_reading_that_balances() -> None:
    """Si la lectura preferida no cuadra, se elige la candidata que sí cuadra."""
    statement = _statement(
        [
            ("Terrenos", "100,000", False),
            # El OCR agregó un dígito: el PDF dice 965,387.
            ("Equipo de transporte", "1965 387", False),
            ("Total", "1,065,387", True),
        ]
    )
    report = validate(statement, "sintetico")

    corrected = statement.cells.iloc[1]
    assert corrected["valor"] == 965_387
    assert corrected["corregido"]
    assert corrected["metodo_correccion"] == "checksum"
    assert report.correcciones[0].antes == 1_965_387
    assert (statement.cells["validacion"] == VALIDATED).all()


def test_unresolved_total_is_flagged_not_filled() -> None:
    """Un total que no cuadra con ninguna lectura queda como no_cuadra, sin inventar."""
    statement = _statement(
        [
            ("Terrenos", "100,000", False),
            ("Edificios", "200,000", False),
            ("Total", "999,999", True),
        ]
    )
    report = validate(statement, "sintetico")

    assert statement.cells.iloc[2]["validacion"] == FAILED
    assert statement.cells.iloc[2]["valor"] == 999_999
    assert not statement.cells["corregido"].any()
    assert len(report.identidades_fallidas) == 1


def test_single_confusable_digit_is_corrected() -> None:
    """108,000 debía ser 106,000 (8 por 6) y es la única corrección de un dígito que cuadra."""
    statement = _statement(
        [
            ("Terrenos", "108,000", False),
            ("Edificios", "202,000", False),
            ("Total", "308,000", True),
        ]
    )
    report = validate(statement, "sintetico")
    first = statement.cells.iloc[0]
    assert first["valor"] == 106_000
    assert first["metodo_correccion"] == "confusion_ocr"
    assert (statement.cells["validacion"] == VALIDATED).all()
    assert [c.despues for c in report.correcciones] == [106_000]


def test_ambiguous_confusable_digit_is_not_guessed() -> None:
    """Si dos correcciones de un dígito cuadran, el código no elige ninguna."""
    statement = _statement(
        [
            ("Terrenos", "108,000", False),
            ("Edificios", "200,000", False),
            ("Total", "300,000", True),
        ]
    )
    report = validate(statement, "sintetico")
    assert statement.cells.iloc[0]["valor"] == 108_000
    assert statement.cells.iloc[2]["validacion"] == FAILED
    assert report.correcciones == []


def test_global_balance_uses_absolute_tolerance() -> None:
    """Una diferencia de 600 en totales de cientos de millones no cuadra (sin rtol)."""
    statement = _statement(
        [
            ("Caja", "262,169,762", False),
            ("Bancos", "1", False),
            ("Total Activo", "262,169,763", True),
            ("Proveedores", "262,169,162", False),
            ("Acreedores", "1", False),
            ("Total Pasivo", "262,169,163", True),
        ]
    )
    statement.rows["seccion"] = ["Activo"] * 3 + ["Pasivo"] * 3
    report = validate(statement, "sintetico")
    assert report.cuadre_global == "2019: NO cuadra"
