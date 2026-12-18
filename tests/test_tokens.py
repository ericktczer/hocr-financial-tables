"""Pruebas de F1 (fusión de piezas) y F2 (clasificación y normalización)."""

import pandas as pd
import pytest

from hocr_tables.parser import add_geometry, merge_fragments
from hocr_tables.tokens import CURRENCY_NOISE, NOTE, NUM, classify_tokens, parse_amount


@pytest.mark.parametrize(
    ("raw", "decimals", "expected"),
    [
        # Separadores de miles corruptos (sección 2.3 del enunciado).
        ("166.380", 0, 166_380),
        ("2.667 111", 0, 2_667_111),
        ("7 005.560", 0, 7_005_560),
        ("16 331464", 0, 16_331_464),
        ("360.595", 0, 360_595),
        ("1965 387", 0, 1_965_387),
        ("63 900 381", 0, 63_900_381),
        # Ceros escritos con guiones.
        ("0-", 0, 0),
        ("—0—", 0, 0),
        ("-0-", 0, 0),
        # Negativos.
        ("(57,519)", 0, -57_519),
        ("-$ 342,774.40", 2, -342_774.40),
        ("-342,774.40", 2, -342_774.40),
        # Montos con centavos y $ pegado.
        ("1,272,563.60", 2, 1_272_563.60),
        ("$ 112,815,960.80", 2, 112_815_960.80),
        ("24'756,074.00", 2, 24_756_074.00),
        ("101,606", 0, 101_606),
    ],
)
def test_parse_amount(raw: str, decimals: int, expected: float) -> None:
    """Cada caso de ruido conocido se normaliza al valor del PDF."""
    assert parse_amount(raw, decimals).value == pytest.approx(expected)


def test_parse_amount_marks_ambiguous_leading_group() -> None:
    """Un grupo inicial de 4 dígitos admite varias lecturas; F6 decide."""
    parsed = parse_amount("1965 387", 0)
    assert parsed.ambiguous
    assert parsed.candidates[0] == 1_965_387
    assert 965_387 in parsed.candidates


@pytest.mark.parametrize("raw", ["DEPOSITOS", "Nota", "", "$"])
def test_parse_amount_rejects_non_amounts(raw: str) -> None:
    """Lo que no es monto devuelve ``None``."""
    assert parse_amount(raw).value is None


def _words(rows: list[tuple]) -> pd.DataFrame:
    """Construye un DataFrame de palabras a partir de ``(texto, x0, y0, x1, y1, inv)``."""
    frame = pd.DataFrame(rows, columns=["text", "x0", "y0", "x1", "y1", "bbox_invertida"]).assign(
        line_id="l", block_id="b", word_id=lambda df: [f"w{i}" for i in range(len(df))]
    )
    return add_geometry(frame)


def test_currency_noise_uses_geometry() -> None:
    """``69`` con ancho de dígito es número; ``69`` angosto o invertido es un ``$``."""
    words = _words(
        [
            ("101,606", 1745, 778, 1877, 806, False),
            ("2,996,485", 1710, 826, 1876, 860, False),
            ("69", 2013, 882, 2044, 910, False),  # inicio legítimo de 69 902 517
            ("69", 1578, 1100, 1594, 1130, True),  # $ con bbox invertida
            ("EA", 1584, 773, 1602, 806, False),  # $ angosto
            ("$", 1960, 777, 1982, 805, False),
        ]
    )
    categories = classify_tokens(words)["categoria"].tolist()
    assert categories == [NUM, NUM, NUM, CURRENCY_NOISE, CURRENCY_NOISE, CURRENCY_NOISE]


@pytest.mark.parametrize("reading", ["$", "EA", "SA", "S", "ES", "69", "555", "5959", "6999"])
@pytest.mark.parametrize("shape", ["invertida", "angosta"])
def test_every_known_dollar_misreading_is_noise(reading: str, shape: str) -> None:
    """Todas las lecturas del ``$`` de la sección 2.3, con caja invertida o angosta."""
    inverted = shape == "invertida"
    # Angosta: 8 px por carácter, frente a ~19 px por dígito de los montos reales.
    width = 8 * len(reading)
    words = _words(
        [
            ("101,606", 1745, 778, 1877, 806, False),
            ("2,996,485", 1710, 826, 1876, 860, False),
            (reading, 1600, 900, 1600 + width, 930, inverted),
        ]
    )
    assert classify_tokens(words)["categoria"].tolist()[-1] == CURRENCY_NOISE


def test_merge_split_number_and_not_neighbour_label() -> None:
    """Las piezas de un monto se unen; la etiqueta del panel vecino no."""
    words = _words(
        [
            ("63", 1690, 868, 1722, 896, False),
            ("900", 1730, 868, 1782, 896, False),
            ("381", 1790, 868, 1841, 896, False),
            ("1,272,563.60", 1603, 1380, 1749, 1408, False),
            ("DEPOSITOS", 1771, 1380, 1931, 1408, False),
        ]
    )
    texts = sorted(merge_fragments(words)["text"])
    assert texts == ["1,272,563.60", "63 900 381", "DEPOSITOS"]


def test_merge_parentheses_sign_and_note() -> None:
    """Paréntesis, signo ``-`` separado por un ``$`` y ``(Nota N)`` se reconstruyen."""
    words = _words(
        [
            ("(", 1749, 2645, 1764, 2678, False),
            ("57,519", 1762, 2647, 1876, 2676, False),
            (")", 1878, 2645, 1891, 2678, False),
            ("-", 961, 1032, 972, 1055, False),
            ("$", 969, 1032, 985, 1055, False),
            ("342,774.40", 1039, 1035, 1164, 1057, False),
            ("(", 1383, 826, 1396, 855, False),
            ("Nota", 1390, 826, 1468, 855, False),
            ("4", 1480, 826, 1499, 855, False),
            (")", 1498, 826, 1511, 855, False),
        ]
    )
    merged = classify_tokens(merge_fragments(words))
    by_text = dict(zip(merged["text"], merged["categoria"], strict=True))
    assert by_text["(57,519)"] == NUM
    assert by_text["-342,774.40"] == NUM
    assert by_text["(Nota 4)"] == NOTE
