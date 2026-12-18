"""F2. Clasificación de tokens y normalización de montos.

Las categorías son ``NUM`` (monto), ``YEAR`` (año de encabezado), ``NOTE``
(referencia ``(Nota X)``), ``CURRENCY_NOISE`` (un ``$`` o su mala lectura) y
``TEXT`` (todo lo demás).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NUM = "NUM"
YEAR = "YEAR"
NOTE = "NOTE"
CURRENCY_NOISE = "CURRENCY_NOISE"
TEXT = "TEXT"

# Lecturas erróneas del signo $ observadas en el OCR. Solo se tratan como ruido
# si además la geometría lo confirma (ver classify_tokens): "69" también puede
# ser el inicio legítimo de un monto partido, como "69 902 517".
_CURRENCY_READINGS = re.compile(r"^(\$|EA|SA|S|ES|69|555|5959|6999|\$\$)$")
_ZERO_RE = re.compile(r"^[-—–]*\s*0\s*[-—–]+$|^[-—–]+\s*0\s*[-—–]*$")
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")
_NOTE_RE = re.compile(r"^\(?notas?\s+[\w ,y]+\)?$")
_AMOUNT_CHARS_RE = re.compile(r"^[-—–(]*\$?\s*[\d][\d.,' ]*\)?$")


@dataclass(frozen=True)
class ParsedAmount:
    """Resultado de normalizar el texto de un monto.

    Attributes:
        value: Valor elegido (la interpretación más probable), o ``None``.
        ambiguous: ``True`` si el texto admite más de una lectura.
        candidates: Todas las lecturas posibles, la elegida primero.
    """

    value: float | None
    ambiguous: bool = False
    candidates: tuple[float, ...] = field(default_factory=tuple)


def parse_amount(raw: str, decimals: int = 0) -> ParsedAmount:
    """Convierte el texto de un monto en número.

    Reglas:
      * Comas, puntos, espacios y apóstrofos se aceptan como separadores de miles.
      * ``decimals`` es el patrón del documento (0 para montos enteros, 2 para
        montos con centavos). Un separador seguido de exactamente ``decimals``
        dígitos al final se interpreta como punto decimal.
      * Paréntesis o un ``-`` inicial (también ``-$``) indican negativo.
      * ``0-``, ``-0-`` y ``—0—`` valen cero.
      * Si los grupos de dígitos no siguen el patrón de miles (p. ej. ``166.380``
        con ``decimals=2``), el resultado se marca ambiguo y se guardan las
        lecturas candidatas para que la validación contable decida.

    Args:
        raw: Texto tal como lo leyó el OCR.
        decimals: Número de decimales esperado en el documento.

    Returns:
        Un :class:`ParsedAmount`. ``value`` es ``None`` si el texto no es un monto.
    """
    text = raw.strip()
    if _ZERO_RE.match(text):
        return ParsedAmount(0.0, candidates=(0.0,))

    negative = text.startswith(("(", "-", "—", "–")) or text.endswith(")")
    body = re.sub(r"[()$\s\-—–]", " ", text).strip()
    if not body or not re.search(r"\d", body):
        return ParsedAmount(None)

    groups = [group for group in re.split(r"[.,' ]+", body) if group]
    separators = re.findall(r"[.,' ]+", body)
    if not all(group.isdigit() for group in groups):
        return ParsedAmount(None)

    candidates = _interpretations(groups, separators, decimals)
    if not candidates:
        return ParsedAmount(None)
    sign = -1.0 if negative else 1.0
    signed = tuple(sign * candidate for candidate in candidates)
    return ParsedAmount(signed[0], ambiguous=len(signed) > 1, candidates=signed)


def _interpretations(groups: list[str], separators: list[str], decimals: int) -> list[float]:
    """Genera las lecturas posibles de una secuencia de grupos de dígitos.

    La primera lectura es la preferida: todos los separadores son de miles,
    salvo el último si va seguido de exactamente ``decimals`` dígitos.
    """
    integer_groups = groups
    fraction = ""
    if decimals and len(groups) > 1 and len(groups[-1]) == decimals:
        integer_groups, fraction = groups[:-1], groups[-1]

    readings: list[float] = []
    well_formed = all(len(group) == 3 for group in integer_groups[1:]) and (
        1 <= len(integer_groups[0]) <= 3 or len(integer_groups) == 1
    )
    preferred = float("".join(integer_groups) + ("." + fraction if fraction else ""))
    readings.append(preferred)

    if decimals and not fraction and len(groups) > 1:
        # El documento lleva centavos pero este token no: quizá el OCR perdió
        # dígitos o confundió el separador decimal.
        well_formed = False
    if decimals and not well_formed and len(groups) > 1 and separators:
        # Lectura alternativa: el último separador era decimal.
        alternative = float("".join(groups[:-1]) + "." + groups[-1])
        if alternative not in readings:
            readings.append(alternative)
    if decimals == 0 and len(groups) > 1 and len(groups[-1]) == 3 and not well_formed:
        # Un grupo inicial largo (p. ej. "1965 387") puede tener un dígito de más.
        for drop in range(len(groups[0])):
            trimmed = groups[0][:drop] + groups[0][drop + 1 :]
            if trimmed and 1 <= len(trimmed) <= 3:
                value = float(trimmed + "".join(groups[1:]))
                if value not in readings:
                    readings.append(value)
    return readings


def infer_decimals(texts: pd.Series) -> int:
    """Deduce si los montos del documento llevan centavos.

    Args:
        texts: Textos de los tokens ``NUM``.

    Returns:
        2 si la mayoría de los montos con separadores termina en ``.dd`` o
        ``,dd``; 0 en otro caso.
    """
    with_separator = texts[texts.str.contains(r"\d[.,' ]\d", regex=True)]
    if with_separator.empty:
        return 0
    with_cents = with_separator.str.contains(r"[.,]\d{2}\)?$", regex=True)
    return 2 if with_cents.mean() > 0.5 else 0


def classify_tokens(words: pd.DataFrame) -> pd.DataFrame:
    """Asigna una categoría a cada palabra.

    ``CURRENCY_NOISE`` combina texto y geometría: el token debe parecer un ``$``
    (regex de lecturas erróneas conocidas) y además ser ``$`` literal, tener la
    bbox invertida o ser mucho más angosto por carácter que los dígitos del
    propio documento (menos del 60 % de la mediana). Así ``69`` en
    ``69 902 517`` sigue siendo número: su ancho por carácter es el de un dígito.

    Args:
        words: Palabras con geometría (salida de F1).

    Returns:
        Copia de ``words`` con la columna ``categoria``.
    """
    classified = words.copy()
    text = classified["text"].astype(str)
    char_count = text.str.len().clip(lower=1)
    width_per_char = classified["w"] / char_count
    numeric_like = text.str.fullmatch(r"[\d.,]{3,}")
    digit_width = float(width_per_char[numeric_like].median()) if numeric_like.any() else 0.0

    looks_like_currency = text.str.fullmatch(_CURRENCY_READINGS.pattern)
    narrow = width_per_char < 0.6 * digit_width
    is_currency = looks_like_currency & ((text == "$") | classified["bbox_invertida"] | narrow)

    is_note = text.str.fullmatch(_NOTE_RE.pattern, case=False)
    is_year = text.str.fullmatch(_YEAR_RE.pattern)
    is_amount = text.map(
        lambda value: bool(_AMOUNT_CHARS_RE.match(value)) or bool(_ZERO_RE.match(value))
    )

    categories = np.select(
        [is_currency, is_note, is_year, is_amount],
        [CURRENCY_NOISE, NOTE, YEAR, NUM],
        default=TEXT,
    )
    classified["categoria"] = categories
    return classified


def resolve_combinations(
    candidate_lists: list[tuple[float, ...]], limit: int = 4096
) -> Iterator[tuple[float, ...]]:
    """Itera sobre las combinaciones de lecturas candidatas, con un tope.

    Args:
        candidate_lists: Una tupla de candidatas por token.
        limit: Máximo de combinaciones a generar.

    Yields:
        Tuplas con un valor por token, en el orden del producto cartesiano.
    """
    yield from itertools.islice(itertools.product(*candidate_lists), limit)


# Pares de dígitos que el OCR confunde por su forma (trazos cerrados o curvas
# parecidas en tipografías impresas). Es conocimiento general del OCR, no de un
# archivo: sirve para decidir si una corrección es plausible como error de lectura.
OCR_DIGIT_CONFUSIONS = frozenset(
    frozenset(pair) for pair in ("06", "08", "09", "17", "38", "56", "58", "68", "89")
)


def confusable_readings(value: float, decimals: int = 0) -> tuple[float, ...]:
    """Valores que difieren de ``value`` en un dígito confundible por el OCR.

    Args:
        value: Monto leído (con su signo).
        decimals: Decimales del documento.

    Returns:
        Las lecturas alternativas, con el mismo signo, sin repetir el original.
    """
    digits = f"{abs(value):.{decimals}f}".replace(".", "")
    sign = -1.0 if value < 0 else 1.0
    readings = []
    for position, digit in enumerate(digits):
        for pair in OCR_DIGIT_CONFUSIONS:
            if digit not in pair:
                continue
            (other,) = pair - {digit}
            if position == 0 and other == "0" and len(digits) > 1:
                continue  # Un cero a la izquierda no se imprime: no es una lectura.
            swapped = digits[:position] + other + digits[position + 1 :]
            readings.append(sign * int(swapped) / 10**decimals)
    return tuple(dict.fromkeys(readings))


def is_plausible_misreading(read: float, proposed: float, decimals: int = 0) -> bool:
    """¿Se explica ``proposed`` como un dígito confundido al leer ``read``?"""
    tolerance = 0.5 / 10**decimals
    return any(
        abs(proposed - reading) < tolerance for reading in confusable_readings(read, decimals)
    )
