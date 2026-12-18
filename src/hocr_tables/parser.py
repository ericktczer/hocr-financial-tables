"""F1. Parseo de un archivo hOCR a un DataFrame de palabras.

El hOCR de Google Document AI trae ``ocr_line`` y ``ocrx_word`` como elementos
hermanos y las líneas no vienen en orden de lectura, así que se trabaja solo con
las palabras y su bounding box; el orden se reconstruye después con geometría.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

logger = logging.getLogger(__name__)

_BBOX_RE = re.compile(r"bbox\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)")
_HTML_NS = "{http://www.w3.org/1999/xhtml}"

# Pieza inicial de un monto: dígitos con separadores, p. ej. "4", "1965", "2.667".
_NUMBER_HEAD_RE = re.compile(r"^\d[\d.,']*$")
# Pieza de continuación: uno o más grupos de miles, con o sin separador interno
# ("580", "005.560", "331464"). Exigir grupos de 3 evita absorber texto vecino.
_NUMBER_TAIL_RE = re.compile(r"^\d{3}(?:[.,']?\d{3})*(?:[.,]\d{2})?$")
_SIGN_TOKENS = {"(", "-", "—", "–", "-$"}
_CURRENCY_TOKENS_RE = re.compile(r"^\$+$")


@dataclass(frozen=True)
class Page:
    """Dimensiones de la página y su orientación."""

    width: int
    height: int

    @property
    def is_landscape(self) -> bool:
        """Indica si la página es horizontal (más ancha que alta)."""
        return self.width > self.height


def read_hocr(hocr_path: str | Path) -> tuple[pd.DataFrame, Page]:
    """Lee un archivo hOCR y devuelve sus palabras con geometría.

    Las bounding boxes invertidas (``x0 > x1`` o ``y0 > y1``) se normalizan con
    min/max y quedan marcadas en ``bbox_invertida``: en estos documentos es una
    señal fuerte de ruido (casi siempre un ``$`` mal leído).

    Args:
        hocr_path: Ruta al archivo ``.hocr``.

    Returns:
        Una tupla ``(words, page)``. ``words`` tiene una fila por ``ocrx_word``
        con las columnas ``word_id, text, x0, y0, x1, y1, line_id, block_id,
        bbox_invertida, xc, yc, w, h``.
    """
    root = etree.parse(str(hocr_path)).getroot()
    namespace = _HTML_NS if root.tag.startswith(_HTML_NS) else ""

    page_element = next(
        element for element in root.iter(f"{namespace}div") if element.get("class") == "ocr_page"
    )
    _, _, page_width, page_height = _parse_bbox(page_element.get("title"))
    page = Page(width=page_width, height=page_height)

    records = []
    current_line_id = None
    for element in root.iter(f"{namespace}span"):
        css_class = element.get("class")
        if css_class == "ocr_line":
            # Las palabras son hermanas de su línea: pertenecen a la última vista.
            current_line_id = element.get("id")
            continue
        if css_class != "ocrx_word":
            continue
        text = "".join(element.itertext()).strip()
        if not text:
            continue
        x0, y0, x1, y1 = _parse_bbox(element.get("title"))
        records.append(
            {
                "word_id": element.get("id"),
                "text": text,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "line_id": current_line_id,
                "block_id": _ancestor_id(element, "ocr_carea"),
            }
        )

    words = pd.DataFrame.from_records(records)
    words["bbox_invertida"] = (words["x0"] > words["x1"]) | (words["y0"] > words["y1"])
    xs = words[["x0", "x1"]].to_numpy()
    ys = words[["y0", "y1"]].to_numpy()
    words["x0"], words["x1"] = xs.min(axis=1), xs.max(axis=1)
    words["y0"], words["y1"] = ys.min(axis=1), ys.max(axis=1)
    words = add_geometry(words)

    logger.info(
        "%s: %d palabras, página %dx%d (%s), %d bboxes invertidas",
        Path(hocr_path).name,
        len(words),
        page.width,
        page.height,
        "horizontal" if page.is_landscape else "vertical",
        int(words["bbox_invertida"].sum()),
    )
    return words, page


def add_geometry(words: pd.DataFrame) -> pd.DataFrame:
    """Agrega centro, ancho y alto de cada palabra (vectorizado)."""
    words["xc"] = (words["x0"] + words["x1"]) / 2
    words["yc"] = (words["y0"] + words["y1"]) / 2
    words["w"] = words["x1"] - words["x0"]
    words["h"] = words["y1"] - words["y0"]
    return words


def merge_fragments(words: pd.DataFrame, max_gap_ratio: float = 0.6) -> pd.DataFrame:
    """Une las piezas que el OCR separó y que forman un solo token lógico.

    Tres casos, todos dentro del mismo renglón (traslape vertical ≥ 50 % de la
    altura) y con huecos relativos a la altura de la palabra:

    1. Montos partidos: ``63`` ``900`` ``381`` → ``63 900 381``. La pieza de la
       derecha debe ser un grupo de miles (``\\d{3}``, ``005.560``, ``331464``),
       así nunca se fusiona un número con la etiqueta de la columna vecina.
    2. Paréntesis y signo: ``(`` ``57,519`` ``)`` → ``(57,519)`` y
       ``-`` ``$`` ``342,774.40`` → ``-$ 342,774.40``. El signo puede estar más
       lejos (hasta 4 alturas típicas) porque entre él y el número suele ir un
       ``$``.
    3. Referencias a notas: ``(`` ``Nota`` ``4`` ``)`` → ``(Nota 4)``.

    El recorrido es sobre las palabras ordenadas por ``x0`` y cada búsqueda se
    corta en cuanto el hueco excede el umbral, así que el costo es
    O(n log n) más una ventana local por palabra.

    Args:
        words: Palabras de :func:`read_hocr`.
        max_gap_ratio: Hueco máximo entre piezas, relativo a la altura.

    Returns:
        Un DataFrame nuevo con las palabras fusionadas y la columna
        ``fusionada`` (``True`` si la palabra resulta de unir varias).
    """
    ordered = words.sort_values("x0").reset_index(drop=True)
    texts = ordered["text"].tolist()
    consumed = np.zeros(len(ordered), dtype=bool)
    merged_rows = []

    for index in range(len(ordered)):
        if consumed[index]:
            continue
        current = ordered.loc[index].to_dict()
        current["fusionada"] = False
        if texts[index].lower() in {"nota", "notas"}:
            _absorb_note(ordered, index, current, consumed, max_gap_ratio)
        elif _NUMBER_HEAD_RE.fullmatch(texts[index]):
            _absorb_right(ordered, index, current, consumed, max_gap_ratio)
        merged_rows.append(current)

    merged = pd.DataFrame.from_records(merged_rows)
    merged = _attach_signs(merged, max_gap_ratio)
    return add_geometry(merged).sort_values(["yc", "x0"]).reset_index(drop=True)


def _parse_bbox(title: str | None) -> tuple[int, int, int, int]:
    """Extrae ``(x0, y0, x1, y1)`` del atributo ``title`` de un elemento hOCR."""
    match = _BBOX_RE.search(title or "")
    if match is None:
        raise ValueError(f"Atributo title sin bbox: {title!r}")
    x0, y0, x1, y1 = (int(group) for group in match.groups())
    return x0, y0, x1, y1


def _ancestor_id(element: etree._Element, css_class: str) -> str | None:
    """Devuelve el ``id`` del ancestro más cercano con la clase indicada."""
    for ancestor in element.iterancestors():
        if ancestor.get("class") == css_class:
            return ancestor.get("id")
    return None


def _same_row(first: dict, second: pd.Series | dict) -> bool:
    """Indica si dos cajas comparten al menos la mitad de la altura menor."""
    overlap = min(first["y1"], second["y1"]) - max(first["y0"], second["y0"])
    smaller = max(min(first["y1"] - first["y0"], second["y1"] - second["y0"]), 1)
    return overlap >= 0.5 * smaller


def _right_neighbours(
    ordered: pd.DataFrame, index: int, current: dict, max_gap: float
) -> Iterator[int]:
    """Itera los vecinos a la derecha en el mismo renglón, dentro de ``max_gap``."""
    for other in range(index + 1, len(ordered)):
        candidate = ordered.loc[other]
        gap = candidate["x0"] - current["x1"]
        if candidate["x0"] - current["x1"] > max_gap:
            return
        if _same_row(current, candidate) and gap > -0.3 * max_gap:
            yield other, candidate


def _extend(current: dict, candidate: pd.Series, separator: str = " ") -> None:
    """Extiende la caja y el texto de ``current`` con ``candidate``."""
    current["text"] = f"{current['text']}{separator}{candidate['text']}"
    current["x1"] = max(current["x1"], candidate["x1"])
    current["y0"] = min(current["y0"], candidate["y0"])
    current["y1"] = max(current["y1"], candidate["y1"])
    current["bbox_invertida"] = bool(current["bbox_invertida"] or candidate["bbox_invertida"])
    current["fusionada"] = True


def _absorb_right(
    ordered: pd.DataFrame,
    index: int,
    current: dict,
    consumed: np.ndarray,
    max_gap_ratio: float,
) -> None:
    """Absorbe grupos de miles y un ``)`` de cierre a la derecha de un número."""
    height = max(current["y1"] - current["y0"], 1)
    while True:
        extended = False
        for other, candidate in _right_neighbours(ordered, index, current, max_gap_ratio * height):
            if consumed[other]:
                continue
            if _NUMBER_TAIL_RE.fullmatch(candidate["text"]):
                _extend(current, candidate)
                consumed[other] = True
                extended = True
            elif candidate["text"] == ")":
                _extend(current, candidate, separator="")
                consumed[other] = True
                return
            break
        if not extended:
            return


def _absorb_note(
    ordered: pd.DataFrame,
    index: int,
    current: dict,
    consumed: np.ndarray,
    max_gap_ratio: float,
) -> None:
    """Convierte ``Nota`` + número (+ ``)``) en un solo token ``(Nota N)``."""
    height = max(current["y1"] - current["y0"], 1)
    expected = [r"\d+[A-Za-z]?(?:[,y ]+\d+)*", r"\)"]
    for pattern in expected:
        match = None
        for other, candidate in _right_neighbours(ordered, index, current, max_gap_ratio * height):
            if not consumed[other]:
                match = (other, candidate)
                break
        if match is None or not re.fullmatch(pattern, match[1]["text"]):
            return
        _extend(current, match[1], separator="" if pattern == r"\)" else " ")
        consumed[match[0]] = True


def _attach_signs(words: pd.DataFrame, max_gap_ratio: float) -> pd.DataFrame:
    """Pega ``(`` o ``-`` sueltos al número más cercano a su derecha.

    También convierte ``(Nota N)`` cuando el ``(`` venía separado.
    """
    ordered = words.sort_values("x0").reset_index(drop=True)
    drop = np.zeros(len(ordered), dtype=bool)
    # Un guion mide pocos píxeles de alto: se usa la altura típica de una palabra.
    reference_height = float((ordered["y1"] - ordered["y0"]).median())
    for index, sign in ordered.iterrows():
        if sign["text"] not in _SIGN_TOKENS:
            continue
        current = sign.to_dict()
        for other, candidate in _right_neighbours(ordered, index, current, 4 * reference_height):
            if drop[other] or _CURRENCY_TOKENS_RE.fullmatch(candidate["text"]):
                continue
            text = candidate["text"]
            is_number = bool(re.match(r"^\$?\s*\d", text))
            is_open_note = sign["text"] == "(" and text.lower().startswith("nota")
            if is_number or is_open_note:
                prefix = "(" if sign["text"] == "(" else "-"
                ordered.loc[other, "text"] = f"{prefix}{text}"
                ordered.loc[other, "x0"] = min(candidate["x0"], sign["x0"])
                ordered.loc[other, "fusionada"] = True
                drop[index] = True
            break
    return ordered.loc[~drop].reset_index(drop=True)
