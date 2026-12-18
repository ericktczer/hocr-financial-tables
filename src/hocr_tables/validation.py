"""F6. Validación contable y autocorrección por checksum.

Identidades que se verifican:

* **Regla 1, misma columna:** cada total es la suma de un bloque contiguo de
  montos de arriba en su columna. Se lleva una pila de "pendientes" por columna;
  el total cuadra si coincide con la suma de los últimos k (k ≥ 2), que se
  reemplazan por el total. Así "Total Activo" se compara contra subtotales.
* **Regla 1, entre columnas** (tablas sin años, como 1E): un monto de una
  columna de subtotales es la suma de los montos de columnas más profundas en
  un bloque contiguo que termina en su renglón (subtotal al pie) o que empieza
  en él (subtotal al encabezado). El bloque se corta donde aparece otro monto
  de la misma columna.
* **Regla 2, cuadre global:** total del activo = total del pasivo y capital,
  cuando el documento trae ambos lados.

Autocorrección: si un bloque no cuadra y contiene montos con varias lecturas
(``ambiguo``), se prueban las combinaciones de lecturas y se acepta la primera
que cuadra, priorizando la que cambia menos montos. Lo que no se resuelve
queda como ``no_cuadra``; nunca se rellena.
"""

from __future__ import annotations

import itertools
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from hocr_tables.structure import Statement

logger = logging.getLogger(__name__)

VALIDATED = "validado"
FAILED = "no_cuadra"
UNCHECKED = "sin_validar"
MAX_COMBINATIONS = 4096
LLM_WINDOW = 12  # Montos de arriba que se mandan al revisor LLM, como máximo.

_ASSETS_RE = re.compile(r"^activo", re.IGNORECASE)
_LIABILITIES_RE = re.compile(r"^pasivo", re.IGNORECASE)


@dataclass
class Correction:
    """Un monto cambiado por la validación."""

    concepto: str
    columna: str
    valor_raw: str
    antes: float
    despues: float
    metodo: str
    identidad: str


@dataclass
class ValidationReport:
    """Resumen de F6 para un archivo."""

    archivo: str
    renglones: int
    montos: int
    validados: int
    identidades_ok: list[str] = field(default_factory=list)
    identidades_fallidas: list[str] = field(default_factory=list)
    correcciones: list[Correction] = field(default_factory=list)
    ambiguos_resueltos: list[str] = field(default_factory=list)
    llm_revisiones: list[str] = field(default_factory=list)
    cuadre_global: str = "no aplica"

    @property
    def porcentaje_validado(self) -> float:
        """Porcentaje de montos que participan en al menos una identidad que cuadra."""
        return 100.0 * self.validados / self.montos if self.montos else 0.0

    def to_markdown(self) -> str:
        """Reporte legible por archivo."""
        lines = [
            f"# Reporte de validación: {self.archivo}",
            "",
            "| Métrica | Valor |",
            "|---|---|",
            f"| Renglones | {self.renglones} |",
            f"| Montos | {self.montos} |",
            f"| Montos validados por alguna identidad | {self.validados} "
            f"({self.porcentaje_validado:.1f} %) |",
            f"| Identidades que cuadran | {len(self.identidades_ok)} |",
            f"| Identidades que no cuadran | {len(self.identidades_fallidas)} |",
            f"| Correcciones automáticas | {len(self.correcciones)} |",
            f"| Cuadre global (activo = pasivo + capital) | {self.cuadre_global} |",
            "",
            "## Correcciones",
            "",
        ]
        if self.correcciones:
            lines += [
                "| Concepto | Columna | Texto OCR | Antes | Después | Método |",
                "|---|---|---|---:|---:|---|",
            ]
            lines += [
                f"| {c.concepto} | {c.columna} | `{c.valor_raw}` | {c.antes:,.2f} | "
                f"{c.despues:,.2f} | {c.metodo} |"
                for c in self.correcciones
            ]
        else:
            lines.append("Ninguna.")
        lines += ["", "## Lecturas ambiguas confirmadas por una identidad", ""]
        lines += [f"- {item}" for item in self.ambiguos_resueltos] or ["Ninguna."]
        lines += ["", "## Revisiones del LLM (solo bloques que no cuadraban)", ""]
        lines += [f"- {item}" for item in self.llm_revisiones] or ["Ninguna."]
        lines += ["", "## Pendientes (no cuadran)", ""]
        lines += [f"- {item}" for item in self.identidades_fallidas] or ["Ninguno."]
        lines += ["", "## Identidades verificadas", ""]
        lines += [f"- {item}" for item in self.identidades_ok]
        return "\n".join(lines) + "\n"


def validate(
    statement: Statement,
    file_name: str = "",
    reviewer: Callable[[list, str], object] | None = None,
) -> ValidationReport:
    """Valida el estado y aplica autocorrecciones in situ.

    Agrega a ``statement.cells`` las columnas ``validacion``, ``corregido`` y
    ``metodo_correccion``.

    Args:
        statement: Salida de F5.
        file_name: Nombre del archivo, para el reporte.
        reviewer: Revisor opcional (``llm.review_block``) que se invoca solo con
            los bloques que no cuadran ni con la autocorrección por checksum.
            Su propuesta se vuelve a validar aquí y solo se acepta si cuadra.

    Returns:
        El :class:`ValidationReport` del archivo.
    """
    cells = statement.cells
    cells["valor_original"] = cells["valor"]
    cells["validacion"] = UNCHECKED
    cells["corregido"] = False
    cells["metodo_correccion"] = ""
    report = ValidationReport(
        archivo=file_name,
        renglones=len(statement.rows),
        montos=len(cells),
        validados=0,
    )
    validator = _Validator(statement, report, reviewer)
    validator.run()

    report.validados = int((cells["validacion"] == VALIDATED).sum())
    report.cuadre_global = _global_balance(statement, report)
    logger.info(
        "%s: %.1f %% de montos validados, %d correcciones, %d pendientes",
        file_name,
        report.porcentaje_validado,
        len(report.correcciones),
        len(report.identidades_fallidas),
    )
    return report


def write_report(report: ValidationReport, path: str | Path) -> Path:
    """Escribe el reporte en Markdown."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.to_markdown(), encoding="utf-8")
    return output


@dataclass
class _Entry:
    """Un monto que participa en las identidades."""

    cell: int
    candidates: tuple[float, ...]
    sign: float

    @property
    def options(self) -> tuple[float, ...]:
        """Contribuciones posibles a una suma, con el signo contable aplicado."""
        return tuple(self.sign * value for value in self.candidates)


class _Validator:
    """Recorre los renglones en orden de lectura y evalúa las identidades."""

    def __init__(
        self,
        statement: Statement,
        report: ValidationReport,
        reviewer: Callable[[list, str], object] | None = None,
    ) -> None:
        self.reviewer = reviewer
        self.statement = statement
        self.cells = statement.cells
        self.report = report
        self.tolerance = statement.tolerance + 1e-6
        order = statement.rows.sort_values(["panel_index", "yc"])
        self.rows = order.reset_index(drop=True)
        self.concepts = dict(zip(self.rows["row_id"], self.rows["concepto"], strict=True))

    def run(self) -> None:
        """Evalúa la regla 1 en cada panel."""
        for _, panel_rows in self.rows.groupby("panel_index", sort=True):
            self._cross_column(panel_rows)
            self._same_column(panel_rows)

    # Regla 1, misma columna -------------------------------------------------

    def _same_column(self, panel_rows: pd.DataFrame) -> None:
        pending: dict[str, list[_Entry]] = {}
        # Se relee es_total: la regla entre columnas pudo marcar subtotales nuevos.
        panel_rows = self.rows.loc[panel_rows.index]
        for _, row in panel_rows.iterrows():
            for cell_index in self._cells_of(row["row_id"]):
                column = self.cells.at[cell_index, "columna"]
                entry = self._entry(cell_index, row)
                stack = pending.setdefault(column, [])
                if row["es_total"]:
                    size = self._close_block(stack, entry, row, column)
                    if size:
                        del stack[-size:]
                stack.append(entry)

    def _close_block(self, stack: list[_Entry], total: _Entry, row: pd.Series, column: str) -> int:
        """Busca el menor bloque al final de la pila que sume el total; 0 si no hay."""
        for size in range(2, len(stack) + 1):
            block = stack[-size:]
            solution = _solve(block, total, self.tolerance)
            if solution is not None:
                self._accept(block, total, solution, f"{row['concepto']} [{column}]")
                return size
        if self.reviewer is not None and self.cells.at[total.cell, "validacion"] != VALIDATED:
            size = self._llm_review(stack, total, row, column)
            if size:
                return size
        if self.cells.at[total.cell, "validacion"] != VALIDATED:
            self._fail(
                total, f"{row['concepto']} [{column}]: no es la suma de los montos de arriba"
            )
        return 0

    # Regla 1, entre columnas ------------------------------------------------

    def _cross_column(self, panel_rows: pd.DataFrame) -> None:
        panel_cells = self.cells[self.cells["row_id"].isin(panel_rows["row_id"])]
        depths = panel_cells["profundidad"].dropna()
        if depths.empty or depths.nunique() < 2:
            return
        positions = {row_id: position for position, row_id in enumerate(panel_rows["row_id"])}
        for cell_index in panel_cells.index:
            depth = self.cells.at[cell_index, "profundidad"]
            if pd.isna(depth) or depth >= depths.max():
                continue
            self._check_block(cell_index, int(depth), panel_rows, panel_cells, positions)

    def _check_block(self, cell_index, depth, panel_rows, panel_cells, positions) -> None:
        own_position = positions[self.cells.at[cell_index, "row_id"]]
        same_depth_positions = sorted(
            positions[row_id]
            for row_id in panel_cells.loc[panel_cells["profundidad"] == depth, "row_id"]
            if row_id != self.cells.at[cell_index, "row_id"]
        )
        previous = max((p for p in same_depth_positions if p < own_position), default=-1)
        following = min(
            (p for p in same_depth_positions if p > own_position), default=len(panel_rows)
        )
        row = panel_rows.iloc[own_position]
        total = self._entry(cell_index, row)
        column = self.cells.at[cell_index, "columna"]
        label = f"{row['concepto']} [{column}]"
        # Primero el bloque que termina en el renglón (subtotal al pie), luego el
        # que empieza en él (subtotal en el encabezado del bloque).
        for start, stop, where in (
            (previous + 1, own_position + 1, "al pie"),
            (own_position, following, "en el encabezado"),
        ):
            block = self._deeper_entries(panel_rows.iloc[start:stop], panel_cells, depth)
            if not block:
                continue
            solution = _solve(block, total, self.tolerance, minimum=1)
            if solution is not None:
                self._accept(block, total, solution, f"{label} (subtotal {where})")
                # Un monto que resulta ser la suma de su detalle es un subtotal.
                for frame in (self.rows, self.statement.rows):
                    frame.loc[frame["row_id"] == row["row_id"], "es_total"] = True
                return
        # Si no cuadra con ningún bloque, es una cuenta sin detalle (p. ej.
        # EFECTIVO): no es un error. Los totales se evalúan en la misma columna.

    def _deeper_entries(self, rows: pd.DataFrame, panel_cells: pd.DataFrame, depth: int):
        entries = []
        for _, row in rows.iterrows():
            for cell_index in self._cells_of(row["row_id"]):
                if panel_cells.at[cell_index, "profundidad"] > depth:
                    entries.append(self._entry(cell_index, row))
        return entries

    # Utilidades -------------------------------------------------------------

    def _cells_of(self, row_id: str) -> list[int]:
        return self.cells.index[self.cells["row_id"] == row_id].tolist()

    def _entry(self, cell_index: int, row: pd.Series) -> _Entry:
        candidates = self.cells.at[cell_index, "candidatas"] or (
            self.cells.at[cell_index, "valor"],
        )
        if self.cells.at[cell_index, "validacion"] == VALIDATED:
            candidates = (self.cells.at[cell_index, "valor"],)
        resta = bool(row["resta"]) and candidates[0] > 0
        return _Entry(cell=cell_index, candidates=tuple(candidates), sign=-1.0 if resta else 1.0)

    def _llm_review(self, stack: list[_Entry], total: _Entry, row: pd.Series, column: str) -> int:
        """Pide al revisor LLM una propuesta y la acepta solo si cuadra.

        Se manda únicamente el bloque cercano (hasta ``LLM_WINDOW`` montos de
        arriba y el total), nunca el documento.

        Returns:
            El tamaño del bloque que cuadró con la propuesta, o 0.
        """
        from hocr_tables.llm import BlockToken

        window = stack[-LLM_WINDOW:]
        entries = [*window, total]
        tokens = [
            BlockToken(
                indice=position,
                concepto=str(self.concepts[self.cells.at[entry.cell, "row_id"]]),
                texto_ocr=str(self.cells.at[entry.cell, "valor_raw"]),
                valor_leido=float(entry.candidates[0]),
                bbox=str(self.cells.at[entry.cell, "bbox"]),
                es_total=entry is total,
            )
            for position, entry in enumerate(entries)
        ]
        subtractions = [str(i) for i, entry in enumerate(window) if entry.sign < 0]
        # La aritmética la hace el código: el LLM solo juzga qué lectura es plausible.
        total_value = float(total.candidates[0])
        difference_lines = []
        for size in range(2, len(window) + 1):
            block_sum = sum(entry.sign * entry.candidates[0] for entry in window[-size:])
            difference_lines.append(
                f"- k={size} (índices {len(window) - size} a {len(window) - 1}): suma "
                f"{block_sum:,.2f}, diferencia (total menos suma) = {total_value - block_sum:,.2f}"
            )
        differences = "\n".join(difference_lines)
        context = (
            f"El total '{row['concepto']}' (columna {column}, índice {len(window)}) debería "
            f"ser igual a la suma de los últimos k montos anteriores (k ≥ 2, contiguos, "
            f"terminando en el índice {len(window) - 1}), con tolerancia de "
            f"{self.statement.tolerance}. "
            + (f"Los índices {', '.join(subtractions)} se restan. " if subtractions else "")
            + "Hoy no cuadra con ninguna k. Sumas ya calculadas (son exactas, no las "
            "recalcules):\n" + differences
        )
        proposal = self.reviewer(tokens, context)
        identity = f"{row['concepto']} [{column}]"
        if proposal is None:
            self.report.llm_revisiones.append(
                f"{identity}: el LLM no estuvo disponible (sin API key o falló la llamada)"
            )
            return 0
        if not proposal.correcciones:
            self.report.llm_revisiones.append(f"{identity}: el LLM no propuso corrección")
            return 0

        proposed = {item.indice: item for item in proposal.correcciones}
        revised = [
            _Entry(entry.cell, (proposed[i].valor_propuesto,), entry.sign)
            if i in proposed
            else entry
            for i, entry in enumerate(entries)
        ]
        revised_block, revised_total = revised[:-1], revised[-1]
        for size in range(2, len(revised_block) + 1):
            solution = _solve(revised_block[-size:], revised_total, self.tolerance)
            if solution is not None:
                reasons = "; ".join(
                    f"{tokens[i].texto_ocr} → {item.valor_propuesto:,.2f}: {item.justificacion}"
                    for i, item in proposed.items()
                )
                self._accept(
                    revised_block[-size:],
                    revised_total,
                    solution,
                    f"{identity} (propuesta LLM re-validada: {reasons})",
                    correction_method="llm",
                )
                self.report.llm_revisiones.append(f"{identity}: propuesta ACEPTADA ({reasons})")
                return size

        for index in proposed:
            if index < len(entries):
                self.cells.at[entries[index].cell, "metodo_correccion"] = "llm_rechazado"
        self.report.llm_revisiones.append(
            f"{identity}: propuesta RECHAZADA, no cuadra al re-validar "
            f"({', '.join(f'{p.valor_propuesto:,.2f}' for p in proposed.values())})"
        )
        return 0

    def _accept(
        self, block, total, solution, identity: str, correction_method: str = "checksum"
    ) -> None:
        """Marca el bloque como validado y registra los montos que cambiaron."""
        chosen = [*solution[0], solution[1]]
        for entry, value in zip([*block, total], chosen, strict=True):
            original = self.cells.at[entry.cell, "valor"]
            already_validated = self.cells.at[entry.cell, "validacion"] == VALIDATED
            if self.cells.at[entry.cell, "ambiguo"] and not already_validated:
                options = ", ".join(f"{option:,.0f}" for option in entry.candidates)
                self.report.ambiguos_resueltos.append(
                    f"{self.concepts[self.cells.at[entry.cell, 'row_id']]} "
                    f"[{self.cells.at[entry.cell, 'columna']}]: "
                    f"`{self.cells.at[entry.cell, 'valor_raw']}` → {value:,.2f} "
                    f"(candidatas: {options}; identidad: {identity})"
                )
            if abs(value - original) > 1e-9:
                self.cells.at[entry.cell, "valor"] = value
                self.cells.at[entry.cell, "corregido"] = True
                self.cells.at[entry.cell, "metodo_correccion"] = correction_method
                self.report.correcciones.append(
                    Correction(
                        concepto=self.concepts[self.cells.at[entry.cell, "row_id"]],
                        columna=self.cells.at[entry.cell, "columna"],
                        valor_raw=self.cells.at[entry.cell, "valor_raw"],
                        antes=original,
                        despues=value,
                        metodo=correction_method,
                        identidad=identity,
                    )
                )
            self.cells.at[entry.cell, "validacion"] = VALIDATED
        self.report.identidades_ok.append(identity)
        if identity in self.report.identidades_fallidas:
            self.report.identidades_fallidas.remove(identity)

    def _fail(self, total: _Entry, message: str) -> None:
        if self.cells.at[total.cell, "validacion"] != VALIDATED:
            self.cells.at[total.cell, "validacion"] = FAILED
            self.report.identidades_fallidas.append(message)


def _solve(
    block: list[_Entry], total: _Entry, tolerance: float, minimum: int = 2
) -> tuple[tuple[float, ...], float] | None:
    """Busca lecturas del bloque y del total que cumplan suma(bloque) = total.

    Prueba primero las lecturas preferidas y después las combinaciones que
    cambian menos montos.

    Returns:
        ``(valores_del_bloque_sin_signo, valor_total)`` o ``None``.
    """
    if len(block) < minimum:
        return None
    entries = [*block, total]
    preferred = [entry.candidates[0] for entry in entries]
    ambiguous = [i for i, entry in enumerate(entries) if len(entry.candidates) > 1]
    for changes in range(len(ambiguous) + 1):
        for subset in itertools.combinations(ambiguous, changes):
            alternatives = [entries[i].candidates[1:] for i in subset]
            for count, picks in enumerate(itertools.product(*alternatives)):
                if count >= MAX_COMBINATIONS:
                    break
                values = list(preferred)
                for i, pick in zip(subset, picks, strict=True):
                    values[i] = pick
                contribution = sum(
                    entry.sign * value for entry, value in zip(block, values[:-1], strict=True)
                )
                if abs(contribution - values[-1]) <= tolerance:
                    return tuple(values[:-1]), values[-1]
    return None


def _global_balance(statement: Statement, report: ValidationReport) -> str:
    """Regla 2: total del activo = total del pasivo y capital, por columna."""
    totals = statement.rows[statement.rows["es_total"]]
    roots = totals["seccion"].str.split(" > ").str[0]
    assets = totals[roots.str.match(_ASSETS_RE)]
    liabilities = totals[roots.str.match(_LIABILITIES_RE)]
    if assets.empty or liabilities.empty:
        return "no aplica: el documento solo trae un lado del balance"

    cells = statement.cells
    asset_cells = cells[cells["row_id"] == assets.iloc[-1]["row_id"]]
    liability_cells = cells[cells["row_id"] == liabilities.iloc[-1]["row_id"]]
    results = []
    for _, asset in asset_cells.iterrows():
        match = liability_cells[liability_cells["columna"] == asset["columna"]]
        if match.empty:
            continue
        other = match.iloc[0]
        ok = bool(np.isclose(asset["valor"], other["valor"], atol=statement.tolerance))
        identity = (
            f"Cuadre global [{asset['columna']}]: {assets.iloc[-1]['concepto']} "
            f"= {liabilities.iloc[-1]['concepto']} ({asset['valor']:,.2f})"
        )
        (report.identidades_ok if ok else report.identidades_fallidas).append(identity)
        if ok:
            cells.loc[[asset.name, other.name], "validacion"] = VALIDATED
        results.append(f"{asset['columna']}: {'cuadra' if ok else 'NO cuadra'}")
    return "; ".join(results) if results else "no aplica"
