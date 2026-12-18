"""Línea de comandos: ``python -m hocr_tables data/*.hocr --out output/ [--llm] [--viz]``."""

from __future__ import annotations

import argparse
import glob
import logging
import time
from pathlib import Path

from hocr_tables.export import write_consolidated
from hocr_tables.pipeline import Result, process

logger = logging.getLogger("hocr_tables")

DEFAULT_OVERLAY_DIR = Path("docs/img")


def main(argv: list[str] | None = None) -> int:
    """Procesa uno o varios hOCR y escribe CSV, reportes y, opcionalmente, overlays.

    Además de los CSV por archivo, junta los analíticos en ``balances.csv``.

    Args:
        argv: Argumentos; por omisión, los de la línea de comandos.

    Returns:
        Código de salida: 0 si todo se procesó, 1 si algún archivo falló.
    """
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        # Las etapas internas solo informan en modo detallado.
        for stage in ("parser", "tokens", "layout", "structure", "export", "llm"):
            logging.getLogger(f"hocr_tables.{stage}").setLevel(logging.WARNING)

    paths = _expand(args.hocr)
    if not paths:
        logger.error("No se encontró ningún archivo hOCR en %s", args.hocr)
        return 1

    failures = 0
    analytic_paths = []
    for path in paths:
        start = time.perf_counter()
        try:
            result = process(path, args.out, use_llm=args.llm)
        except Exception:
            logger.exception("Falló %s", path)
            failures += 1
            continue
        elapsed = time.perf_counter() - start
        report = result.report
        logger.info(
            "%s: %d renglones, %d montos, %.1f %% validados, %d correcciones, "
            "cuadre global %s; %.2f s -> %s",
            path.name,
            report.renglones,
            report.montos,
            report.porcentaje_validado,
            len(report.correcciones),
            report.cuadre_global,
            elapsed,
            result.wide_path,
        )
        analytic_paths.append(result.analytic_path)
        if args.viz:
            _overlay(path, result, args.viz_dir)
    if analytic_paths:
        write_consolidated(analytic_paths, args.out)
    return 1 if failures else 0


def _parser() -> argparse.ArgumentParser:
    """Define los argumentos de la CLI."""
    parser = argparse.ArgumentParser(
        prog="hocr-tables",
        description="Reconstruye tablas de estados financieros a partir de archivos hOCR.",
    )
    parser.add_argument("hocr", nargs="+", help="Archivos hOCR (se aceptan comodines).")
    parser.add_argument("--out", default="output", help="Carpeta de salida (output/).")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Activa la capa Gemini (requiere GEMINI_API_KEY o la caché .cache/llm/).",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        help="Genera el overlay de cajas sobre el PDF (requiere el extra [viz]).",
    )
    parser.add_argument(
        "--viz-dir", default=str(DEFAULT_OVERLAY_DIR), help="Carpeta de los overlays (docs/img/)."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Bitácora detallada.")
    return parser


def _expand(patterns: list[str]) -> list[Path]:
    """Expande comodines (PowerShell y cmd no lo hacen) y quita duplicados."""
    found: dict[Path, None] = {}
    for pattern in patterns:
        matches = glob.glob(pattern) or [pattern]
        for match in sorted(matches):
            path = Path(match)
            if path.is_file():
                found[path] = None
            else:
                logger.warning("No existe: %s", match)
    return list(found)


def find_pdf(hocr_path: Path) -> Path | None:
    """Busca el PDF de referencia junto al hOCR.

    El PDF es el de la misma carpeta cuyo nombre es el prefijo más largo del
    nombre del hOCR, sin distinguir mayúsculas (``1C_5.hocr`` → ``1C.PDF``).
    """
    stem = hocr_path.stem.lower()
    candidates = [
        pdf
        for pdf in hocr_path.parent.iterdir()
        if pdf.suffix.lower() == ".pdf" and stem.startswith(pdf.stem.lower())
    ]
    return max(candidates, key=lambda pdf: len(pdf.stem), default=None)


def _overlay(hocr_path: Path, result: Result, overlay_dir: str) -> None:
    """Escribe el overlay si hay PDF y las dependencias de ``[viz]``."""
    pdf_path = find_pdf(hocr_path)
    if pdf_path is None:
        logger.warning("Sin PDF de referencia para %s; se omite el overlay.", hocr_path.name)
        return
    try:
        from hocr_tables.viz import render_overlay
    except ImportError:
        logger.warning("Falta el extra [viz] (pypdfium2, matplotlib); se omite el overlay.")
        return
    output = Path(overlay_dir) / f"{hocr_path.stem}_overlay.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        render_overlay(pdf_path, result.layout, result.page, output)
    except ImportError:
        logger.warning("Falta el extra [viz] (pypdfium2, matplotlib); se omite el overlay.")
        return
