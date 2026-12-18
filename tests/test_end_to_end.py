"""Pruebas de punta a punta sobre los tres estados del ejercicio.

Los valores "dorados" se verificaron a mano contra los PDF renderizados
(CHECKPOINT 2). Cada uno protege un caso difícil, anotado al lado. Ninguna
prueba llama a la API de Gemini: sin API key, la capa LLM solo lee la caché.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from hocr_tables import hocr_to_csv
from hocr_tables.export import ANALYTIC_COLUMNS, LONG_COLUMNS, ROW_COLUMNS, write_consolidated
from hocr_tables.pipeline import process
from hocr_tables.validation import VALIDATED

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FILES = ("1C_5", "3T_4", "1E_1")
EMPTY = None  # Celda con "-" en el PDF: vacía en el CSV.

# Los insumos del ejercicio no se versionan; sin ellos estas pruebas se omiten.
pytestmark = pytest.mark.skipif(
    not all((DATA / f"{stem}.hocr").exists() for stem in FILES),
    reason="faltan los archivos hOCR del ejercicio en data/",
)

# (archivo, concepto, columna, valor esperado, caso que protege)
GOLDEN = [
    ("1C_5", "Participación de los trabajadores en las utilidades", "2018", 166380, "6/8"),
    ("1C_5", "Efectivo y equivalentes de efectivo", "2019", 101606, "$ pegado al monto"),
    ("1C_5", "Valuación de instrumentos financieros derivados", "2019", -57519, "negativo"),
    ("1C_5", "Total Activo circulante", "2019", 5611010, "total sin etiqueta"),
    ("1C_5", "Total Activo", "2019", 7126972, "total inferido"),
    ("1C_5", "Total Pasivo y capital contable", "2018", 6956274, "cuadre global"),
    ("1C_5", "Capital social", "2018", 1096295, "renglón simple"),
    ("1C_5", "Cuentas por cobrar a partes relacionadas a largo plazo", "2018", EMPTY, "guion"),
    ("3T_4", "Total de Activo", "2020", 524780854, "total final"),
    ("3T_4", "Partes Relacionadas", "2019", 69902517, "69 real, no es $"),
    ("3T_4", "Equipo de transporte", "2019", 1965387, "lectura ambigua"),
    ("3T_4", "Herramientas", "2020", 0, "cero escrito como 0-"),
    ("3T_4", "(Menos) Depreciación acumulada", "2020", 48467769, "renglón que resta"),
    ("3T_4", "Clientes", "2020", 4580252, "número partido en grupos"),
    ("3T_4", "Suma Propiedad, Planta y Equipo Neto", "2019", 251958420, "total con 'Suma'"),
    ("3T_4", "Efectivo, equivalentes de efectivo y efectivo restringido", "2020", 2667111, "2.667"),
    ("1E_1", "RESULTADO NETO", "2021_subtotal", 2674339.73, "monto reasignado"),
    (
        "1E_1",
        "ESTIMACION PREVENTIVA PARA RIESGOS CREDITICIOS",
        "2021_subdetalle",
        -342774.40,
        "signo menos separado",
    ),
    ("1E_1", "TOTAL ACTIVO", "2021_subtotal", 262169162.52, "decimales"),
    ("1E_1", "TOTAL PASIVO Y CAPITAL CONTABLE", "2021_subtotal", 262169162.52, "cuadre global"),
    ("1E_1", "DE CORTO PLAZO", "2021_detalle", 112815960.80, "columna por rol"),
    ("1E_1", "DE LARGO PLAZO", "2021_subtotal", 122741225.68, "subtotal al pie"),
    ("1E_1", "TITULOS DISPONIBLES PARA LA VENTA", "2021_subtotal", EMPTY, "guion"),
    ("1E_1", "TOTAL CAPITAL CONTABLE", "2021_subtotal", 67574539.25, "total de sección"),
]


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Procesa los tres archivos una sola vez, sin LLM."""
    output_dir = tmp_path_factory.mktemp("output")
    return {stem: process(DATA / f"{stem}.hocr", output_dir) for stem in FILES}


def _read_wide(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"nota": str})


@pytest.mark.parametrize(
    ("stem", "concept", "column", "expected", "case"),
    GOLDEN,
    ids=[f"{g[0]}-{g[4]}" for g in GOLDEN],
)
def test_golden_cells(outputs, stem, concept, column, expected, case):
    wide = _read_wide(outputs[stem].wide_path)
    matches = wide.loc[wide["concepto"] == concept, column]
    assert len(matches) == 1, f"{concept} debería aparecer una vez"
    value = matches.iloc[0]
    if expected is EMPTY:
        assert pd.isna(value)
    else:
        assert math.isclose(value, expected, abs_tol=0.005)


@pytest.mark.parametrize("stem", FILES)
def test_every_amount_is_validated(outputs, stem):
    result = outputs[stem]
    assert result.report.identidades_fallidas == []
    assert result.report.correcciones == []
    assert (result.statement.cells["validacion"] == VALIDATED).all()


@pytest.mark.parametrize("stem", FILES)
def test_long_csv_totals_add_up(outputs, stem):
    """Verificador independiente del CSV largo: todos los totales cuadran.

    Por columna se lleva una pila de montos pendientes; un total debe ser la
    suma de los últimos k ≥ 2 (los "(Menos)" restan) y los reemplaza. En tablas
    por rol (1E), un subtotal también puede ser la suma de un bloque contiguo
    de montos de columnas más profundas del mismo panel.
    """
    long = pd.read_csv(outputs[stem].long_path, encoding="utf-8-sig")
    signed = long["valor"].where(
        ~long["concepto"].str.match(r"\(?\s*menos", case=False) | (long["valor"] < 0),
        -long["valor"],
    )
    pending: dict[tuple[str, str], list[float]] = {}
    unbalanced = []
    for index, cell in long.iterrows():
        stack = pending.setdefault((cell["panel"], cell["columna"]), [])
        if not cell["es_total"]:
            stack.append(signed[index])
            continue
        size = next(
            (k for k in range(2, len(stack) + 1) if abs(sum(stack[-k:]) - cell["valor"]) < 0.01),
            0,
        )
        if size:
            del stack[-size:]
        elif not _deeper_block_matches(long, index):
            unbalanced.append(f"{cell['concepto']} [{cell['columna']}]")
        stack.append(cell["valor"])
    assert unbalanced == []


def _deeper_block_matches(long: pd.DataFrame, index: int) -> bool:
    """¿Hay un bloque contiguo de otras columnas del panel que sume el total?"""
    total = long.loc[index]
    others = long[(long["panel"] == total["panel"]) & (long["columna"] != total["columna"])]
    values = others["valor"].to_numpy()
    for start in range(len(values)):
        if (abs(values[start:].cumsum() - total["valor"]) < 0.01).any():
            return True
    return False


@pytest.mark.parametrize("stem", FILES)
def test_analytic_leaves_add_up_to_document_totals(outputs, stem):
    """Sumar las partidas del CSV analítico por sección reproduce el total del PDF."""
    result = outputs[stem]
    analytic = pd.read_csv(result.analytic_path, encoding="utf-8-sig", dtype={"periodo": str})
    long = pd.read_csv(result.long_path, encoding="utf-8-sig")
    long["periodo"] = long["columna"].astype(str).str[:4]
    # El total de una sección es su último total (Total Activo, Total Pasivo y capital).
    expected = long[long["es_total"]].groupby(["seccion", "periodo"])["valor"].last()
    computed = analytic.groupby(["seccion", "periodo"])["valor"].sum()
    assert not expected.empty
    for key, total in expected.items():
        assert math.isclose(computed[key], total, abs_tol=0.01), (
            f"{key}: {computed[key]} != {total}"
        )


@pytest.mark.parametrize("stem", FILES)
def test_analytic_has_no_totals_and_loses_no_item(outputs, stem):
    result = outputs[stem]
    analytic = pd.read_csv(result.analytic_path, encoding="utf-8-sig")
    long = pd.read_csv(result.long_path, encoding="utf-8-sig")
    assert list(analytic.columns) == ANALYTIC_COLUMNS
    assert len(analytic) == int((~long["es_total"]).sum())
    assert not analytic["concepto"].str.contains(r"\b(?:total|suma)\b", case=False).any()


def test_consolidated_joins_all_files(tmp_path):
    paths = [process(DATA / f"{stem}.hocr", tmp_path).analytic_path for stem in FILES]
    consolidated = pd.read_csv(write_consolidated(paths, tmp_path), encoding="utf-8-sig")
    assert sorted(consolidated["archivo"].unique()) == sorted(f"{stem}.hocr" for stem in FILES)
    assert len(consolidated) == sum(len(pd.read_csv(path)) for path in paths)
    # Conserva los decimales de cada documento.
    raw = (tmp_path / "balances.csv").read_text(encoding="utf-8-sig")
    assert ",2674339.73" in raw
    assert ",101606\n" in raw


def test_global_balance(outputs):
    assert outputs["1C_5"].report.cuadre_global == "2019: cuadra; 2018: cuadra"
    assert outputs["1E_1"].report.cuadre_global == "2021_subtotal: cuadra"
    assert outputs["3T_4"].report.cuadre_global.startswith("no aplica")


@pytest.mark.parametrize("stem", FILES)
def test_csv_format(outputs, stem):
    result = outputs[stem]
    for path in (result.wide_path, result.long_path):
        raw = path.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), "falta el BOM de utf-8-sig"
    wide = _read_wide(result.wide_path)
    assert list(wide.columns) == [*ROW_COLUMNS, *result.statement.columns]
    long = pd.read_csv(result.long_path, encoding="utf-8-sig")
    assert list(long.columns) == LONG_COLUMNS
    assert len(long) == len(result.statement.cells)
    # Montos sin separadores de miles: la columna se lee como número.
    assert pd.api.types.is_numeric_dtype(long["valor"])
    for column in result.statement.columns:
        assert pd.api.types.is_numeric_dtype(wide[column])


def test_column_names(outputs):
    assert outputs["1C_5"].statement.columns == ["2019", "2018"]
    assert outputs["3T_4"].statement.columns == ["2020", "2019"]
    assert outputs["1E_1"].statement.columns == [
        "2021_subdetalle",
        "2021_detalle",
        "2021_subtotal",
    ]


def test_hocr_to_csv_returns_wide_path(tmp_path):
    path = hocr_to_csv(DATA / "1C_5.hocr", tmp_path)
    assert path == tmp_path / "1C_5_wide.csv"
    assert (tmp_path / "1C_5_long.csv").exists()
    assert (tmp_path / "1C_5_reporte.md").exists()


def test_use_llm_reads_cache_without_api(tmp_path, monkeypatch):
    """Con --llm y sin API key, concepto_estandar sale de la caché versionada."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.chdir(ROOT)
    wide = _read_wide(hocr_to_csv(DATA / "1C_5.hocr", tmp_path, use_llm=True))
    assert "concepto_estandar" in wide.columns
    standard = dict(zip(wide["concepto"], wide["concepto_estandar"], strict=True))
    assert standard["Efectivo y equivalentes de efectivo"] == "efectivo_y_equivalentes"
    assert standard["Capital social"] == "capital_social"
