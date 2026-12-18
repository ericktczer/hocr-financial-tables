"""Pruebas de F7 sin red: revisor simulado (mock) y caché."""

import pytest

from hocr_tables import llm
from hocr_tables.llm import BlockCorrection, ValueProposal
from hocr_tables.validation import FAILED, VALIDATED, validate
from tests.test_validation import _statement


def _broken_statement():
    """El OCR leyó 105,000 donde el PDF dice 100,000; no hay lecturas ambiguas."""
    return _statement(
        [
            ("Terrenos", "105,000", False),
            ("Edificios", "200,000", False),
            ("Total", "300,000", True),
        ]
    )


def test_llm_proposal_is_accepted_only_after_revalidation() -> None:
    """Una propuesta que hace cuadrar la identidad se acepta y queda marcada 'llm'."""
    calls = []

    def reviewer(tokens, context):
        calls.append((tokens, context))
        return BlockCorrection(
            correcciones=[
                ValueProposal(indice=0, valor_propuesto=100_000, justificacion="5 leído por 0")
            ]
        )

    statement = _broken_statement()
    report = validate(statement, "sintetico", reviewer=reviewer)

    assert len(calls) == 1
    # Solo se envía el bloque (2 montos + total), con texto OCR y coordenadas.
    assert [token.texto_ocr for token in calls[0][0]] == ["105,000", "200,000", "300,000"]
    first = statement.cells.iloc[0]
    assert first["valor"] == 100_000
    assert first["metodo_correccion"] == "llm"
    assert (statement.cells["validacion"] == VALIDATED).all()
    assert "ACEPTADA" in report.llm_revisiones[0]


def test_llm_proposal_that_does_not_balance_is_rejected() -> None:
    """El LLM nunca tiene la última palabra: si su propuesta no cuadra, se descarta."""

    def reviewer(tokens, context):
        return BlockCorrection(
            correcciones=[ValueProposal(indice=0, valor_propuesto=90_000, justificacion="?")]
        )

    statement = _broken_statement()
    report = validate(statement, "sintetico", reviewer=reviewer)

    assert statement.cells.iloc[0]["valor"] == 105_000
    assert statement.cells.iloc[0]["metodo_correccion"] == "llm_rechazado"
    assert statement.cells.iloc[2]["validacion"] == FAILED
    assert "RECHAZADA" in report.llm_revisiones[0]


def test_llm_is_not_called_when_everything_balances() -> None:
    """Solo los bloques que no cuadran llegan al LLM."""

    def reviewer(tokens, context):
        raise AssertionError("no debería llamarse")

    statement = _statement(
        [
            ("Terrenos", "100,000", False),
            ("Edificios", "200,000", False),
            ("Total", "300,000", True),
        ]
    )
    validate(statement, "sintetico", reviewer=reviewer)
    assert (statement.cells["validacion"] == VALIDATED).all()


def test_generate_uses_cache_and_degrades_without_key(tmp_path, monkeypatch) -> None:
    """Sin clave ni caché devuelve None; con caché responde sin llamar a la API."""
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    assert llm.map_to_standard(["Inventarios"]) == {}

    # Se arma la caché exactamente como la escribiría una llamada real.
    prompt_holder = {}
    original = llm._generate

    def spy(prompt, schema, model):
        prompt_holder["prompt"] = prompt
        return original(prompt, schema, model)

    monkeypatch.setattr(llm, "_generate", spy)
    llm.map_to_standard(["Inventarios"])
    path = llm.cache_path_for(llm.DEFAULT_MODEL, prompt_holder["prompt"], llm.ConceptMappings)
    path.write_text(
        '{"mapeo": [{"concepto": "Inventarios", "concepto_estandar": "inventarios"}]}',
        encoding="utf-8",
    )
    assert llm.map_to_standard(["Inventarios"]) == {"Inventarios": "inventarios"}


def test_catalog_rejects_categories_outside_it() -> None:
    """El esquema restringe la respuesta al catálogo (enum)."""
    with pytest.raises(ValueError):
        llm.ConceptMapping(concepto="X", concepto_estandar="inventada")
