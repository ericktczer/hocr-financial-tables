"""F7. Capa LLM opcional con Gemini: revisor, nunca motor.

Dos funciones:

* :func:`review_block` recibe **solo** el fragmento que no cuadra (tokens con
  sus coordenadas y la identidad que falla) y pide una corrección justificada
  en JSON con esquema. La propuesta se vuelve a validar con código en F6 y solo
  se acepta si cuadra: el LLM nunca tiene la última palabra.
* :func:`map_to_standard` relaciona cada concepto con un catálogo contable breve
  (columna ``concepto_estandar``). Solo recibe los nombres de los conceptos.

Minimización de datos: nunca se envía el documento completo, ni montos que ya
cuadran. Es lo que se esperaría en un banco: el texto que sale de la
organización es el mínimo necesario para resolver el caso.

Reproducibilidad: cada respuesta se guarda en ``.cache/llm/<sha256>.json``
(la clave es el hash del modelo + prompt + esquema). Con la caché, una segunda
ejecución y las pruebas no llaman a la API.

Configuración: ``GEMINI_API_KEY`` (la lee el SDK) y ``GEMINI_MODEL`` (por
omisión ``gemini-3.5-flash-lite``, el modelo estable más económico según la
documentación oficial de modelos consultada en diciembre de 2026).
El SDK ``google-genai`` se importa solo al llamar a la API (extra ``[llm]``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
CACHE_DIR = Path(".cache/llm")

STANDARD_CONCEPTS = (
    "efectivo_y_equivalentes",
    "inversiones_temporales",
    "cuentas_por_cobrar",
    "partes_relacionadas_por_cobrar",
    "impuestos_por_recuperar",
    "inventarios",
    "pagos_anticipados",
    "cartera_de_credito",
    "estimacion_para_incobrables",
    "instrumentos_financieros_derivados",
    "otros_activos_circulantes",
    "propiedades_planta_y_equipo",
    "depreciacion_acumulada",
    "inversiones_permanentes",
    "impuestos_diferidos_activo",
    "intangibles_y_otros_activos",
    "total_activo_circulante",
    "total_activo_no_circulante",
    "total_activo",
    "pasivo_bancario",
    "depositos",
    "proveedores",
    "partes_relacionadas_por_pagar",
    "impuestos_por_pagar",
    "otras_cuentas_por_pagar",
    "beneficios_a_empleados",
    "otros_pasivos",
    "total_pasivo_circulante",
    "total_pasivo",
    "capital_social",
    "reservas_y_primas",
    "resultados_acumulados",
    "resultado_del_ejercicio",
    "otras_partidas_de_capital",
    "total_capital",
    "total_pasivo_y_capital",
    "encabezado",
    "otro",
)
StandardConcept = Literal[STANDARD_CONCEPTS]  # type: ignore[valid-type]


class BlockToken(BaseModel):
    """Un monto del fragmento que se manda al modelo."""

    indice: int
    concepto: str
    texto_ocr: str
    valor_leido: float
    bbox: str
    es_total: bool = False


class ValueProposal(BaseModel):
    """Propuesta de corrección de un monto."""

    indice: int = Field(description="Índice del token que se corrige.")
    valor_propuesto: float = Field(description="Valor numérico corregido, sin separadores.")
    justificacion: str = Field(description="Por qué el OCR pudo leer mal este monto.")


class BlockCorrection(BaseModel):
    """Respuesta estructurada del revisor."""

    correcciones: list[ValueProposal] = Field(default_factory=list)
    comentario: str = ""


class ConceptMapping(BaseModel):
    """Un concepto y su categoría del catálogo."""

    concepto: str
    concepto_estandar: StandardConcept


class ConceptMappings(BaseModel):
    """Respuesta estructurada del mapeo al catálogo."""

    mapeo: list[ConceptMapping]


def review_block(
    block_tokens: list[BlockToken], context: str, model: str | None = None
) -> BlockCorrection | None:
    """Pide al LLM una corrección justificada para un bloque que no cuadra.

    Args:
        block_tokens: Montos del bloque (componentes y total) con coordenadas.
        context: La identidad que falla, en texto (p. ej. "Total Activo [2019]
            debería ser la suma de los montos 0 a 6").
        model: Modelo a usar; por omisión ``GEMINI_MODEL`` o ``DEFAULT_MODEL``.

    Returns:
        La propuesta del modelo, o ``None`` si no hay API disponible.
    """
    tokens_json = json.dumps(
        [token.model_dump() for token in block_tokens], ensure_ascii=False, indent=1
    )
    prompt = (
        "Eres un revisor de datos extraídos por OCR de un estado financiero mexicano "
        "(balance general). Te doy SOLO un fragmento: los montos de un bloque, con el "
        "texto que leyó el OCR, el valor que interpretó el sistema y su caja (x0 y0 x1 y1 "
        "en píxeles). La siguiente identidad contable no cuadra:\n"
        f"{context}\n\n"
        "Errores típicos del OCR en estos documentos: un signo $ leído como dígitos "
        "(69, 555, 5959), separadores de miles perdidos o cambiados, un dígito de más o "
        "de menos, 0 confundido con 6 u 8, 1 con 7.\n"
        "Propón el MENOR número de correcciones que haga cuadrar la identidad, solo si "
        "son plausibles como error de lectura del texto original. Si no hay una "
        "corrección plausible, responde con la lista vacía. No inventes montos.\n\n"
        f"Fragmento:\n{tokens_json}"
    )
    return _generate(prompt, BlockCorrection, model)


def map_to_standard(concepts: list[str], model: str | None = None) -> dict[str, str]:
    """Relaciona cada concepto con una categoría de un catálogo contable breve.

    El resultado es una sugerencia: a diferencia de los montos, no hay una
    identidad contable que lo verifique, por eso va en su propia columna.

    Args:
        concepts: Conceptos del estado financiero. Conviene incluir la sección
            entre corchetes (``"DE CORTO PLAZO [sección: PASIVO > PRESTAMOS
            BANCARIOS]"``): sin ella, un renglón como "DE CORTO PLAZO" es ambiguo.
        model: Modelo a usar; por omisión ``GEMINI_MODEL`` o ``DEFAULT_MODEL``.

    Returns:
        ``{concepto: categoria}`` con las mismas cadenas recibidas; vacío si no
        hay API disponible.
    """
    unique = sorted(set(concepts))
    prompt = (
        "Clasifica cada concepto de un balance general mexicano en UNA categoría del "
        "catálogo. Entre corchetes va la sección a la que pertenece: úsala como contexto "
        "(por ejemplo, un depósito dentro del activo no es un pasivo). Usa 'encabezado' "
        "solo para títulos de sección sin monto propio y 'otro' si ninguna aplica. "
        "Devuelve todos los conceptos, escritos exactamente igual, corchetes incluidos.\n\n"
        f"Catálogo: {', '.join(STANDARD_CONCEPTS)}\n\n"
        "Conceptos:\n" + "\n".join(f"- {concept}" for concept in unique)
    )
    result = _generate(prompt, ConceptMappings, model)
    if result is None:
        return {}
    mapping = {item.concepto: item.concepto_estandar for item in result.mapeo}
    return {concept: mapping.get(concept, "otro") for concept in unique}


def cache_path_for(model_name: str, prompt: str, schema: type[BaseModel]) -> Path:
    """Ruta de la caché: hash SHA-256 de modelo + prompt + esquema."""
    key_material = json.dumps([model_name, prompt, schema.model_json_schema()], sort_keys=True)
    return CACHE_DIR / f"{hashlib.sha256(key_material.encode()).hexdigest()}.json"


def _generate(prompt: str, schema: type[BaseModel], model: str | None) -> BaseModel | None:
    """Llama al modelo con salida estructurada, usando la caché si existe."""
    model_name = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    json_schema = schema.model_json_schema()
    cache_path = cache_path_for(model_name, prompt, schema)

    if cache_path.exists():
        logger.info("LLM: respuesta desde caché %s", cache_path.name)
        return schema.model_validate_json(cache_path.read_text(encoding="utf-8"))

    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        logger.warning("LLM: no hay GEMINI_API_KEY; se continúa sin LLM.")
        return None
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        logger.warning("LLM: falta google-genai (instala el extra [llm]); se continúa sin LLM.")
        return None

    try:
        client = genai.Client()
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=json_schema,
                temperature=0,
            ),
        )
        parsed = schema.model_validate_json(response.text)
    except Exception as error:
        logger.warning("LLM: falló la llamada (%s); se continúa sin LLM.", type(error).__name__)
        return None

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(parsed.model_dump_json(indent=1), encoding="utf-8")
    logger.info("LLM: respuesta de %s guardada en caché %s", model_name, cache_path.name)
    return parsed
