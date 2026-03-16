"""
Módulo de evaluación automática de calidad de respuestas RAG.

Evalúa cada respuesta del sistema en 3 dimensiones (1-10):
- relevance:    ¿La respuesta aborda directamente la pregunta?
- completeness: ¿Incluye toda la información necesaria (políticas, montos, plazos, contactos)?
- accuracy:     ¿Cita fuentes específicas y no inventa información?

El overall es el promedio de las 3 dimensiones (redondeado a 1 decimal).

Funciones:
- evaluate_response(query, response, department, model_name) -> dict
- evaluate_batch(results) -> list[dict]
- push_scores_to_langfuse(trace_id, scores)
"""

import json
import logging
import re
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

# ── Prompt del evaluador ──────────────────────────────────────────────────────

EVALUATOR_SYSTEM_PROMPT = """Sos un evaluador de calidad de respuestas de un sistema de soporte empresarial.
Evaluá la siguiente respuesta en 3 dimensiones, cada una de 1 a 10:

DIMENSIONES:
- relevance: ¿La respuesta aborda directamente la pregunta del usuario?
- completeness: ¿La respuesta incluye toda la información necesaria (políticas, montos, plazos, contactos)?
- accuracy: ¿La respuesta cita fuentes específicas (códigos de política, formularios, sistemas internos) y no inventa información?

CONSULTA: {query}
DEPARTAMENTO: {department}
RESPUESTA: {response}

Respondé ÚNICAMENTE con JSON:
{{"relevance": X, "completeness": X, "accuracy": X, "overall": X, "feedback": "breve explicación"}}

El overall es el promedio de las 3 dimensiones, redondeado a 1 decimal."""


# ── Chain del evaluador (lazy cache) ─────────────────────────────────────────

_evaluator_chain = None


def _get_evaluator_chain(model_name: str = "gpt-4o-mini"):
    """Construye (y cachea) el chain LLM evaluador."""
    global _evaluator_chain
    if _evaluator_chain is None:
        llm = ChatOpenAI(model=model_name, temperature=0)
        prompt = ChatPromptTemplate.from_messages([
            ("system", EVALUATOR_SYSTEM_PROMPT),
        ])
        llm_json = llm.bind(response_format={"type": "json_object"})
        _evaluator_chain = prompt | llm_json | StrOutputParser()
    return _evaluator_chain


def _parse_scores(raw_text: str) -> dict:
    """Extrae el JSON de scores de la respuesta del LLM."""
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    json_str = match.group(1) if match else raw_text.strip()
    start = json_str.find("{")
    end   = json_str.rfind("}") + 1
    json_str = json_str[start:end] if start != -1 else json_str
    return json.loads(json_str)


# ── Funciones públicas ────────────────────────────────────────────────────────

def evaluate_response(
    query: str,
    response: str,
    department: str,
    model_name: str = "gpt-4o-mini",
) -> dict:
    """
    Evalúa la calidad de una respuesta RAG usando un LLM juez.

    Puntúa en 3 dimensiones (relevance, completeness, accuracy) de 1 a 10
    y calcula el overall como promedio redondeado a 1 decimal.

    Args:
        query:       Consulta original del empleado.
        response:    Respuesta generada por el agente RAG.
        department:  Departamento que atendió la consulta (hr, tech, finance, legal).
        model_name:  Modelo OpenAI para el juez evaluador (default: gpt-4o-mini).

    Returns:
        Dict con relevance, completeness, accuracy, overall (floats) y feedback (str).
    """
    logger.info("Evaluando respuesta | dept=%s | query=%.60s", department, query)

    chain = _get_evaluator_chain(model_name)

    try:
        raw = chain.invoke({
            "query":      query,
            "department": department,
            "response":   response,
        })
        parsed = _parse_scores(raw)

        relevance    = float(parsed.get("relevance",    0))
        completeness = float(parsed.get("completeness", 0))
        accuracy     = float(parsed.get("accuracy",     0))
        overall      = round((relevance + completeness + accuracy) / 3, 1)
        feedback     = parsed.get("feedback", "")

        logger.info(
            "Scores | rel=%.1f comp=%.1f acc=%.1f overall=%.1f",
            relevance, completeness, accuracy, overall,
        )

        return {
            "relevance":    relevance,
            "completeness": completeness,
            "accuracy":     accuracy,
            "overall":      overall,
            "feedback":     feedback,
        }

    except Exception as exc:
        logger.error("Error al evaluar respuesta: %s", exc)
        return {
            "relevance":    0.0,
            "completeness": 0.0,
            "accuracy":     0.0,
            "overall":      0.0,
            "feedback":     f"Error en evaluación: {exc}",
        }


def evaluate_batch(results: list[dict]) -> list[dict]:
    """
    Evalúa una lista de resultados del orquestador con evaluate_response.

    Cada elemento de results debe tener: query, predicted_department, response.
    Agrega las claves scores (dict) a cada resultado y lo retorna.

    Args:
        results: Lista de dicts producida por la sección Pruebas del notebook.
                 Cada dict debe tener 'query', 'predicted_department', 'response'.

    Returns:
        La misma lista con el campo 'scores' agregado a cada elemento.
    """
    evaluated = []
    for i, r in enumerate(results, 1):
        query      = r.get("query", "")
        response   = r.get("response", "")
        department = r.get("predicted_department", r.get("expected_department", "unknown"))

        logger.info("evaluate_batch: %d/%d | dept=%s", i, len(results), department)

        scores = evaluate_response(query, response, department)
        evaluated.append({**r, "scores": scores})

    return evaluated


def push_scores_to_langfuse(trace_id: str, scores: dict) -> None:
    """
    Registra los scores de una evaluación en Langfuse via Score API.

    Envía relevance, completeness, accuracy y overall como scores
    numéricos asociados al trace_id indicado.

    Args:
        trace_id: ID del trace de Langfuse al que asociar los scores.
        scores:   Dict con relevance, completeness, accuracy, overall, feedback.
    """
    try:
        from langfuse import Langfuse
        langfuse = Langfuse()
        for dimension, value in scores.items():
            if dimension != "feedback":
                langfuse.score(
                    trace_id=trace_id,
                    name=dimension,
                    value=float(value),
                )
        logger.info("Scores enviados a Langfuse para trace_id=%s", trace_id)
    except Exception as exc:
        logger.error("Error al enviar scores a Langfuse: %s", exc)
