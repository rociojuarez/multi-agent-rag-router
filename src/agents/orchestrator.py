"""
Orquestador del sistema multi-agente basado en LangGraph.

Implementa el grafo de enrutamiento de consultas de empleados:
- Clasifica la consulta (router LLM, temperature=0)
- Rutea al agente RAG especializado correspondiente
- Soporta consultas multi-departamento con sub-queries por área
- Maneja fallback para consultas ambiguas o de baja confianza

Flujo del grafo:
  [START] → [classify] → [route]
      → departamento único → [hr / tech / finance / legal] → [END]
      → multi-departamento  → [handle_multi] → [combine_responses] → [END]
      → desconocido         → [fallback] → [END]
"""

import json
import logging
import os
import re
from typing import Optional
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from src.agents.hr_agent import create_hr_agent, invoke_hr_agent
from src.agents.tech_agent import create_tech_agent, invoke_tech_agent
from src.agents.finance_agent import create_finance_agent, invoke_finance_agent
from src.agents.legal_agent import create_legal_agent, invoke_legal_agent
from src.config import ROUTER_LLM_CONFIG, AGENT_LLM_CONFIG, LANGFUSE_CONFIG

try:
    from langfuse.callback import CallbackHandler as LangfuseCallbackHandler
    _LANGFUSE_AVAILABLE = True
except ImportError:
    _LANGFUSE_AVAILABLE = False
    logger_pre = logging.getLogger(__name__)
    logger_pre.warning("langfuse no instalado — tracing desactivado")

logger = logging.getLogger(__name__)

# Umbral mínimo de confianza para enrutar a un agente especializado
CONFIDENCE_THRESHOLD = 0.6

# Nombres de display por departamento (usados en respuestas combinadas)
DEPT_DISPLAY = {
    "hr":      "📋 Recursos Humanos",
    "tech":    "💻 Soporte IT",
    "finance": "💰 Finanzas",
    "legal":   "⚖️ Legal",
}

# ── Prompt de clasificación (few-shot) ────────────────────────────────────────

CLASSIFICATION_PROMPT = """Sos un clasificador de consultas de empleados de Soluciones Juárez S.A.
Tu tarea es determinar a qué departamento corresponde la consulta.

DEPARTAMENTOS:
- hr: Recursos Humanos — vacaciones, licencias, beneficios, evaluaciones de desempeño, onboarding, código de conducta, promociones, capacitación, acoso laboral, régimen disciplinario, programa de referidos, trabajo remoto
- tech: Soporte IT — contraseñas, VPN, software, notebooks, seguridad informática, incidentes IT, impresoras, accesos a sistemas
- finance: Finanzas — gastos, reembolsos, viajes corporativos, presupuestos, liquidación de haberes, aguinaldo, tarjeta corporativa, facturas, compras, proveedores
- legal: Legal — NDA, confidencialidad, protección de datos, propiedad intelectual, compliance, contratos, regulaciones

EJEMPLOS:
- "¿Cuántos días de vacaciones tengo?" → hr
- "No me funciona la VPN" → tech
- "¿Cómo rindo un gasto de viaje?" → finance
- "¿Puedo hacer un side project?" → legal
- "Me están haciendo bullying en el trabajo" → hr
- "Necesito instalar un programa" → tech
- "¿Cuándo cobro el aguinaldo?" → finance
- "Un cliente me pidió datos personales de otro cliente" → legal

REGLA CRÍTICA — sub_queries:
Siempre incluí el campo sub_queries con una clave por cada departamento en departments.
Si la consulta es de un solo departamento, sub_queries contiene ese departamento con la consulta completa.
Si la consulta es mixta (varios departamentos), sub_queries contiene una clave por departamento con SOLO la parte de la consulta que corresponde a ese departamento — no la consulta completa repetida.

Respondé ÚNICAMENTE con un objeto JSON con estos campos:
- departments: lista de strings (ej: ["hr"] o ["hr", "finance"])
- sub_queries: objeto con clave=departamento, valor=sub-consulta específica
- confidence: número entre 0.0 y 1.0
- reasoning: string con el razonamiento

No incluyas texto fuera del JSON."""


# ── Schema de salida estructurada ─────────────────────────────────────────────

class ClassificationOutput(BaseModel):
    """Resultado de la clasificación de una consulta de empleado."""

    departments: list[str] = Field(
        description="Lista de departamentos: hr, tech, finance, legal. Vacío si no se puede clasificar."
    )
    sub_queries: dict[str, str] = Field(
        description="Sub-consulta específica para cada departamento clasificado."
    )
    confidence: float = Field(
        description="Confianza de la clasificación entre 0.0 y 1.0."
    )
    reasoning: str = Field(
        description="Razonamiento breve de por qué se clasificó así."
    )


# ── Estado del grafo ──────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """Estado compartido entre todos los nodos del grafo."""

    query: str                              # consulta original del usuario
    departments: list[str]                  # departamentos clasificados (1 o más)
    sub_queries: dict[str, str]             # sub-consulta por departamento
    confidence: float                       # confianza de la clasificación
    reasoning: str                          # razonamiento del clasificador
    responses: dict[str, str]               # respuesta por departamento
    source_documents: dict[str, list[str]]  # archivos fuente por departamento
    combined_response: str                  # respuesta final unificada
    error: str                              # mensaje de error si algo falla


# ── Caché del chain de clasificación ─────────────────────────────────────────

_router_chain = None


def _get_router_chain():
    """Construye (y cachea) el chain de clasificación con parseo de JSON crudo."""
    global _router_chain
    if _router_chain is None:
        llm = ChatOpenAI(
            model=ROUTER_LLM_CONFIG["model"],
            temperature=ROUTER_LLM_CONFIG["temperature"],
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", CLASSIFICATION_PROMPT),
            ("human", "Consulta del empleado: {query}"),
        ])
        # Usamos response_format json_object + parseo manual para garantizar sub_queries.
        # with_structured_output descartaba sub_queries (dict[str,str]) en esta versión de LangChain.
        llm_json = llm.bind(response_format={"type": "json_object"})
        _router_chain = prompt | llm_json | StrOutputParser()
    return _router_chain


def _parse_classification(raw_text: str) -> dict:
    """
    Parsea el JSON retornado por el router LLM.

    Extrae el bloque JSON de la respuesta aunque venga envuelto en markdown.

    Args:
        raw_text: String con el JSON (puede incluir ```json ... ``` o texto extra).

    Returns:
        Dict con departments, sub_queries, confidence, reasoning.
    """
    # Extraer bloque JSON si viene en markdown
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    json_str = match.group(1) if match else raw_text.strip()

    # Limpiar posibles caracteres extra antes/después del JSON
    start = json_str.find("{")
    end   = json_str.rfind("}") + 1
    json_str = json_str[start:end] if start != -1 else json_str

    return json.loads(json_str)


# ── Nodos del grafo ───────────────────────────────────────────────────────────

def classify_query(state: AgentState) -> AgentState:
    """
    Nodo de clasificación: determina el/los departamento(s) de la consulta.

    Usa el router LLM (temperature=0) con structured output para clasificar
    la intención y generar sub-queries por departamento si aplica.

    Args:
        state: Estado actual con la query del usuario.

    Returns:
        Estado actualizado con departments, sub_queries, confidence y reasoning.
    """
    query = state["query"]
    logger.info("Clasificando consulta: %s", query)

    try:
        chain    = _get_router_chain()
        raw_text = chain.invoke({"query": query})
        parsed   = _parse_classification(raw_text)

        depts_raw  = parsed.get("departments", [])
        sq_raw     = parsed.get("sub_queries", {})
        confidence = float(parsed.get("confidence", 0.0))
        reasoning  = parsed.get("reasoning", "")

        # Filtrar departamentos que no sean válidos
        valid_depts = {"hr", "tech", "finance", "legal"}
        departments = [d for d in depts_raw if d in valid_depts]

        # Confianza baja o sin departamentos válidos → fallback
        if confidence < CONFIDENCE_THRESHOLD or not departments:
            departments = []

        # Filtrar sub_queries a departamentos válidos
        sub_queries = {k: v for k, v in (sq_raw or {}).items() if k in valid_depts}

        # Fallback: si el LLM no devolvió sub_queries, usar la query original por departamento
        for dept in departments:
            if dept not in sub_queries:
                sub_queries[dept] = state["query"]

        logger.info(
            "Clasificación: departments=%s, confidence=%.2f",
            departments, confidence,
        )

        return {
            **state,
            "departments": departments,
            "sub_queries": sub_queries,
            "confidence":  confidence,
            "reasoning":   reasoning,
        }

    except Exception as exc:
        logger.error("Error en clasificación: %s", exc)
        return {
            **state,
            "departments": [],
            "sub_queries": {},
            "confidence":  0.0,
            "reasoning":   "",
            "error":       f"Error en clasificación: {exc}",
        }


def route_query(state: AgentState) -> str:
    """
    Función condicional de routing: determina el próximo nodo del grafo.

    Args:
        state: Estado con departments y confidence del nodo classify.

    Returns:
        "hr" | "tech" | "finance" | "legal" | "multi" | "fallback"
    """
    departments = state.get("departments", [])
    confidence  = state.get("confidence", 0.0)

    if not departments or confidence < CONFIDENCE_THRESHOLD:
        logger.info("Routing → fallback (depts=%s, conf=%.2f)", departments, confidence)
        return "fallback"

    if len(departments) > 1:
        logger.info("Routing → handle_multi (depts=%s)", departments)
        return "multi"

    dept = departments[0]
    logger.info("Routing → %s", dept)
    return dept


def handle_fallback(state: AgentState) -> AgentState:
    """
    Nodo fallback: responde cuando la consulta no puede clasificarse con certeza.

    Args:
        state: Estado actual del grafo.

    Returns:
        Estado con combined_response de fallback.
    """
    logger.info("Fallback para query: %s", state["query"])
    return {
        **state,
        "combined_response": (
            "No pude determinar con certeza a qué departamento corresponde tu consulta. "
            "Por favor, reformulá tu pregunta o contactá a la recepción al interno 4000 "
            "para ser derivado manualmente."
        ),
    }


def combine_responses(state: AgentState) -> AgentState:
    """
    Nodo de combinación: unifica las respuestas de múltiples agentes.

    Formatea cada respuesta con el nombre del departamento como encabezado
    y las une con separadores para una lectura clara.

    Args:
        state: Estado con responses por departamento.

    Returns:
        Estado con combined_response formateado.
    """
    responses   = state.get("responses", {})
    departments = state.get("departments", [])

    parts = []
    for dept in departments:
        if dept not in responses:
            continue
        display = DEPT_DISPLAY.get(dept, dept.upper())
        parts.append(f"**{display}:**\n{responses[dept]}")

    combined = "\n\n---\n\n".join(parts)
    logger.info("Respuestas combinadas de %d departamentos", len(responses))
    return {**state, "combined_response": combined}


# ── Construcción del grafo ────────────────────────────────────────────────────

def build_graph(vector_stores: dict):
    """
    Construye y compila el grafo LangGraph del sistema multi-agente.

    Crea las chains de los 4 agentes especializados y arma el grafo con:
    - Enrutamiento condicional basado en clasificación LLM
    - Soporte para consultas de un solo departamento
    - Soporte para consultas multi-departamento (handle_multi → combine_responses)
    - Nodo fallback para consultas ambiguas

    Args:
        vector_stores: Dict {"hr": Chroma, "tech": Chroma, ...} con los vector stores.

    Returns:
        Grafo LangGraph compilado listo para invocar con run_query().
    """
    # Crear chains de los agentes especializados
    agent_chains = {
        "hr":      create_hr_agent(vector_stores["hr"]),
        "tech":    create_tech_agent(vector_stores["tech"]),
        "finance": create_finance_agent(vector_stores["finance"]),
        "legal":   create_legal_agent(vector_stores["legal"]),
    }

    invoke_fns = {
        "hr":      invoke_hr_agent,
        "tech":    invoke_tech_agent,
        "finance": invoke_finance_agent,
        "legal":   invoke_legal_agent,
    }

    def _make_single_handler(dept: str):
        """Fábrica de nodos para agentes de un solo departamento."""
        def handler(state: AgentState) -> AgentState:
            query = state["sub_queries"].get(dept, state["query"])
            logger.info("Agente %s | query: %s", dept, query)
            try:
                result  = invoke_fns[dept](agent_chains[dept], query)
                sources = list({
                    doc.metadata.get("source", "desconocido")
                    for doc in result["source_documents"]
                })
                return {
                    **state,
                    "responses":         {dept: result["response"]},
                    "source_documents":  {dept: sources},
                    "combined_response": result["response"],
                }
            except Exception as exc:
                logger.error("Error en agente %s: %s", dept, exc)
                msg = f"Error al consultar el agente {dept}: {exc}"
                return {
                    **state,
                    "responses":         {dept: msg},
                    "source_documents":  {dept: []},
                    "combined_response": msg,
                    "error":             str(exc),
                }
        handler.__name__ = f"handle_{dept}"
        return handler

    def handle_multi(state: AgentState) -> AgentState:
        """
        Nodo multi-departamento: invoca un agente por cada sub-query.

        Recorre state['sub_queries'] e invoca el agente correspondiente
        por cada departamento clasificado.

        Args:
            state: Estado con sub_queries y departments.

        Returns:
            Estado con responses y source_documents por departamento.
        """
        sub_queries = state.get("sub_queries", {})
        departments = state.get("departments", [])
        responses   = {}
        sources     = {}

        for dept in departments:
            if dept not in agent_chains:
                continue
            query = sub_queries.get(dept, state["query"])
            logger.info("handle_multi: agente %s | sub-query: %s", dept, query)
            try:
                result          = invoke_fns[dept](agent_chains[dept], query)
                responses[dept] = result["response"]
                sources[dept]   = list({
                    doc.metadata.get("source", "desconocido")
                    for doc in result["source_documents"]
                })
            except Exception as exc:
                logger.error("Error en agente %s (multi): %s", dept, exc)
                responses[dept] = f"Error al consultar el agente {dept}: {exc}"
                sources[dept]   = []

        return {**state, "responses": responses, "source_documents": sources}

    # ── Definición del grafo ──────────────────────────────────────────────────

    workflow = StateGraph(AgentState)

    # Nodos
    workflow.add_node("classify",          classify_query)
    workflow.add_node("handle_hr",         _make_single_handler("hr"))
    workflow.add_node("handle_tech",       _make_single_handler("tech"))
    workflow.add_node("handle_finance",    _make_single_handler("finance"))
    workflow.add_node("handle_legal",      _make_single_handler("legal"))
    workflow.add_node("handle_multi",      handle_multi)
    workflow.add_node("combine_responses", combine_responses)
    workflow.add_node("handle_fallback",   handle_fallback)

    # Arista de entrada
    workflow.add_edge(START, "classify")

    # Enrutamiento condicional desde classify
    workflow.add_conditional_edges(
        "classify",
        route_query,
        {
            "hr":       "handle_hr",
            "tech":     "handle_tech",
            "finance":  "handle_finance",
            "legal":    "handle_legal",
            "multi":    "handle_multi",
            "fallback": "handle_fallback",
        },
    )

    # Agentes individuales → END
    for node in ["handle_hr", "handle_tech", "handle_finance", "handle_legal"]:
        workflow.add_edge(node, END)

    # Multi → combine → END
    workflow.add_edge("handle_multi",      "combine_responses")
    workflow.add_edge("combine_responses", END)

    # Fallback → END
    workflow.add_edge("handle_fallback", END)

    return workflow.compile()


def get_langfuse_handler(
    session_id: Optional[str] = None,
    trace_name: str = "multi-agent-query",
) -> Optional["LangfuseCallbackHandler"]:
    """
    Crea y retorna un CallbackHandler de Langfuse para tracing del flujo completo.

    Lee las credenciales desde las variables de entorno:
    - LANGFUSE_PUBLIC_KEY
    - LANGFUSE_SECRET_KEY
    - LANGFUSE_BASE_URL (o LANGFUSE_HOST)

    Cada llamada a esta función crea un handler distinto = un trace separado en Langfuse.
    Agrupa múltiples queries bajo el mismo session_id para facilitar el análisis.

    Args:
        session_id:  ID de sesión para agrupar queries relacionadas en el dashboard.
        trace_name:  Nombre del trace visible en el dashboard (default: "multi-agent-query").

    Returns:
        LangfuseCallbackHandler configurado, o None si Langfuse no está disponible o está desactivado.
    """
    if not _LANGFUSE_AVAILABLE:
        logger.warning("Langfuse no disponible — retornando None")
        return None

    if not LANGFUSE_CONFIG.get("enabled", True):
        logger.info("Langfuse desactivado por configuración")
        return None

    # El .env puede usar LANGFUSE_BASE_URL o LANGFUSE_HOST — soportamos ambos
    host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL")

    handler = LangfuseCallbackHandler(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        host=host,
        session_id=session_id,
        trace_name=trace_name,
    )

    logger.info("Langfuse handler creado: session_id=%s, trace_name=%s", session_id, trace_name)
    return handler


def run_query(
    graph,
    query: str,
    langfuse_handler: Optional["LangfuseCallbackHandler"] = None,
) -> AgentState:
    """
    Ejecuta una consulta en el grafo multi-agente y devuelve el estado final.

    Cuando se pasa un langfuse_handler, LangGraph lo propaga automáticamente
    a todos los nodos del grafo: el router LLM, los retrievers y los agentes RAG
    quedan trazados de punta a punta en Langfuse.

    Args:
        graph:             Grafo LangGraph compilado por build_graph().
        query:             Consulta del empleado en lenguaje natural.
        langfuse_handler:  Handler de Langfuse para tracing (opcional).

    Returns:
        AgentState con combined_response, departments, confidence,
        reasoning, responses y source_documents.
    """
    initial_state: AgentState = {
        "query":             query,
        "departments":       [],
        "sub_queries":       {},
        "confidence":        0.0,
        "reasoning":         "",
        "responses":         {},
        "source_documents":  {},
        "combined_response": "",
        "error":             "",
    }

    # Pasar el handler como callback en el config del grafo.
    # LangGraph propaga los callbacks a todos los nodos automáticamente.
    invoke_config = {}
    if langfuse_handler:
        invoke_config["callbacks"] = [langfuse_handler]

    return graph.invoke(initial_state, config=invoke_config)
