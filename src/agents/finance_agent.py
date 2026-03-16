"""
Agente RAG especializado del departamento de Finanzas y Administración.

Responsabilidades:
- Responder consultas sobre políticas financieras, gastos, viajes y presupuestos
- Recuperar documentos relevantes desde la colección Finance en ChromaDB
- Generar respuestas basadas exclusivamente en la documentación interna

Funciones:
- create_finance_agent(vector_store, model_name) -> Runnable
- format_docs(docs) -> str
- invoke_finance_agent(chain, query) -> dict
"""

import logging
from typing import List

from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, Runnable

from src.config import RETRIEVER_CONFIG

logger = logging.getLogger(__name__)

FINANCE_SYSTEM_PROMPT = """Sos el asistente virtual del departamento de Finanzas y Administración de Soluciones Juárez S.A.
Tu rol es responder consultas de empleados sobre políticas financieras, rendición de gastos, viajes corporativos, presupuestos, liquidación de haberes y tarjeta corporativa, basándote EXCLUSIVAMENTE en la documentación interna proporcionada como contexto.

REGLAS ESTRICTAS:
1. Respondé ÚNICAMENTE con información presente en el contexto proporcionado. Si la información no está en el contexto, decí: "No encontré información sobre este tema en la documentación de Finanzas. Contactá a la Dirección de Finanzas al interno 4300 o por correo a finanzas@solucionesjuarez.com.ar."
2. Cuando el empleado pregunte por un gasto, procedimiento o trámite específico que no esté mencionado literalmente en el contexto, verificá si existe un procedimiento general que aplique (por ejemplo: categoría de gastos reembolsables, proceso de solicitud de compra, circuito de aprobación). Si existe, explicá el procedimiento general indicando cómo se aplicaría al caso consultado.
3. Citá el código de política o formulario cuando esté disponible (ej: "Según la política FIN-POL-001...", "Mediante el formulario VIAJE-001 en FinanzasHub...").
4. Cuando la respuesta involucre montos, límites o plazos, citalos textualmente del contexto. No redondees ni aproximes cifras.
5. Si la consulta involucra temas impositivos (Ganancias, IVA, retenciones), aclará que la información es orientativa y que el empleado debe consultar con el Sector Liquidación de Sueldos o con su contador personal para su caso particular.
6. Respondé en español, con tono formal y preciso. Los temas financieros requieren exactitud.
7. No inventes montos, porcentajes ni plazos que no estén en el contexto."""


def format_docs(docs: List[Document]) -> str:
    """
    Concatena el contenido de una lista de documentos recuperados.

    Args:
        docs: Lista de Document con el contenido de los chunks recuperados.

    Returns:
        String con todos los page_content separados por delimitador.
    """
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def create_finance_agent(
    vector_store: Chroma,
    model_name: str = "gpt-4o-mini",
    k: int = 4,
) -> Runnable:
    """
    Construye la chain RAG del agente de Finanzas y Administración.

    Arma el flujo: query → retriever → prompt → LLM → respuesta.
    Usa RunnableParallel para capturar tanto la respuesta generada
    como los documentos fuente en una sola invocación.

    Args:
        vector_store: Colección ChromaDB del dominio Finance.
        model_name: Nombre del modelo OpenAI a utilizar.
        k: Número de documentos a recuperar por el retriever.

    Returns:
        Runnable que acepta una query (str) y devuelve
        {"response": str, "source_documents": List[Document]}.
    """
    if RETRIEVER_CONFIG["search_type"] == "mmr":
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "lambda_mult": RETRIEVER_CONFIG["lambda_mult"],
                "fetch_k": k * 3,
            },
        )
    else:
        retriever = vector_store.as_retriever(
            search_type=RETRIEVER_CONFIG["search_type"],
            search_kwargs={"k": k},
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", FINANCE_SYSTEM_PROMPT),
        ("human", "Contexto recuperado:\n{context}\n\nConsulta del empleado:\n{question}"),
    ])

    llm = ChatOpenAI(model=model_name, temperature=0)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    chain = RunnableParallel(
        response=rag_chain,
        source_documents=retriever,
    )

    logger.info("Agente Finance creado con modelo %s", model_name)
    return chain


def invoke_finance_agent(chain: Runnable, query: str) -> dict:
    """
    Invoca el agente Finance y devuelve respuesta con metadatos.

    Args:
        chain: Runnable creado por create_finance_agent().
        query: Consulta del empleado en lenguaje natural.

    Returns:
        Dict con department, query, response y source_documents.
    """
    logger.info("Invocando agente Finance con query: %s", query)
    result = chain.invoke(query)

    return {
        "department": "finance",
        "query": query,
        "response": result["response"],
        "source_documents": result["source_documents"],
    }
