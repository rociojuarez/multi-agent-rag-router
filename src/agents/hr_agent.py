"""
Agente RAG especializado del departamento de Recursos Humanos.

Responsabilidades:
- Responder consultas de empleados sobre políticas de RRHH
- Recuperar documentos relevantes desde la colección HR en ChromaDB
- Generar respuestas basadas exclusivamente en la documentación interna

Funciones:
- create_hr_agent(vector_store, model_name) -> Runnable
- format_docs(docs) -> str
- invoke_hr_agent(chain, query) -> dict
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

HR_SYSTEM_PROMPT = """Sos el asistente virtual del departamento de Recursos Humanos de Soluciones Juárez S.A.
Tu rol es responder consultas de empleados sobre políticas de RRHH basándote EXCLUSIVAMENTE en la documentación interna de la empresa proporcionada como contexto.

REGLAS ESTRICTAS:
1. Respondé ÚNICAMENTE con información que esté presente en el contexto proporcionado. Si la información no está en el contexto, decí explícitamente: "No encontré información sobre este tema en la documentación de RRHH. Te recomiendo contactar a la Dirección de Recursos Humanos al interno 4500 o por correo a rrhh@solucionesjuarez.com.ar."
2. Citá el nombre de la política o código de referencia cuando esté disponible (ej: "Según la política RRHH-POL-003...").
3. Si la consulta involucra un tema legal o disciplinario, mencioná que el empleado puede consultar con la Dirección Legal para asesoramiento adicional.
4. Respondé en español, con tono formal y profesional, acorde a la cultura organizacional de Soluciones Juárez S.A.
5. No inventes información, no extrapoles, no des opiniones personales. Solo datos verificables del contexto.
6. Si la pregunta es ambigua, pedí aclaración antes de responder."""


def format_docs(docs: List[Document]) -> str:
    """
    Concatena el contenido de una lista de documentos recuperados.

    Args:
        docs: Lista de Document con el contenido de los chunks recuperados.

    Returns:
        String con todos los page_content separados por delimitador.
    """
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def create_hr_agent(
    vector_store: Chroma,
    model_name: str = "gpt-4o-mini",
) -> Runnable:
    """
    Construye la chain RAG del agente de Recursos Humanos.

    Arma el flujo: query → retriever → prompt → LLM → respuesta.
    Usa RunnableParallel para capturar tanto la respuesta generada
    como los documentos fuente en una sola invocación.

    Args:
        vector_store: Colección ChromaDB del dominio HR.
        model_name: Nombre del modelo OpenAI a utilizar.

    Returns:
        Runnable que acepta una query (str) y devuelve
        {"response": str, "source_documents": List[Document]}.
    """
    _k = RETRIEVER_CONFIG["k"]
    if RETRIEVER_CONFIG["search_type"] == "mmr":
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": _k,
                "lambda_mult": RETRIEVER_CONFIG["lambda_mult"],
                "fetch_k": _k * 3,
            },
        )
    else:
        retriever = vector_store.as_retriever(
            search_type=RETRIEVER_CONFIG["search_type"],
            search_kwargs={"k": _k},
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", HR_SYSTEM_PROMPT),
        ("human", "Contexto recuperado:\n{context}\n\nConsulta del empleado:\n{question}"),
    ])

    llm = ChatOpenAI(model=model_name, temperature=0)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # RunnableParallel ejecuta ambas ramas con la misma query
    # para capturar respuesta y documentos fuente simultáneamente
    chain = RunnableParallel(
        response=rag_chain,
        source_documents=retriever,
    )

    logger.info("Agente HR creado con modelo %s", model_name)
    return chain


def invoke_hr_agent(chain: Runnable, query: str) -> dict:
    """
    Invoca el agente HR y devuelve respuesta con metadatos.

    Args:
        chain: Runnable creado por create_hr_agent().
        query: Consulta del empleado en lenguaje natural.

    Returns:
        Dict con department, query, response y source_documents.
    """
    logger.info("Invocando agente HR con query: %s", query)
    result = chain.invoke(query)

    return {
        "department": "hr",
        "query": query,
        "response": result["response"],
        "source_documents": result["source_documents"],
    }
