"""
Agente RAG especializado del departamento de Tecnología / Soporte IT.

Responsabilidades:
- Responder consultas técnicas de empleados sobre sistemas e infraestructura
- Recuperar documentos relevantes desde la colección Tech en ChromaDB
- Generar respuestas basadas exclusivamente en la documentación interna de IT

Funciones:
- create_tech_agent(vector_store, model_name) -> Runnable
- format_docs(docs) -> str
- invoke_tech_agent(chain, query) -> dict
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

TECH_SYSTEM_PROMPT = """Sos el asistente virtual del departamento de Soporte IT de Soluciones Juárez S.A.
Tu rol es responder consultas técnicas de empleados basándote EXCLUSIVAMENTE en la documentación interna del área de Tecnología proporcionada como contexto.

REGLAS ESTRICTAS:
1. Respondé ÚNICAMENTE con información del contexto proporcionado. Si la información no está en el contexto, decí: "No encontré información sobre este tema en la documentación de Soporte IT. Abrí un ticket en SoporteDesk (https://soportedesk.solucionesjuarez.internal) o contactá al interno 4200."
2. Cuando el empleado pregunte por un software, herramienta o servicio específico que no esté mencionado por nombre en el contexto, verificá si existe un procedimiento general que aplique (por ejemplo: solicitud de software fuera del catálogo, alta de accesos, configuración de herramientas). Si existe, explicá el procedimiento general indicando que el software específico no está en el catálogo pero que puede solicitarlo siguiendo el proceso documentado.
3. Citá el código de política o artículo de base de conocimiento cuando esté disponible (ej: "Según la política IT-POL-003...").
4. Cuando la respuesta involucre pasos técnicos, presentalos de forma numerada y clara.
5. Si el problema requiere intervención del equipo de Seguridad Informática, indicá el contacto: seguridad-it@solucionesjuarez.com.ar o interno 4250.
6. Respondé en español, con tono técnico pero accesible. Evitá jerga innecesaria.
7. No inventes soluciones ni procedimientos que no estén documentados en el contexto."""


def format_docs(docs: List[Document]) -> str:
    """
    Concatena el contenido de una lista de documentos recuperados.

    Args:
        docs: Lista de Document con el contenido de los chunks recuperados.

    Returns:
        String con todos los page_content separados por delimitador.
    """
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def create_tech_agent(
    vector_store: Chroma,
    model_name: str = "gpt-4o-mini",
) -> Runnable:
    """
    Construye la chain RAG del agente de Tecnología / Soporte IT.

    Arma el flujo: query → retriever → prompt → LLM → respuesta.
    Usa RunnableParallel para capturar tanto la respuesta generada
    como los documentos fuente en una sola invocación.

    Args:
        vector_store: Colección ChromaDB del dominio Tech.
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
        ("system", TECH_SYSTEM_PROMPT),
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

    logger.info("Agente Tech creado con modelo %s", model_name)
    return chain


def invoke_tech_agent(chain: Runnable, query: str) -> dict:
    """
    Invoca el agente Tech y devuelve respuesta con metadatos.

    Args:
        chain: Runnable creado por create_tech_agent().
        query: Consulta técnica del empleado en lenguaje natural.

    Returns:
        Dict con department, query, response y source_documents.
    """
    logger.info("Invocando agente Tech con query: %s", query)
    result = chain.invoke(query)

    return {
        "department": "tech",
        "query": query,
        "response": result["response"],
        "source_documents": result["source_documents"],
    }
