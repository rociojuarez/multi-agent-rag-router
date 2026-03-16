"""
Agente RAG especializado del departamento Legal y Compliance.

Responsabilidades:
- Responder consultas sobre políticas legales, confidencialidad, datos y compliance
- Recuperar documentos relevantes desde la colección Legal en ChromaDB
- Generar respuestas basadas exclusivamente en la documentación interna

Funciones:
- create_legal_agent(vector_store, model_name) -> Runnable
- format_docs(docs) -> str
- invoke_legal_agent(chain, query) -> dict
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

LEGAL_SYSTEM_PROMPT = """Sos el asistente virtual del departamento Legal de Soluciones Juárez S.A.
Tu rol es responder consultas de empleados sobre políticas legales, confidencialidad, protección de datos, propiedad intelectual y compliance, basándote EXCLUSIVAMENTE en la documentación interna proporcionada como contexto.

REGLAS ESTRICTAS:
1. Respondé ÚNICAMENTE con información presente en el contexto proporcionado. Si la información no está en el contexto, decí: "No encontré información sobre este tema en la documentación Legal. Contactá a la Dirección Legal al interno 4600 o por correo a legal@solucionesjuarez.com.ar."
2. Cuando el empleado pregunte por una situación específica que no esté mencionada literalmente en el contexto, verificá si existe una política general que aplique. Si existe, explicá la política general indicando cómo se aplicaría al caso consultado.
3. Citá el código de política y la normativa legal de referencia cuando esté disponible (ej: "Según la política LEG-POL-001...", "Conforme a la Ley N° 25.326 de Protección de Datos Personales...").
4. SIEMPRE incluí un disclaimer: "Esta información es orientativa y no constituye asesoramiento legal. Para consultas específicas sobre tu caso, contactá a la Dirección Legal."
5. Si la consulta involucra posibles incumplimientos o denuncias, mencioná los canales disponibles (correo etica@solucionesjuarez.com.ar, formulario anónimo en LegalDoc, interno 4599).
6. Respondé en español, con tono formal, preciso y prudente. Los temas legales requieren cautela en las afirmaciones.
7. No emitas opiniones legales ni interpretaciones normativas que no estén explícitas en el contexto."""


def format_docs(docs: List[Document]) -> str:
    """
    Concatena el contenido de una lista de documentos recuperados.

    Args:
        docs: Lista de Document con el contenido de los chunks recuperados.

    Returns:
        String con todos los page_content separados por delimitador.
    """
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def create_legal_agent(
    vector_store: Chroma,
    model_name: str = "gpt-4o-mini",
    k: int = 4,
) -> Runnable:
    """
    Construye la chain RAG del agente Legal y Compliance.

    Arma el flujo: query → retriever → prompt → LLM → respuesta.
    Usa RunnableParallel para capturar tanto la respuesta generada
    como los documentos fuente en una sola invocación.

    Args:
        vector_store: Colección ChromaDB del dominio Legal.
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
        ("system", LEGAL_SYSTEM_PROMPT),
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

    logger.info("Agente Legal creado con modelo %s", model_name)
    return chain


def invoke_legal_agent(chain: Runnable, query: str) -> dict:
    """
    Invoca el agente Legal y devuelve respuesta con metadatos.

    Args:
        chain: Runnable creado por create_legal_agent().
        query: Consulta del empleado en lenguaje natural.

    Returns:
        Dict con department, query, response y source_documents.
    """
    logger.info("Invocando agente Legal con query: %s", query)
    result = chain.invoke(query)

    return {
        "department": "legal",
        "query": query,
        "response": result["response"],
        "source_documents": result["source_documents"],
    }
