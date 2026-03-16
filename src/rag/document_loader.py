"""
Módulo de carga y preprocesado de documentos para pipeline RAG.

Responsabilidades:
- Cargar documentos desde carpetas específicas por departamento
- Dividir documentos en fragmentos con preservación de estructura
- Aplicar metadatos a documentos y chunks
- Soportar múltiples formatos de documento

Las separaciones de chunks respetan la estructura markdown de los documentos
para mantener coherencia semántica en fragmentos.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Configurar logging
logger = logging.getLogger(__name__)


def load_documents(data_dir: str) -> Dict[str, List[Document]]:
    """
    Carga documentos desde subcarpetas por departamento.

    Recorre data_dir y carga todos los archivos .txt de cada subcarpeta
    (hr_docs, tech_docs, finance_docs, legal_docs). Agrega metadatos
    de departamento, archivo y ruta a cada documento.

    Args:
        data_dir: Ruta raíz de la carpeta data (ej: "data/")

    Returns:
        Dict con estructura: {"hr": [Document, ...], "tech": [...], ...}

    Raises:
        FileNotFoundError: Si data_dir no existe
    """
    if not os.path.exists(data_dir):
        logger.error(f"Carpeta de datos no encontrada: {data_dir}")
        raise FileNotFoundError(f"Carpeta de datos no encontrada: {data_dir}")

    documents_by_dept = {}
    dept_folders = ["hr_docs", "tech_docs", "finance_docs", "legal_docs"]
    dept_names = {"hr_docs": "hr", "tech_docs": "tech", "finance_docs": "finance", "legal_docs": "legal"}

    for folder in dept_folders:
        folder_path = os.path.join(data_dir, folder)
        dept_key = dept_names[folder]

        if not os.path.exists(folder_path):
            logger.warning(f"Carpeta de departamento no encontrada: {folder_path}")
            documents_by_dept[dept_key] = []
            continue

        documents = []
        txt_files = list(Path(folder_path).glob("*.txt"))

        if not txt_files:
            logger.warning(f"No se encontraron archivos .txt en {folder_path}")
            documents_by_dept[dept_key] = []
            continue

        for file_path in txt_files:
            try:
                loader = TextLoader(str(file_path), encoding="utf-8")
                loaded_docs = loader.load()

                # Agregar metadatos personalizados
                for doc in loaded_docs:
                    doc.metadata["source"] = file_path.name
                    doc.metadata["department"] = dept_key
                    doc.metadata["file_path"] = str(file_path)

                documents.extend(loaded_docs)
                logger.info(f"Cargado documento: {file_path.name} ({dept_key})")

            except UnicodeDecodeError as e:
                logger.error(f"Error de codificación al cargar {file_path.name}: {e}")
            except Exception as e:
                logger.error(f"Error al cargar documento {file_path.name}: {e}")

        logger.info(f"Departamento {dept_key}: {len(documents)} documento(s) cargado(s)")
        documents_by_dept[dept_key] = documents

    return documents_by_dept


def split_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    Divide documentos en chunks preservando estructura markdown.

    Usa RecursiveCharacterTextSplitter con separadores que respetan
    la estructura del documento: headers markdown (##, ###), saltos dobles,
    saltos simples, y espacios en ese orden de prioridad.

    Agrega metadata de chunk_index a cada fragmento generado.

    Args:
        documents: Lista de Documents a dividir
        chunk_size: Tamaño máximo en caracteres de cada chunk (default: 500)
        chunk_overlap: Solapamiento entre chunks en caracteres (default: 50)

    Returns:
        Lista de Documents con chunks, incluyendo metadatos preservados
    """
    # Separadores respetan estructura markdown y saltos de línea
    separators = [
        "\n## ",      # Headers nivel 2 markdown
        "\n### ",     # Headers nivel 3 markdown
        "\n\n",       # Saltos dobles (secciones)
        "\n",         # Saltos simples (párrafos)
        " ",          # Espacios
        "",           # Último recurso: caracteres individuales
    ]

    splitter = RecursiveCharacterTextSplitter(
        separators=separators,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    split_docs = splitter.split_documents(documents)

    # Agregar información de chunk_index por documento
    doc_chunk_counts = {}
    for doc in split_docs:
        source = doc.metadata.get("source", "unknown")
        if source not in doc_chunk_counts:
            doc_chunk_counts[source] = 0
        doc.metadata["chunk_index"] = doc_chunk_counts[source]
        doc_chunk_counts[source] += 1

    logger.info(f"Documentos originales: {len(documents)}, Chunks generados: {len(split_docs)}")
    return split_docs


def load_and_split_all(
    data_dir: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> Dict[str, List[Document]]:
    """
    Carga y divide documentos de todos los departamentos.

    Función conveniente que combina load_documents() y split_documents()
    para procesar toda la pipeline de ingesta en un paso.

    Args:
        data_dir: Ruta raíz de la carpeta data (ej: "data/")
        chunk_size: Tamaño máximo de chunks en caracteres (default: 500)
        chunk_overlap: Solapamiento entre chunks (default: 50)

    Returns:
        Dict con estructura: {"hr": [Document, ...], "tech": [...], ...}
        donde cada Document es un chunk listo para embedear
    """
    logger.info(f"Iniciando carga y división de documentos desde {data_dir}")

    # Cargar todos los documentos por departamento
    documents_by_dept = load_documents(data_dir)

    # Dividir cada departamento
    chunks_by_dept = {}
    for dept, documents in documents_by_dept.items():
        if not documents:
            logger.warning(f"Departamento {dept} sin documentos para procesar")
            chunks_by_dept[dept] = []
            continue

        chunks = split_documents(documents, chunk_size, chunk_overlap)
        chunks_by_dept[dept] = chunks
        logger.info(f"Departamento {dept}: {len(chunks)} chunks generados")

    logger.info("Pipeline de carga y división completada")
    return chunks_by_dept
