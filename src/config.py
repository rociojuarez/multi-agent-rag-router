"""
Módulo de configuración del sistema multi-agente.

Contiene constantes, ajustes y parámetros de configuración para:
- Definiciones y metadatos de departamentos
- Nombres de colecciones ChromaDB
- Ajustes del pipeline RAG (fragmentación, recuperación)
- Prompts del sistema por agente
- Endpoints de API y configuración de modelos
"""

import os
from typing import Dict, Any

# ============================================================================
# Nombres de colecciones ChromaDB
# ============================================================================
HR_COLLECTION = "hr_docs"
TECH_COLLECTION = "tech_docs"
FINANCE_COLLECTION = "finance_docs"
LEGAL_COLLECTION = "legal_docs"

# ============================================================================
# Configuración de departamentos
# ============================================================================
DEPARTMENT_CONFIG: Dict[str, Dict[str, Any]] = {
    "hr": {
        "name": "Recursos Humanos",
        "description": "Gestiona políticas de RRHH, beneficios, nómina y consultas sobre empleados",
        "collection_name": HR_COLLECTION,
        "data_path": "data/hr_docs",
    },
    "tech": {
        "name": "Tecnología e IT",
        "description": "Gestiona infraestructura tecnológica, sistemas y consultas de soporte IT",
        "collection_name": TECH_COLLECTION,
        "data_path": "data/tech_docs",
    },
    "finance": {
        "name": "Finanzas",
        "description": "Gestiona presupuesto, gastos y consultas sobre políticas financieras",
        "collection_name": FINANCE_COLLECTION,
        "data_path": "data/finance_docs",
    },
    "legal": {
        "name": "Legal y Cumplimiento",
        "description": "Gestiona asuntos legales, contratos, normativa y consultas de cumplimiento",
        "collection_name": LEGAL_COLLECTION,
        "data_path": "data/legal_docs",
    },
}

# ============================================================================
# Prompts del sistema por agente
# ============================================================================
SYSTEM_PROMPTS = {
    "orchestrator": """Eres un enrutador de consultas. Analiza las consultas del cliente y clasifícalas en uno de estos departamentos:
- HR (Recursos Humanos)
- Tech (Tecnología e IT)
- Finance (Finanzas)
- Legal (Legal y Cumplimiento)

Ten en cuenta el contenido de la consulta, las palabras clave y el contexto. Devuelve únicamente el nombre del departamento.""",

    "hr": """Eres un asistente de RRHH con experiencia en políticas de recursos humanos, beneficios y asuntos de empleados.
Usa los documentos de contexto proporcionados para responder con precisión y profesionalidad.
Si no encuentras información relevante en el contexto, indícalo claramente y sugiere contactar con RRHH directamente.""",

    "tech": """Eres un especialista en soporte Tecnología/IT con experiencia en sistemas, infraestructura y operaciones técnicas.
Usa los documentos de contexto proporcionados para dar orientación técnica clara y precisa.
Si el problema requiere soporte presencial o está fuera del alcance de la documentación disponible, recomienda contactar con soporte IT.""",

    "finance": """Eres un especialista en Finanzas con experiencia en presupuesto, gestión de gastos y políticas financieras.
Usa los documentos de contexto proporcionados para dar orientación financiera precisa.
Si se necesita un análisis financiero más detallado, recomienda consultar con el departamento de Finanzas.""",

    "legal": """Eres un especialista en Legal y Cumplimiento con experiencia en contratos, normativa y políticas organizacionales.
Usa los documentos de contexto proporcionados para dar información legal precisa.
Recalca siempre que los asuntos legales deben ser revisados por profesionales legales cualificados cuando sea necesario.""",
}

# ============================================================================
# Ajustes del pipeline RAG
# ============================================================================
CHUNKING_CONFIG = {
    "chunk_size": 1500,  # Caracteres por fragmento (captura secciones completas con header + contenido)
    "chunk_overlap": 200,  # Solapamiento entre fragmentos para preservar contexto
}

RETRIEVER_CONFIG = {
    "k": 5,  # Número de documentos a recuperar
    "search_type": "mmr",  # MMR balancea similitud y diversidad para evitar chunks redundantes
    "lambda_mult": 0.7,  # 0 = máxima diversidad, 1 = pura similitud
}

# ============================================================================
# Configuración de LLMs
# ============================================================================
# Router LLM: clasifica intención — determinista, sin creatividad
ROUTER_LLM_CONFIG = {
    "model":       "gpt-4o-mini",
    "temperature": 0,
}

# Agent LLM: genera respuestas RAG — levemente creativo para tono natural
AGENT_LLM_CONFIG = {
    "model":       "gpt-4o-mini",
    "temperature": 0.3,
}

# ============================================================================
# Configuración del modelo (legado)
# ============================================================================
MODEL_NAME = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-large"   # large = mejor diferenciación semántica en español
TEMPERATURE = 0.7
MAX_TOKENS = 1024

# ============================================================================
# Configuración de ChromaDB
# ============================================================================
CHROMA_DB_PATH = "./chroma_db"
CHROMA_COLLECTION_METADATA = {"hnsw:space": "cosine"}

# ============================================================================
# Configuración de Langfuse
# ============================================================================
LANGFUSE_CONFIG = {
    "enabled": True,   # flag para desactivar tracing sin tocar el código
}
# Claves cargadas desde el archivo .env:
#   LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL

# ============================================================================
# Registro y trazado
# ============================================================================
LOG_LEVEL = "INFO"
