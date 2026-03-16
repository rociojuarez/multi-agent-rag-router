# Sistema Multi-Agente de Enrutamiento de Consultas al Cliente

## Descripción

Sistema multi-agente que clasifica y enruta consultas de clientes hacia agentes especializados por departamento (RRHH, Tecnología, Finanzas, Legal). Cada agente utiliza Generación Aumentada por Recuperación (RAG) para dar respuestas precisas y contextuales a partir de bases de conocimiento departamentales.

## Arquitectura

### Componentes del sistema

- **Agente Orquestador**: Clasifica las consultas entrantes y las dirige al agente departamental correspondiente.
- **Agentes especializados**: Agentes de RRHH, Tecnología, Finanzas y Legal con cadenas RAG específicas por dominio.
- **Almacén vectorial**: ChromaDB para almacenar y recuperar documentos departamentales.
- **Orquestación**: LangGraph gestiona el flujo multi-agente y el estado de la conversación.
- **Trazabilidad**: Langfuse aporta observabilidad y capacidades de depuración.

### Stack tecnológico

- **LangChain**: Construcción de cadenas RAG y orquestación de LLM.
- **LangGraph**: Gestión del flujo de trabajo multi-agente.
- **ChromaDB**: Base de datos vectorial para búsqueda semántica.
- **OpenAI**: Modelos LLM y de embeddings.
- **Langfuse**: Trazado y depuración en producción.

## Configuración

### Requisitos previos

- Python 3.9+
- Clave API de OpenAI

### Instalación

1. Clona el repositorio y entra en el directorio del proyecto:
   ```bash
   cd project/
   ```

2. Crea un entorno virtual:
   ```bash
   python -m venv venv
   source venv/bin/activate  # En Windows: venv\Scripts\activate
   ```

3. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

4. Configura las variables de entorno:
   ```bash
   cp .env.example .env
   # Edita .env con tus claves API
   ```

5. Coloca los documentos departamentales en las carpetas de `data/`:
   - `data/hr_docs/`
   - `data/tech_docs/`
   - `data/finance_docs/`
   - `data/legal_docs/`

## Uso

### Ejecutar el sistema multi-agente

```bash
jupyter notebook multi_agent_system.ipynb
```

### Probar consultas

```bash
# Carga test_queries.json y ejecuta la evaluación
# (Ver el notebook para ejemplos de uso detallados)
```

## Configuración

### Ajustes por departamento

Edita `src/config.py` para personalizar:

- Prompts del sistema de cada agente
- Parámetros de fragmentación de documentos (chunk_size, chunk_overlap)
- Configuración del recuperador (k, search_type)
- Modelo seleccionado y temperatura

### Integración con Langfuse

Actualiza `.env` con las credenciales de Langfuse para habilitar el trazado y la observabilidad en producción.

## Limitaciones

- Las respuestas dependen de la calidad y cobertura de los documentos departamentales.
- El rendimiento del sistema depende de un preprocesado y fragmentación adecuados de los documentos.
- Consultas que abarquen varios departamentos pueden requerir intervención manual.
- Es posible que el LLM genere alucinaciones; se recomienda revisión humana en consultas sensibles.

## TODO: Secciones adicionales

- Endpoints de API (si aplica)
- Métricas de evaluación
- Guía de resolución de problemas
- Guía de contribución
