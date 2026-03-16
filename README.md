# Multi-Agent RAG Router

Sistema multi-agente de enrutamiento inteligente de consultas empresariales para **Soluciones Juárez S.A.**
Un orquestador LangGraph clasifica la intención del usuario y rutea a agentes RAG especializados (RRHH, IT, Finanzas, Legal) con documentación interna en ChromaDB, observabilidad con Langfuse y evaluación automatizada de calidad.

---

## Arquitectura

```
Usuario
  │
  ▼
┌─────────────────────────────────────────────────────────┐
│                  ORQUESTADOR (LangGraph)                 │
│                                                         │
│  ┌──────────────────────────────────────────────────┐   │
│  │  CLASIFICADOR  (GPT-4o-mini · temperature=0)     │   │
│  │  Few-shot prompt → JSON {departments, sub_queries│   │
│  │  confidence, reasoning}                          │   │
│  └───────────────────┬──────────────────────────────┘   │
│                      │                                  │
│         ┌────────────┼────────────┐                     │
│         │            │            │                     │
│    confianza    1 departamento  2+ departamentos         │
│    < 0.6        clasificado     clasificados             │
│         │            │            │                     │
│         ▼            ▼            ▼                     │
│    [fallback]  [agente único]  [handle_multi]           │
│                                  (sub-query             │
│                                   por dept)             │
│                      │            │                     │
│                      └─────┬──────┘                     │
│                            │                            │
│                  ┌─────────┴──────────┐                 │
│                  │  AGENTE RAG dept.  │                 │
│                  │ (GPT-4o-mini · 0.3)│                 │
│                  │  Retriever MMR     │                 │
│                  │  ChromaDB k=5      │                 │
│                  └─────────┬──────────┘                 │
└────────────────────────────┼────────────────────────────┘
                             │
                             ▼
                        Respuesta + fuentes
```

### Grafo de Orquestación (LangGraph)

![Arquitectura del Grafo](docs/graph_architecture.png)

### Flujo detallado

| Paso | Componente | Detalle |
|------|-----------|---------|
| 1 | Clasificación | Router LLM (temperature=0) devuelve JSON con `departments`, `sub_queries`, `confidence` y `reasoning` |
| 2 | Routing condicional | `confidence < 0.6` → fallback · 1 dept → agente único · 2+ depts → `handle_multi` |
| 3 | Multi-departamento | `handle_multi` invoca cada agente con su `sub_query` específica en paralelo secuencial, luego `combine_responses` une los resultados |
| 4 | Retrieval | MMR (`lambda_mult=0.7`, `fetch_k=15`) sobre colección ChromaDB del departamento, retorna k=5 chunks |
| 5 | Generación | Agente RAG con prompt especializado por dominio, responde basándose exclusivamente en el contexto recuperado |

---

## Tecnologías

| Componente | Tecnología | Versión |
|-----------|-----------|---------|
| Orquestación de agentes | LangGraph | ≥ 0.2 |
| Cadenas RAG | LangChain | 0.2.0 |
| Modelo de clasificación | OpenAI GPT-4o-mini | temperature=0 |
| Modelo de generación | OpenAI GPT-4o-mini | temperature=0.3 |
| Embeddings | OpenAI text-embedding-3-large | — |
| Vector store | ChromaDB | 0.4.24 |
| Observabilidad | Langfuse | 2.60.10 |
| Evaluación | LLM-as-judge (GPT-4o-mini) | — |
| Runtime | Python | 3.12 |

---

## Estructura del Proyecto

```
multi-agent-m3/
├── data/                         # Documentación interna de cada departamento
│   ├── hr_docs/                  # 13 documentos (vacaciones, conducta, acoso, etc.)
│   ├── tech_docs/                # 6 documentos (VPN, incidentes, laptops, etc.)
│   ├── finance_docs/             # 6 documentos (gastos, viajes, tarjeta, etc.)
│   └── legal_docs/               # 4 documentos (NDA, privacidad, propiedad intelectual, etc.)
│
├── src/
│   ├── config.py                 # Constantes globales: modelos, chunking, retrieval, Langfuse
│   ├── agents/
│   │   ├── orchestrator.py       # Grafo LangGraph: classify → route → agentes → combine
│   │   ├── hr_agent.py           # Agente RAG de Recursos Humanos
│   │   ├── tech_agent.py         # Agente RAG de Soporte IT
│   │   ├── finance_agent.py      # Agente RAG de Finanzas
│   │   └── legal_agent.py        # Agente RAG de Legal y Compliance
│   ├── rag/
│   │   ├── document_loader.py    # Carga y splitting de .txt con RecursiveCharacterTextSplitter
│   │   └── vector_store.py       # Creación, carga y retrieval de colecciones ChromaDB
│   └── evaluation/
│       └── evaluator.py          # LLM-as-judge: evaluate_response, evaluate_batch, push_scores_to_langfuse
│
├── multi_agent_system.ipynb      # Notebook principal (ingesta → agentes → orquestador → pruebas → eval)
├── test_queries.json             # 15 queries de prueba con expected_department y difficulty
├── requirements.txt
├── .env.example
└── README.md
```

---

## Instalación

**Requisitos:** Python 3.12, cuenta OpenAI con acceso a `gpt-4o-mini` y `text-embedding-3-large`.

```bash
# 1. Clonar el repositorio
git clone <repo-url>
cd multi-agent-m3

# 2. Crear entorno virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar variables de entorno
cp .env.example .env
# Editar .env con las API keys (ver sección Configuración)

# 5. Abrir el notebook
jupyter notebook multi_agent_system.ipynb
```

---

## Configuración

Completar el archivo `.env` con las siguientes variables:

```env
# Requerido — sin esto el sistema no puede embedear ni generar respuestas
OPENAI_API_KEY=sk-...

# Opcional — habilita tracing y observabilidad en Langfuse
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://us.cloud.langfuse.com   # o https://hipaa.cloud.langfuse.com

# Opcional — valores por defecto ya configurados en src/config.py
LOG_LEVEL=INFO
CHROMA_DB_PATH=./chroma_db
```

Los parámetros del pipeline (chunk size, k de retrieval, modelos) se centralizan en `src/config.py` y no requieren modificación para ejecutar el proyecto.

---

## Uso

Ejecutar las celdas del notebook `multi_agent_system.ipynb` en orden:

| # | Sección | Descripción |
|---|---------|-------------|
| 1 | **Setup** | Carga de dependencias y variables de entorno |
| 2 | **Limpieza** | Elimina `chroma_db/` anterior para re-ingestar desde cero |
| 3 | **Verificación de config** | Imprime chunk_size, embedding model y search_type |
| 4 | **Carga de documentos** | Lee `.txt` de `data/`, divide en chunks (1500 chars, overlap 200) |
| 5 | **Creación de vector stores** | Embebea chunks con `text-embedding-3-large` y persiste en ChromaDB |
| 6 | **Validación de retrievers** | Prueba queries de diagnóstico sobre cada colección |
| 7 | **Agentes RAG** | Crea y prueba los 4 agentes especializados individualmente |
| 8 | **Orquestador** | Construye el grafo LangGraph, visualiza la topología, corre 10 queries + 2 edge cases |
| 9 | **Pruebas** | Ejecuta las 15 queries de `test_queries.json`, calcula accuracy total y por departamento/dificultad |
| 10 | **Langfuse** | Inicializa handler, corre 4 queries trazadas, envía al dashboard |
| 11 | **Evaluación (Bonus)** | LLM-as-judge evalúa relevance/completeness/accuracy (1-10), muestra métricas agregadas |

> **Nota:** La primera ejecución (paso 5) tarda ~2-3 minutos por el proceso de embedding. Las siguientes ejecuciones cargan las colecciones ya persistidas desde disco sin re-embedear.

---

## Decisiones Técnicas

**LangGraph sobre LCEL puro**
El routing condicional (1 dept vs multi vs fallback) y el estado compartido entre nodos (`AgentState`) son casos de uso nativos de LangGraph. Con LCEL puro se requeriría lógica imperativa para el branching, perdiendo la trazabilidad del grafo y la visualización ASCII del flujo.

**ChromaDB local**
Sin infraestructura externa: persiste en `./chroma_db/` como archivos SQLite. Ideal para proyecto académico sin necesidad de servidor. La API es compatible con LangChain sin adaptadores adicionales.

**text-embedding-3-large sobre text-embedding-3-small**
Durante el desarrollo se detectó que `small` producía scores en un rango plano (1.87–1.96 para todos los chunks de HR), haciendo imposible discriminar semánticamente. Con `large` el rango se amplía (1.09–1.40), permitiendo que `harassment_policy` rankee en posición 1 para queries de acoso vs posición 20+ con `small`.

**chunk_size=1500 con overlap=200**
Los documentos internos tienen secciones con header + tabla + lista de items. Con `chunk_size=500` las tablas se cortaban a la mitad y el contexto llegaba incompleto al LLM. Con 1500 chars cada chunk captura una sección completa, preservando montos, plazos y códigos de política que el agente necesita para responder con precisión.

**MMR sobre similarity pura**
Con similarity pura, los top-5 chunks frecuentemente eran variaciones del mismo párrafo (ej: 5 fragmentos del mismo artículo de vacaciones). MMR (`lambda_mult=0.7`) penaliza la redundancia y trae chunks de secciones distintas, mejorando la completeness de la respuesta.

**Dos instancias de LLM separadas**
El router (`temperature=0`) necesita determinismo total para clasificar de forma consistente. Los agentes RAG (`temperature=0.3`) necesitan un poco de variación para generar respuestas con tono natural sin ser robóticos. Configurar ambos desde `src/config.py` permite ajustar independientemente sin tocar el código de los agentes.

**Langfuse para observabilidad**
Pasando `config={"callbacks": [handler]}` a `graph.invoke()`, LangGraph propaga el callback a todos los nodos automáticamente: el router LLM, los retrievers y los agentes RAG quedan trazados sin modificar ningún archivo de agente. Permite identificar misclassifications, retrieval fallido y cuellos de botella de latencia desde el dashboard.

---

## Limitaciones Conocidas

- **Tech tiene 47 chunks** (por debajo del target de 50) debido a solo 6 archivos fuente disponibles para ese departamento.
- **Los embeddings en español** tienen menor precisión que en inglés incluso con `text-embedding-3-large`; queries con jerga regional argentina pueden no recuperar el chunk óptimo.
- **Sin persistencia de sesión**: cada ejecución del notebook comienza con un `AgentState` limpio. El historial de conversación no se preserva entre queries.
- **Documentos sintéticos**: adaptados de templates reales de Soluciones Juárez S.A.; la cobertura temática es representativa pero no exhaustiva.
- **Langfuse Score API** requiere `trace_id` explícito; en el notebook está implementado como código comentado listo para usar cuando se disponibilice el `trace_id` desde `handler.get_trace_url()`.

---

## Ejemplos de Consultas

**Query HR — fácil**
```
¿Cuántos días de vacaciones me corresponden con 8 años de antigüedad?
```
> Según la política HR-POL-002 (Política de Vacaciones y Licencias), con 8 años de antigüedad te corresponden **20 días hábiles** de vacaciones anuales...

---

**Query Finance — media**
```
Voy a viajar a Córdoba por trabajo, ¿qué necesito?
```
> Para viajes corporativos nacionales debés completar el formulario **VIAJE-001** en FinanzasHub con al menos 48 hs de anticipación. El límite diario para alojamiento es de **$45.000** y para viáticos de **$18.000**...

---

**Query Legal — difícil**
```
¿Qué datos de clientes puedo compartir con un partner?
```
> Según la política **LEG-POL-003** (Protección de Datos Personales) y la Ley N° 25.326, solo podés compartir datos con un partner si existe un acuerdo de tratamiento de datos firmado y el cliente otorgó consentimiento explícito...

---

**Query multi-departamento — hard**
```
¿Cuántos días de vacaciones tengo y cómo rindo un gasto de almuerzo?
```
> **📋 Recursos Humanos:** Con tu antigüedad te corresponden N días hábiles según la política HR-POL-002...
>
> **💰 Finanzas:** Para rendir un almuerzo de negocios completá el formulario **GASTO-001** dentro de las 48 hs. El límite para almuerzos con clientes es de **$12.000**...
