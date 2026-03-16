#!/usr/bin/env python3
"""
Script de validación: Re-ingesta RAG con parámetros optimizados.

Verificación de la solución:
1. Parámetros mejorados (chunk_size=1000, overlap=150)
2. Query 1: Vacaciones → Debe traer vacation_policy.txt
3. Query 2: VPN → Debe traer vpn_setup.txt
"""

import os
import sys
import shutil

# Verificar que estamos en el directorio correcto
if not os.path.exists("src/rag"):
    print("❌ Error: Ejecutar desde la raíz del proyecto")
    sys.exit(1)

print("\n" + "="*75)
print("VALIDACIÓN: RE-INGESTA CON PARÁMETROS OPTIMIZADOS")
print("="*75)

# Verificar .env
if not os.path.exists(".env"):
    print("\n⚠️  Advertencia: No se encontró .env")
    print("   Asegúrate de que OPENAI_API_KEY esté configurada")

# Paso 1: Limpiar vector stores antiguos
print("\n📝 Paso 1: Limpiar vector stores antiguos...")
if os.path.exists("./chroma_db"):
    shutil.rmtree("./chroma_db")
    print("   ✓ Carpeta chroma_db/ eliminada")
else:
    print("   ℹ️  chroma_db/ no existía")

# Paso 2: Mostrar configuración
print("\n📋 Paso 2: Configuración de parámetros...")
print("""
   Parámetros de chunking:
   • chunk_size: 1000 caracteres (optimizado para mantener secciones completas)
   • chunk_overlap: 150 caracteres (preserva contexto)
   
   Separadores (en orden de prioridad):
   1. \\n## (headers markdown nivel 2)
   2. \\n### (headers markdown nivel 3)
   3. \\n\\n (saltos dobles - secciones)
   4. \\n (saltos simples - párrafos)
   5. (espacio)
   
   Retriever config:
   • k: 4 documentos a recuperar
   • search_type: similarity (búsqueda por similitud de coseno)
""")

# Paso 3: Instrucciones de ejecución
print("📌 Paso 3: Ejecutar en Jupyter Notebook...")
print("""
   Para validar la solución, ejecuta en el notebook:
   
   jupyter notebook multi_agent_system.ipynb
   
   Luego ejecuta en orden:
   1. Celda "Setup e imports"
   2. Celda "Carga y splitting"  
   3. Celda "Crear vector stores" (ACTUALIZADA)
   4. Celda "Probar retrievers" (ACTUALIZADA)
   
   Resultados esperados:
   
   ✓ QUERY 1: "¿Cuántos días de vacaciones...?"
     → Primer chunk DEBE ser de vacation_policy.txt
     
   ✓ QUERY 2: "¿Cómo me conecto a la VPN...?"
     → Primer chunk DEBE ser de vpn_setup.txt
""")

print("\n" + "="*75)
print("✅ Validación lista. Ejecuta el notebook para verificar los resultados.")
print("="*75 + "\n")

