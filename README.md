<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:1E3A8A,100:0D9488&height=210&section=header&text=Zero-Shot%20Constrained%20Clustering&fontSize=36&fontColor=FFFFFF&fontAlignY=38" width="100%" alt="Banner del proyecto"/>

# Clustering con Restricciones de Tamaño Guiado por LLMs para Agrupamiento Zero-Shot de Documentos

![Python](https://img.shields.io/badge/Python-3.14.3-3776AB?style=for-the-badge&logo=python) ![Embedders](https://img.shields.io/badge/Embedders-SBERT%20%7C%20E5%20%7C%20BGE-0D9488?style=for-the-badge) ![LLM](https://img.shields.io/badge/LLM-Qwen%20%7C%20Gemma-F97316?style=for-the-badge) ![Solver](https://img.shields.io/badge/Solver-HiGHS%20%7C%20Greedy-16A34A?style=for-the-badge)

**Trabajo de titulación · Ingeniería en Computación · Universidad Politécnica Salesiana**

[Arquitectura](#arquitectura) · [Diseño experimental](#diseño-experimental) · [Instalación](#instalación) · [Ejecución](#ejecución) · [Resultados](#resultados) · [Versiones](#versiones)
</div>

## Motivación y propuesta

Se estudia la inicialización semántica mediante prototipos generados por LLMs y su combinación con asignación capacitada MILP o voraz y refinamiento iterativo. El objetivo es evaluar la calidad del agrupamiento documental, el cumplimiento de cuotas y el costo computacional frente a métodos sin guía LLM. La evaluación zero-shot no utiliza etiquetas individuales para generar los prototipos; las etiquetas intervienen en la construcción del corpus, la definición experimental de K y la evaluación.

## Arquitectura

```mermaid
flowchart TD
 D[Corpus y cuotas] --> X[01: Embeddings de documentos]
 D --> S[Submuestra sin etiquetas]
 S --> L[02: Qwen y Gemma]
 L --> P[Prototipos textuales y embeddings]
 X --> V[07: Validación de matrices]
 P --> V
 V --> E[03: Experimentos por embedder]
 E --> A[04: Análisis individual]
 A --> C[06: Comparación global]
 D -.-> B[05: Benchmark auxiliar]
```

El orquestador `scripts/main.py` coordina las etapas. Los documentos y los prototipos se representan en el mismo espacio vectorial en cada experimento.

| Embedder | Modelo Hugging Face | Dimensión |
|---|---|---:|
| `sbert` | `sentence-transformers/all-MiniLM-L6-v2` | 384 |
| `e5_base` | `intfloat/e5-base-v2` | 768 |
| `bge_large` | `BAAI/bge-large-en-v1.5` | 1024 |

Normalización L2; prefijo `query: ` para documentos y prototipos E5. Los textos de prototipos se reutilizan entre embedders. Qwen se consulta mediante Groq y Gemma mediante Ollama (`gemma3:4b`). Se emplean 60 documentos de muestra, truncados a 300 caracteres, por variante y semilla.

## Diseño experimental

| Dataset | K | N por variante | Cuotas desbalanceadas |
|---|---:|---:|---|
| AG News | 4 | 2000 | 800,600,400,200 |
| Emotion | 6 | 3000 | 850,700,550,400,300,200 |
| Multiclass Sentiment | 3 | 1500 | 800,500,200 |
| SST-5 | 5 | 2500 | 800,650,500,350,200 |
| Yahoo Answers | 10 | 5000 | 800,700,650,600,550,450,400,350,300,200 |

Cada familia tiene una variante balanceada (500 por clase) y otra desbalanceada. Escenario A: corpus balanceado y cuotas uniformes; B: corpus balanceado y cuotas diferentes; C: corpus desbalanceado y cuotas uniformes. Semillas experimentales: `42, 123, 2024, 7, 99`. Muestreo del corpus: semilla 42.

| Nivel | Configuraciones |
|---|---|
| Baseline libre | K-Means++ |
| Restringidos clásicos | KM-MILP, SCK1, CSCLP, HCAKC, K-MedoidsSC |
| Propuesta LLM | LLM-KM-MILP y LLM-Greedy-KM, cada uno con Qwen y Gemma |

Se obtienen 750 registros por embedder y 2250 en total (5 familias × 3 escenarios × 10 configuraciones × 5 semillas × 3 embedders). CSCLP y K-MedoidsSC se ejecutan una vez por escenario y sus resultados deterministas se replican en las filas de semillas: no constituyen ejecuciones independientes. Se validan 30 matrices de documentos y 300 de prototipos.

## Estructura del repositorio

```text
algoritmos_base/                  # Métodos de referencia
algoritmos_llm/                   # Métodos propuestos
scripts/
  01_generar_embeddings.py        # Corpus y embeddings
  02_prototipos_llm.py             # Prototipos textuales y vectoriales
  03_correr_experimentos.py        # Experimentos por embedder
  04_analisis_y_pruebas.py          # Estadísticas y diagnósticos
  05_generar_nuevos_embeddings.py  # Vectorización auxiliar y benchmark
  06_comparar_embedders.py          # Comparación estadística
  07_validar_embeddings.py          # Integridad de matrices
  embedders_comunes.py             # Configuración compartida
  main.py                          # Orquestador
tests/prueba_embedders.py          # Smoke test
.env.example
.gitignore
requirements.txt
requirements_entorno_original.txt
README.md
```

`datos_tesis/`, `resultados/`, `.env`, caché y respaldos se excluyen de Git. Conservar localmente los corpus y prototipos originales para reproducir exactamente los experimentos: regenerar respuestas de LLM puede producir textos distintos.

## Instalación

Entorno experimental: Windows 11, Python 3.14.3, PyTorch CPU, Intel Core i7-1165G7, 16 GB RAM. No se ha validado una instalación limpia en otras plataformas.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
Copy-Item .env.example .env
```

`requirements.txt` fija las dependencias principales según el entorno registrado; `requirements_entorno_original.txt` conserva el inventario completo, incluidos paquetes ajenos al proyecto. Para reproducir el entorno CPU, verificar la distribución de PyTorch instalada y utilizar el índice CPU oficial cuando corresponda. La instalación limpia aún requiere validación.

Configurar `GROQ_API_KEY` en `.env` y disponer de Ollama activo en `http://localhost:11434/v1` si se necesitan generar nuevos prototipos.

```powershell
ollama pull gemma3:4b
python tests/prueba_embedders.py
```

La primera descarga de modelos y datasets requiere conexión. El módulo 04 utiliza la caché local para inferencia.

## Ejecución

```powershell
# Revisar el plan sin ejecutar
python scripts/main.py --modo completo --modo-04 todo --simular
# Pipeline completo (puede sobrescribir resultados experimentales)
python scripts/main.py --modo completo --modo-04 todo
# Validar matrices existentes
python scripts/main.py --modo validacion
# Estadísticas sin repetir clustering
python scripts/main.py --modo analisis
# Inferencia para los tres modelos, ambos LLM y cinco semillas
python scripts/04_analisis_y_pruebas.py --embedder todos --llm todos --modo inferencia
# Piloto de clustering: AG News balanceado, escenario A
python scripts/03_correr_experimentos.py --embedder e5_base --piloto
# Piloto de vectorización
python scripts/05_generar_nuevos_embeddings.py --embedder e5_base --piloto
```

`main.py --help` muestra todos los argumentos. El modo predeterminado es `analisis`, con estadísticas del módulo 04. Los modos completo, validación y comparación requieren los tres embedders. `--llm` solo selecciona diagnósticos del módulo 04. El módulo 05 no forma parte del pipeline habitual; permite medir vectorización de manera independiente.

## Resultados

Los CSV definitivos se almacenan en `resultados/<embedder>/metricas_consolidadas.csv`. El módulo 04 produce tablas, gráficas, auditorías, inferencias y asignaciones según el modo seleccionado. El módulo 06 guarda la comparación en `resultados/comparativa_embedders/`, con métricas ARI, AMI, NMI, Silhouette y tiempo, pruebas de Friedman, Wilcoxon pareado y corrección de Holm. Se agregan las observaciones por familia de dataset para obtener cinco bloques pareados, evitando tratar semillas y escenarios como observaciones independientes. Las pruebas son exploratorias: no se obtuvo significancia después de Holm; esto no demuestra equivalencia. El cumplimiento de cardinalidad se informa tanto en orden como ignorando permutaciones de identificadores de cluster.

Las bitácoras incluyen `resultados/tiempos_pipeline.txt`, tiempos de vectorización y tiempos por módulo. Los diagnósticos de inferencia y asignación del módulo 04 se centran en AG News balanceado; no son una evaluación adicional sobre todos los corpus.

## Versiones

| Tag | Hito |
|---|---|
| v0.1–v0.5 | Prototipo, modularización, corpus multi-dataset y guía LLM |
| v0.6 | Evaluación multi-semilla |
| v0.6.1 | Normalización L2 explícita de centroides |
| v0.7 | Escenarios A, B y C |
| v0.8 | KM-MILP y HCAKC con cinco semillas |
| v0.9 | Tres embedders, pilotos, tiempos y validación |
| v0.10 (preparación) | Análisis estadístico, inferencia optimizada y orquestador |

<div align="center"><img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D9488,50:1E3A8A,100:0F172A&height=100&section=footer" width="100%" alt="Footer"/></div>
