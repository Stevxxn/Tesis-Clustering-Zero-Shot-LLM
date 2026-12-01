<div align="center">

<!-- Banner moderno generado con Capsule Render -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:1E3A8A,100:0D9488&height=210&section=header&text=Zero-Shot%20Constrained%20Clustering&fontSize=36&fontColor=FFFFFF&fontAlignY=38&desc=Agrupamiento%20Documental%20con%20Restricciones%20de%20Cardinalidad%20Guiado%20por%20LLMs&descSize=16&descAlignY=58&animation=fadeIn" width="100%" alt="Banner del Proyecto"/>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Embeddings-Sentence--BERT-0D9488?style=for-the-badge&logo=huggingface&logoColor=white" alt="SBERT"/>
  <img src="https://img.shields.io/badge/LLM%20Nube-Qwen%203.8%2027B-F97316?style=for-the-badge" alt="Qwen"/>
  <img src="https://img.shields.io/badge/LLM%20Local-Gemma%203%204B-2563EB?style=for-the-badge&logo=ollama&logoColor=white" alt="Gemma"/>
  <img src="https://img.shields.io/badge/Solver-HiGHS%20MILP%20%7C%20Greedy-16A34A?style=for-the-badge" alt="Solver"/>
</p>

<p align="center">
  <b>Trabajo de Titulación · Ingeniería en Ciencias de la Computación</b><br/>
  <i>Acoplamiento de abstracción semántica Zero-Shot mediante LLMs con optimización combinatoria de tamaño estricto.</i>
</p>

[Arquitectura](#-arquitectura-del-flujo-experimental) •
[Estructura](#-estructura-del-repositorio) •
[Algoritmos](#-niveles-de-evaluación-algorítmica) •
[Datasets](#-datasets-benchmark) •
[Instalación](#-instalación-y-ejecución) •
[Versiones](#-evolución-del-proyecto)

</div>

---

## 🎯 Motivación y Propuesta

Los algoritmos clásicos de **clustering con restricciones de cardinalidad** (tamaño fijo por grupo) dependen exclusivamente de distancias geométricas e inicializaciones aleatorias o heurísticas, careciendo de comprensión temática sobre el contenido de los documentos. Por otro lado, los **Modelos de Lenguaje de Gran Escala (LLMs)** descubren temas latentes sin supervisión (*Zero-Shot*), pero no garantizan el cumplimiento exacto de cupos numéricos.

Este proyecto resuelve ambas limitaciones mediante un **marco híbrido en 4 etapas**:

> **Representación Vectorial Densa (`SBERT`)** $\longrightarrow$ **Prototipos Semánticos *Zero-Shot* (`Qwen` / `Gemma`)** $\longrightarrow$ **Matriz de Costos Inicial $C^{(0)}$** $\longrightarrow$ **Asignación y Refinamiento Capacitado (`MILP` / `Greedy`)**

---

## 🧭 Arquitectura del Flujo Experimental

GitHub renderiza automáticamente este diagrama de flujo interactivo:

```mermaid
flowchart LR
    subgraph E1["1. Corpus y Embeddings"]
        D["📚 5 Datasets Balanceados<br/>(500 docs / clase)"] --> SB["🧠 Sentence-BERT<br/>all-MiniLM-L6-v2"]
        SB --> X["📐 Matriz Normalizada X<br/>(N × 384, L2)"]
        D -.->|"Aislado hasta evaluación"| Y["🏷️ Etiquetas Reales Y_true<br/>+ Cuotas ζ = [500, ...]"]
    end

    subgraph E2["2. Prototipos Zero-Shot (5 Semillas)"]
        D --> M["🎲 Submuestra No Etiquetada<br/>(m = 60 docs, ≤ 300 chars)"]
        M --> LLM["🤖 Qwen 3.8 27B (Groq)<br/>Gemma 3 4B (Ollama)"]
        LLM --> P["📌 Prototipos Semánticos P_LLM<br/>(K × 384, Validación 100%)"]
    end

    subgraph E3["3. Competencia Restringida"]
        X & P --> C0["🧮 Matriz de Costos Inicial<br/>C^(0) = 1 - cos(X, P_LLM)"]
        C0 --> PROP["🚀 Propuesta LLM<br/>• LLM-KM-MILP (HiGHS)<br/>• LLM-Greedy-KM"]
        X --> BASE["⚙️ Baselines Sin LLM<br/>• K-Means++ (Libre)<br/>• KM-MILP, SCK1, CSCLP,<br/>HCAKC, K-MedoidsSC"]
    end

    subgraph E4["4. Auditoría y Resultados"]
        PROP & BASE & Y --> MET["📊 Métricas (Media ± Std)<br/>ARI · AMI · NMI · Silhouette · Tiempo"]
        C0 & PROP --> AUD["🔍 Auditoría C^(0), Inferencia<br/>Zero-Shot y CSV Asignaciones"]
    end

    style E1 fill:#EFF6FF,stroke:#2563EB,stroke-width:1.5px
    style E2 fill:#F0FDF4,stroke:#16A34A,stroke-width:1.5px
    style E3 fill:#FEFCE8,stroke:#CA8A04,stroke-width:1.5px
    style E4 fill:#FAF5FF,stroke:#7C3AED,stroke-width:1.5px
```

---

## 📂 Estructura del Repositorio

```text
tesis-clustering-zeroshot-llm/
│
├── 📁 algoritmos_base/                    # Algoritmos base de referencia (sin guía semántica)
│   ├── _common.py                         # Cálculo de métricas (ARI, AMI, NMI, Silhouette) y tabulación
│   ├── csclp.py                           # Clustering espectral / propagación con programación lineal
│   ├── hcakc.py                           # Clustering jerárquico aglomerativo con restricciones
│   ├── km_milp.py                         # K-Means con asignación exacta mediante MILP
│   ├── kmedoids.py                        # K-Medoids con asignación voraz ordenada (K-MedoidsSC)
│   └── sck1_final.py                      # Programación lineal entera exacta de una pasada
│
├── 📁 algoritmos_llm/                     # Algoritmos propuestos guiados por prototipos Zero-Shot
│   ├── llm_km_milp.py                     # Optimización exacta MILP (Solver HiGHS) inicializada con LLM
│   └── llm_greedy_km.py                   # Heurística voraz capacitada con actualización continua
│
├── 📁 scripts/                            # Pipeline experimental reproducible por fases
│   ├── 01_generar_embeddings_muestra.py   # Muestreo balanceado (500/clase) y extracción SBERT
│   ├── 02_prototipos_llm.py               # Generación multi-semilla de prototipos (Qwen y Gemma)
│   ├── 03_correr_experimentos.py          # Competencia experimental (3 niveles) y tiempos en TXT
│   ├── 04_analisis_y_pruebas.py           # Estadísticas (Media ± Std), gráficas ARI y auditoría
│   └── main.py                            # Orquestador general del pipeline
│
├── 📄 .env.example                        # Plantilla segura de variables de entorno
├── 📄 .gitignore                          # Exclusión de credenciales, embeddings pesados y salidas
├── 📄 requirements.txt                    # Dependencias exactas de Python
└── 📄 README.md                           # Documentación principal
```

> **Nota:** Las carpetas `datos_tesis/` y `resultados/` se generan automáticamente al correr los scripts y permanecen excluidas del control de versiones mediante `.gitignore`.

---

## ⚔️ Niveles de Evaluación Algorítmica

Todos los métodos compiten sobre exactamente los mismos *embeddings* normalizados $X \in \mathbb{R}^{N \times 384}$ y cuotas $\zeta = [500, \dots, 500]$ a lo largo de **5 semillas** (`[42, 123, 2024, 7, 99]`):

| Nivel | Categoría | Algoritmos | Naturaleza del Enfoque |
| :---: | :--- | :--- | :--- |
| **1** | **Baseline Libre** | `K-Means++` | Partición clásica sin restricciones de tamaño (referencia sin cuotas). |
| **2** | **Restringido Clásico** | `KM-MILP` · `SCK1` · `CSCLP` · `HCAKC` · `K-MedoidsSC` | Optimización estricta de cardinalidad guiada solo por distancia geométrica o grafos. |
| **3** | **Propuesta *Zero-Shot*** | **`LLM-KM-MILP`** · **`LLM-Greedy-KM`** | Inicialización semántica $C^{(0)}$ vía **Qwen 3.8 27B** y **Gemma 3 4B** + refinamiento iterativo capacitado. |

---

## 📊 Datasets Benchmark

| Dataset | Dominio Textual | Clases ($K$) | Cupo / Clase | Total ($N$) |
| :--- | :--- | :---: | :---: | :---: |
| **`ag_news_500`** | Noticias temáticas (*World, Sports, Business, Sci/Tech*) | 4 | 500 | 2,000 |
| **`emotion_500`** | Reconocimiento de emociones en texto corto | 6 | 500 | 3,000 |
| **`multiclass_sentiment_500`** | Análisis de polaridad multiclase | 3 | 500 | 1,500 |
| **`sst5_500`** | Sentimiento de grano fino en reseñas cinematográficas | 5 | 500 | 2,500 |
| **`yahoo_answers_500`** | Categorización temática de preguntas abiertas | 10 | 500 | 5,000 |

---

## 🚀 Instalación y Ejecución

### 1️⃣ Clonar e instalar dependencias
```bash
git clone https://github.com/TU_USUARIO/TU_REPOSITORIO.git
cd TU_REPOSITORIO

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2️⃣ Configurar variables de entorno y Ollama
Crea tu archivo `.env` a partir de `.env.example` y verifica que **Ollama** esté activo localmente para `gemma3:4b`:

```env
GROQ_API_KEY=tu_api_key_de_groq_aqui
OLLAMA_BASE_URL=http://localhost:11434/v1
```

```bash
ollama pull gemma3:4b
```

### 3️⃣ Ejecutar el pipeline completo
```bash
# Paso 1: Extraer embeddings fijos con Sentence-BERT
python scripts/01_generar_embeddings_muestra.py

# Paso 2: Generar prototipos Zero-Shot por semilla (Qwen y Gemma)
python scripts/02_prototipos_llm.py

# Paso 3: Correr experimentos comparativos multi-semilla
python scripts/03_correr_experimentos.py

# Paso 4: Generar tablas (Media ± Std), gráficas ARI y auditoría
python scripts/04_analisis_y_pruebas.py
```

<details>
<summary><b>📦 Ver archivos de salida generados en <code>resultados/</code></b></summary>

<br/>

* `metricas_consolidadas.csv` — Resultados completos por semilla, dataset y algoritmo.
* `tabla_paper_mean_std.csv` — Tabla académica formateada (`Media ± Std`) lista para LaTeX/Word.
* `comparativa_ari_ag_news.png` — Gráfica de ARI en dominio temático con barras de error.
* `comparativa_ari_otros_datasets.png` — Gráfica ampliada en datasets subjetivos y multiclase.
* `asignaciones_<dataset>_<llm>_<metodo>_s<seed>.csv` — Trazabilidad documento a documento (`MILP` y `Greedy`).
* `tiempos_ejecucion.txt` — Bitácora cronológica de tiempos por módulo, semilla y modelo.

</details>

---

## 🏷️ Evolución del Proyecto

| Tag | Hito Principal |
| :--- | :--- |
| **`v0.1`** | Prototipo inicial de prueba de concepto sobre `ag_news` (100 docs) con Sentence-BERT y distancia coseno. |
| **`v0.2`** | Refactorización modular del flujo y creación del orquestador inicial `main.py`. |
| **`v0.3`** | Muestreo balanceado multi-dataset (500/clase) e integración del Módulo 2 *Zero-Shot* con LLMs. |
| **`v0.4`** | Arquitectura desacoplada por capas (`algoritmos_base/` y `algoritmos_llm/`), integración de Qwen y Gemma. |
| **`v0.5`** | Validación estricta del 100 % de prototipos del LLM (sin relleno sintético), auditoría $C^{(0)}$ e inferencia en vivo. |
| **`v0.6`** | Evaluación experimental multi-semilla (`[42, 123, 2024, 7, 99]`), bitácora de tiempos, estadísticas ($\text{Media} \pm \text{Std}$) y gráficas por escala. |

---

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D9488,50:1E3A8A,100:0F172A&height=100&section=footer" width="100%" alt="Footer"/>
</div>
```

### Cómo pasarlo a tu proyecto:
1. Descarga o guarda el archivo `README.txt` en la raíz de tu repositorio `tesis-zeroshot-github/`.
2. Renómbralo a **`README.md`** y cambia `TU_USUARIO/TU_REPOSITORIO` por la dirección real de tu GitHub.
3. Súbelo con:
   ```bash
   git add README.md
   git commit -m "docs: Mejora visual del README con banner, badges y diagrama Mermaid"
   git push origin main
