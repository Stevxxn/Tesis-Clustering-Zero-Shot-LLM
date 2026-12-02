"""
02_prototipos_llm.py
Módulo 2: Generación de prototipos semánticos Zero-Shot por semilla sobre un
corpus fijo de embeddings/textos (balanceados y desbalanceados), comparando:
- Modelo 1 (Nube):  Qwen (qwen/qwen3.8-27b vía Groq)
- Modelo 2 (Local): Gemma (gemma3:4b vía Ollama en localhost)
Guarda los prototipos en datos_tesis/prototipos/semilla_{seed}/ y tiempos en TXT.
"""
import os
import re
import json
import time
from datetime import datetime
import numpy as np
import torch
from groq import Groq
from openai import OpenAI
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ==============================================================================
# CONFIGURACIÓN DE MODELOS, SEMILLAS Y CONEXIONES
# ==============================================================================
load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
MODELO_QWEN = "qwen/qwen3.8-27b"

OLLAMA_BASE_URL = "http://localhost:11434/v1"
MODELO_GEMMA = "gemma3:4b"

CARPETA_BASE = "datos_tesis"
ARCHIVO_TIEMPOS = "resultados/tiempos_ejecucion.txt"
NUM_DOCS_MUESTRA_LLM = 60
MAX_CHARS_POR_DOC = 300

# Semillas únicamente para la generación de prototipos (muestra al LLM) e inicialización
SEMILLAS = [42, 123, 2024, 7, 99]

DATASETS_NOMBRES = [
    # Corpus balanceados (Escenarios A y B - ya generados, se omitirán automáticamente)
    "sst5_500",
    "emotion_500",
    "multiclass_sentiment_500",
    "ag_news_500",
    "yahoo_answers_500",
    # Corpus desbalanceados (Escenario C)
    "sst5_desb",
    "emotion_desb",
    "multiclass_sentiment_desb",
    "ag_news_desb",
    "yahoo_answers_desb",
]


def registrar_tiempo(mensaje: str):
    """Guarda una línea con marca de tiempo en el archivo TXT de control."""
    os.makedirs(os.path.dirname(ARCHIVO_TIEMPOS), exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(ARCHIVO_TIEMPOS, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {mensaje}\n")


def construir_prompt_zero_shot(textos_muestra, k):
    bloque_textos = "\n".join([f"- {t[:MAX_CHARS_POR_DOC].replace(chr(10), ' ')}" for t in textos_muestra])

    prompt = f"""You are an expert data scientist specializing in semantic text clustering.
Below is a random sample of {len(textos_muestra)} unlabeled documents from a text corpus.
Your task is to discover and define exactly {k} distinct, mutually exclusive latent themes/categories that best partition this entire corpus.

Rules:
1. Identify exactly {k} themes (cluster_id from 0 to {k - 1}).
2. For each theme, write a clear, concise semantic prototype paragraph (1 to 2 sentences) containing key concepts and vocabulary typical of documents belonging to that group.
3. Do NOT include numbering or bullet points inside the description text itself.
4. Respond ONLY with a valid JSON object using this exact schema:
{{
  "prototypes": [
    {{
      "cluster_id": 0,
      "theme_name": "Short label",
      "description": "Concise semantic description of 1-2 sentences..."
    }}
  ]
}}

Sample documents:
{bloque_textos}
"""
    return prompt


def parsear_prototipos(texto_resp, k):
    """Extrae y valida estrictamente k descripciones generadas 100% por el LLM."""
    prototipos = []
    try:
        match = re.search(r"\{.*\}", texto_resp, re.DOTALL)
        contenido = json.loads(match.group(0) if match else texto_resp)
        if isinstance(contenido, list):
            prototipos = contenido
        elif isinstance(contenido, dict):
            # Acepta "prototypes" o cualquier otra clave que contenga la lista de clústeres
            prototipos = contenido.get("prototypes", [])
            if not prototipos:
                for val in contenido.values():
                    if isinstance(val, list):
                        prototipos = val
                        break
    except Exception:
        # Rescate soportando comillas escapadas (\") dentro de description
        objetos = re.findall(
            r'\{[^{}]*"description"\s*:\s*"(?:\\.|[^"\\])*"[^{}]*\}',
            texto_resp,
            re.DOTALL,
        )
        for obj_str in objetos:
            try:
                prototipos.append(json.loads(obj_str))
            except Exception:
                continue

    prototipos_validos = [
        p for p in prototipos
        if isinstance(p, dict) and str(p.get("description", "")).strip()
    ]
    descripciones = [str(p["description"]).strip() for p in prototipos_validos][:k]

    if len(descripciones) < k:
        raise ValueError(
            f"El LLM solo generó {len(descripciones)}/{k} prototipos completos. Reintentando..."
        )

    return descripciones, prototipos_validos[:k]


def consultar_qwen_groq(client_groq, prompt, k, max_reintentos=3):
    """Consulta a Qwen en Groq exigiendo los k prototipos completos."""
    for intento in range(1, max_reintentos + 1):
        try:
            t0 = time.perf_counter()
            respuesta = client_groq.chat.completions.create(
                model=MODELO_QWEN,
                messages=[
                    {"role": "system", "content": "You output only valid JSON objects."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=1500,
                response_format={"type": "json_object"}
            )
            duracion = time.perf_counter() - t0
            texto_resp = respuesta.choices[0].message.content or ""
            descripciones, prototipos = parsear_prototipos(texto_resp, k)
            return descripciones, prototipos, duracion
        except Exception as e:
            if intento == max_reintentos:
                raise e
            espera = 3 * intento
            print(f"    [!] Qwen intento {intento} falló ({e}). Reintentando en {espera}s...")
            time.sleep(espera)


def consultar_gemma_local(client_ollama, prompt, k, max_reintentos=5):
    """Consulta a Gemma en Ollama sin forzar format='json' para evitar truncamientos."""
    for intento in range(1, max_reintentos + 1):
        try:
            t0 = time.perf_counter()
            respuesta = client_ollama.chat.completions.create(
                model=MODELO_GEMMA,
                messages=[
                    {
                        "role": "system",
                        "content": f"You are a JSON generator. Output a single valid JSON object with key 'prototypes' containing exactly {k} items."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2 + (0.1 * (intento - 1)),
                max_tokens=2500,
                extra_body={
                    "options": {"num_ctx": 8192}
                }
            )
            duracion = time.perf_counter() - t0
            texto_resp = respuesta.choices[0].message.content or ""

            if not texto_resp.strip():
                raise ValueError("Respuesta vacía de Ollama")

            descripciones, prototipos = parsear_prototipos(texto_resp, k)
            return descripciones, prototipos, duracion
        except Exception as e:
            if intento == max_reintentos:
                print(f"    [DEBUG Última respuesta Gemma]: {texto_resp[:400]}...")
                raise e
            print(f"    [!] Gemma intento {intento} falló ({e}). Reintentando...")
            time.sleep(2)


def main():
    t_global_inicio = time.perf_counter()
    print("--- MÓDULO 2: PROTOTIPOS ZERO-SHOT POR SEMILLA (CORPUS FIJO) ---")
    registrar_tiempo("=== INICIO MÓDULO 2: PROTOTIPOS ZERO-SHOT POR SEMILLA ===")

    client_groq = Groq(api_key=GROQ_API_KEY)
    client_ollama = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

    print(f"[*] Modelo 1 (Nube - Groq):    {MODELO_QWEN}")
    print(f"[*] Modelo 2 (Local - Ollama): {MODELO_GEMMA}")
    print(f"[*] Semillas de prototipos:    {SEMILLAS}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[*] Cargando Sentence-BERT ('all-MiniLM-L6-v2') en {device.upper()}...")
    modelo_sbert = SentenceTransformer('all-MiniLM-L6-v2', device=device)

    for seed in SEMILLAS:
        t_seed_inicio = time.perf_counter()
        carpeta_prototipos = os.path.join(CARPETA_BASE, "prototipos", f"semilla_{seed}")
        os.makedirs(carpeta_prototipos, exist_ok=True)

        print(f"\n##########################################################")
        print(f"### GENERANDO PROTOTIPOS SEMILLA {seed} -> {carpeta_prototipos}")
        print(f"##########################################################")

        rng = np.random.default_rng(seed)

        for nombre_ds in DATASETS_NOMBRES:
            txt_path = os.path.join(CARPETA_BASE, "textos", f"textos_{nombre_ds}.json")
            lbl_path = os.path.join(CARPETA_BASE, "labels", f"labels_{nombre_ds}.npy")

            if not (os.path.exists(txt_path) and os.path.exists(lbl_path)):
                print(f"\n[!] Saltando '{nombre_ds}': No se encontraron archivos en '{CARPETA_BASE}/'.")
                continue

            print(f"\n==========================================")
            print(f"[*] Semilla {seed} | Dataset: {nombre_ds}")

            with open(txt_path, "r", encoding="utf-8") as f:
                textos = json.load(f)
            etiquetas = np.load(lbl_path)

            k = len(np.unique(etiquetas))
            print(f"[*] Número de clústeres objetivo (k): {k}")

            # Submuestra diferente por semilla sobre el mismo corpus fijo
            n_sample = min(NUM_DOCS_MUESTRA_LLM, len(textos))
            indices = rng.choice(len(textos), size=n_sample, replace=False)
            muestra_llm = [textos[i] for i in indices]

            prompt = construir_prompt_zero_shot(muestra_llm, k)

            # --- 1. QWEN (GROQ) ---
            out_qwen_npy = os.path.join(carpeta_prototipos, f"prototipos_qwen_{nombre_ds}.npy")
            out_qwen_json = os.path.join(carpeta_prototipos, f"prototipos_qwen_{nombre_ds}.json")

            if os.path.exists(out_qwen_npy) and os.path.exists(out_qwen_json):
                print("[➔] Prototipos QWEN YA EXISTEN. Omitiendo...")
            else:
                try:
                    print(f"[*] Consultando QWEN ({MODELO_QWEN})...")
                    desc_qwen, raw_qwen, t_qwen = consultar_qwen_groq(client_groq, prompt, k)
                    t_emb_ini = time.perf_counter()
                    emb_qwen = modelo_sbert.encode(desc_qwen, normalize_embeddings=True, convert_to_numpy=True)
                    t_total_qwen = t_qwen + (time.perf_counter() - t_emb_ini)

                    np.save(out_qwen_npy, emb_qwen)
                    with open(out_qwen_json, "w", encoding="utf-8") as f:
                        json.dump(raw_qwen, f, indent=2, ensure_ascii=False)
                    print(f"[✓] QWEN listo en {t_total_qwen:.2f} s | Matriz: {emb_qwen.shape}")
                    registrar_tiempo(
                        f"Módulo 2 | Semilla {seed} | {nombre_ds} | QWEN: {t_total_qwen:.2f} s (LLM: {t_qwen:.2f} s)"
                    )
                except Exception as e:
                    print(f"[X] Error en QWEN para {nombre_ds} (semilla {seed}): {e}")
                    registrar_tiempo(f"Módulo 2 | Semilla {seed} | {nombre_ds} | QWEN: ERROR ({e})")

            # --- 2. GEMMA (OLLAMA LOCAL) ---
            out_gemma_npy = os.path.join(carpeta_prototipos, f"prototipos_gemma_{nombre_ds}.npy")
            out_gemma_json = os.path.join(carpeta_prototipos, f"prototipos_gemma_{nombre_ds}.json")

            if os.path.exists(out_gemma_npy) and os.path.exists(out_gemma_json):
                print("[➔] Prototipos GEMMA YA EXISTEN. Omitiendo...")
            else:
                try:
                    print(f"[*] Consultando GEMMA LOCAL ({MODELO_GEMMA})...")
                    desc_gemma, raw_gemma, t_gemma = consultar_gemma_local(client_ollama, prompt, k)
                    t_emb_ini = time.perf_counter()
                    emb_gemma = modelo_sbert.encode(desc_gemma, normalize_embeddings=True, convert_to_numpy=True)
                    t_total_gemma = t_gemma + (time.perf_counter() - t_emb_ini)

                    np.save(out_gemma_npy, emb_gemma)
                    with open(out_gemma_json, "w", encoding="utf-8") as f:
                        json.dump(raw_gemma, f, indent=2, ensure_ascii=False)
                    print(f"[✓] GEMMA listo en {t_total_gemma:.2f} s | Matriz: {emb_gemma.shape}")
                    registrar_tiempo(
                        f"Módulo 2 | Semilla {seed} | {nombre_ds} | GEMMA: {t_total_gemma:.2f} s (LLM: {t_gemma:.2f} s)"
                    )
                except Exception as e:
                    print(f"[X] Error en GEMMA para {nombre_ds} (semilla {seed}): {e}")
                    registrar_tiempo(f"Módulo 2 | Semilla {seed} | {nombre_ds} | GEMMA: ERROR ({e})")

        dt_seed = time.perf_counter() - t_seed_inicio
        print(f"\n[★] Semilla {seed} completada en {dt_seed:.2f} s")
        registrar_tiempo(f"Módulo 2 | TOTAL Semilla {seed}: {dt_seed:.2f} s")

    t_global = time.perf_counter() - t_global_inicio
    print("\n==========================================")
    print(f"--- MÓDULO 2 FINALIZADO EN {t_global:.2f} SEGUNDOS ---")
    print("==========================================")
    registrar_tiempo(f"=== FIN MÓDULO 2 | TIEMPO GLOBAL: {t_global:.2f} s ===\n")


if __name__ == "__main__":
    main()