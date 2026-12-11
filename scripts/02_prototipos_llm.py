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
from pathlib import Path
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
    texto_resp = ""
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
    texto_resp = ""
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
    import argparse
    from embedders_comunes import ROOT, MODELOS, seleccion, carpeta, vectorizar
    p=argparse.ArgumentParser(); p.add_argument('--embedder',choices=[*MODELOS,'todos'],default='sbert'); args=p.parse_args()
    os.chdir(ROOT.parent); load_dotenv(); inicio=time.perf_counter(); trabajos=[]; clientes={}
    for seed in SEMILLAS:
        rng=np.random.default_rng(seed)
        for nombre in DATASETS_NOMBRES:
            textos=json.loads((ROOT/'textos'/f'textos_{nombre}.json').read_text(encoding='utf-8'))
            y=np.load(ROOT/'labels'/f'labels_{nombre}.npy',allow_pickle=False); k=len(np.unique(y))
            if len(textos)!=len(y): raise ValueError(nombre)
            muestra=[textos[i] for i in rng.choice(len(textos),size=min(NUM_DOCS_MUESTRA_LLM,len(textos)),replace=False)]
            prompt=construir_prompt_zero_shot(muestra,k)
            for llm in ('qwen','gemma'):
                rel = Path('prototipos') / f'semilla_{seed}' / f'prototipos_{llm}_{nombre}'
                path=(ROOT/rel).with_suffix('.json'); path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():
                    if any((carpeta(m)/rel).with_suffix('.npy').exists() for m in MODELOS): raise RuntimeError(f'JSON ausente con vectores existentes: {path}')
                    if llm not in clientes:
                        clientes[llm]=Groq(api_key=os.environ.get('GROQ_API_KEY')) if llm=='qwen' else OpenAI(base_url=OLLAMA_BASE_URL,api_key='ollama')
                    _,raw,t=(consultar_qwen_groq if llm=='qwen' else consultar_gemma_local)(clientes[llm],prompt,k)
                    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)
                    registrar_tiempo(f'Módulo 2 | {rel} | LLM: {t:.6f} s')
                raw=json.loads(path.read_text(encoding='utf-8'))
                desc=[str(r['description']).strip() for r in raw]
                if len(desc)!=k or not all(desc): raise ValueError(f'Prototipos inválidos: {path}')
                trabajos.append((desc,rel))
    for m in seleccion(args.embedder):
        vectorizar(m,[(desc,(carpeta(m)/rel).with_suffix('.npy')) for desc,rel in trabajos],registrar_tiempo)
    registrar_tiempo(f'Módulo 2 | TOTAL: {time.perf_counter()-inicio:.6f} s')
if __name__=='__main__': main()