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


def construir_prompt_zero_shot(textos_muestra, k, variante="con_rol"):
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
    if variante == "sin_rol":
        prompt = f"Identify {k} distinct, mutually exclusive themes from the following unlabeled documents.\n\nRules:" + prompt.split("\nRules:", 1)[1]
    elif variante != "con_rol":
        raise ValueError(variante)
    return prompt


def validar_prototipos(prototipos, k):
    """Valida estructura y marcadores de relleno, sin modificar los textos."""
    if not isinstance(prototipos, list) or len(prototipos) != k:
        raise ValueError(f"Se requieren exactamente {k} prototipos")
    ids, vistos, descripciones = set(), set(), []
    relleno = re.compile(r"^(?:n/?a|none|null|placeholder|generic description|short label|description here|lorem ipsum|this is (?:a generic|cluster|a category)|concise semantic description|description of (?:this|the) (?:class|cluster|category))\b", re.I)
    generico = re.compile(r"^(?:this (?:class|cluster|category) (?:contains|includes|covers|groups) (?:various |miscellaneous |different )?unrelated (?:documents|texts|topics)|(?:esta|este) (?:clase|categoría|cluster|clúster) es gen[eé]ric[oa]|descripci[oó]n gen[eé]rica|generic class)\b", re.I)
    for p in prototipos:
        if not isinstance(p, dict):
            raise ValueError("Prototipo no es un objeto JSON")
        cid = p.get("cluster_id")
        if type(cid) is not int or cid not in range(k) or cid in ids:
            raise ValueError(f"cluster_id inválido o duplicado: {cid}")
        ids.add(cid)
        for campo in ("theme_name", "description"):
            valor = p.get(campo)
            if not isinstance(valor, str) or not valor.strip() or relleno.search(valor.strip()) or generico.search(valor.strip()):
                raise ValueError(f"Campo inválido o de relleno: {campo}, cluster {cid}")
        desc = p["description"].strip()
        clave = " ".join(desc.casefold().split())
        if clave in vistos:
            raise ValueError("Descripción duplicada")
        vistos.add(clave)
        descripciones.append(desc)
    return descripciones, prototipos


def parsear_prototipos(texto_resp, k):
    """Acepta JSON completo, opcionalmente envuelto en un bloque Markdown."""
    texto = texto_resp.strip()
    bloque = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", texto, re.S | re.I)
    if bloque:
        texto = bloque.group(1)
    contenido = json.loads(texto)
    if isinstance(contenido, dict):
        contenido = contenido.get("prototypes")
    return validar_prototipos(contenido, k)


def registrar_intento(modelo, intento, contexto, texto, error=None, duracion=None, uso=None):
    ruta = Path(ARCHIVO_TIEMPOS).parent / "intentos_llm.jsonl"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    registro = dict(fecha=datetime.now().isoformat(), modelo=modelo, intento=intento,
                    contexto=contexto, estado="ERROR" if error else "OK",
                    error=str(error) if error else None, tiempo_s=duracion, uso=uso,
                    respuesta_invalida=texto if error else None)
    with ruta.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def consultar_qwen_groq(client_groq, prompt, k, max_reintentos=3, contexto=None):
    """Consulta a Qwen en Groq exigiendo los k prototipos completos."""
    texto_resp = ""
    for intento in range(1, max_reintentos + 1):
        texto_resp = ""
        t0 = time.perf_counter()
        uso = None
        try:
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
            usage = getattr(respuesta, "usage", None)
            uso = usage.model_dump(mode="json") if hasattr(usage, "model_dump") else None
            descripciones, prototipos = parsear_prototipos(texto_resp, k)
            registrar_intento(MODELO_QWEN, intento, contexto, texto_resp, duracion=duracion, uso=uso)
            return descripciones, prototipos, duracion
        except Exception as e:
            registrar_intento(MODELO_QWEN, intento, contexto, texto_resp, error=e, duracion=time.perf_counter()-t0, uso=uso)
            if intento == max_reintentos:
                raise e
            espera = 3 * intento
            print(f"    [!] Qwen intento {intento} falló ({e}). Reintentando en {espera}s...")
            time.sleep(espera)


def consultar_gemma_local(client_ollama, prompt, k, max_reintentos=5, contexto=None):
    """Consulta a Gemma en Ollama sin forzar format='json' para evitar truncamientos."""
    texto_resp = ""
    for intento in range(1, max_reintentos + 1):
        texto_resp = ""
        t0 = time.perf_counter()
        uso = None
        try:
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

            usage = getattr(respuesta, "usage", None)
            uso = usage.model_dump(mode="json") if hasattr(usage, "model_dump") else None
            descripciones, prototipos = parsear_prototipos(texto_resp, k)
            registrar_intento(MODELO_GEMMA, intento, contexto, texto_resp, duracion=duracion, uso=uso)
            return descripciones, prototipos, duracion
        except Exception as e:
            registrar_intento(MODELO_GEMMA, intento, contexto, texto_resp, error=e, duracion=time.perf_counter()-t0, uso=uso)
            if intento == max_reintentos:
                print(f"    [DEBUG Última respuesta Gemma]: {texto_resp[:400]}...")
                raise e
            print(f"    [!] Gemma intento {intento} falló ({e}). Reintentando...")
            time.sleep(2)


def main():
    import argparse
    from embedders_comunes import ROOT, MODELOS, seleccion, carpeta, vectorizar
    p = argparse.ArgumentParser()
    p.add_argument('--embedder', choices=[*MODELOS, 'todos'], default='sbert')
    p.add_argument('--prompt', choices=['con_rol', 'sin_rol', 'todos'], default='con_rol')
    p.add_argument('--piloto', action='store_true', help='AG News balanceado, semilla 42; reutilizable en corrida completa')
    args = p.parse_args()
    variantes = ['con_rol', 'sin_rol'] if args.prompt == 'todos' else [args.prompt]
    os.chdir(ROOT.parent); load_dotenv(); inicio=time.perf_counter(); trabajos=[]; clientes={}
    total = (1 if args.piloto else len(SEMILLAS)*len(DATASETS_NOMBRES))*len(variantes)*2
    contador = 0
    print(f'[INICIO] Módulo 02 | {total} archivos JSON a revisar | {args.embedder}', flush=True)
    for seed in ([42] if args.piloto else SEMILLAS):
        rng=np.random.default_rng(seed)
        for nombre in DATASETS_NOMBRES:
            textos=json.loads((ROOT/'textos'/f'textos_{nombre}.json').read_text(encoding='utf-8'))
            y=np.load(ROOT/'labels'/f'labels_{nombre}.npy',allow_pickle=False); k=len(np.unique(y))
            if len(textos)!=len(y): raise ValueError(nombre)
            muestra=[textos[i] for i in rng.choice(len(textos),size=min(NUM_DOCS_MUESTRA_LLM,len(textos)),replace=False)]
            if args.piloto and (seed != 42 or nombre != 'ag_news_500'):
                continue
            for variante in variantes:
                prompt = construir_prompt_zero_shot(muestra, k, variante)
                for llm in ('qwen','gemma'):
                    rel = Path('prototipos' if variante == 'con_rol' else 'prototipos_sin_rol') / f'semilla_{seed}' / f'prototipos_{llm}_{nombre}'
                    path=(ROOT/rel).with_suffix('.json'); path.parent.mkdir(parents=True,exist_ok=True)
                    contador += 1
                    print(f'[{contador}/{total}] {nombre} | semilla={seed} | {variante} | {llm}', flush=True)
                    if not path.exists():
                        print('    Consultando LLM...', flush=True)
                        if any((carpeta(m)/rel).with_suffix('.npy').exists() for m in MODELOS): raise RuntimeError(f'JSON ausente con vectores existentes: {path}')
                        if llm not in clientes:
                            clientes[llm]=Groq(api_key=os.environ.get('GROQ_API_KEY')) if llm=='qwen' else OpenAI(base_url=OLLAMA_BASE_URL,api_key='ollama')
                        _,raw,t=(consultar_qwen_groq if llm=='qwen' else consultar_gemma_local)(clientes[llm],prompt,k,contexto={"dataset":nombre,"semilla":seed,"prompt":variante,"archivo":str(rel)})
                        tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)
                        registrar_tiempo(f'Módulo 2 | {rel} | LLM: {t:.6f} s')
                        print(f'    [OK generado] {t:.2f} s', flush=True)
                    else:
                        print('    [OK existente] JSON reutilizado', flush=True)
                    raw=json.loads(path.read_text(encoding='utf-8'))
                    try:
                        desc, _ = validar_prototipos(raw, k)
                    except ValueError as e:
                        raise ValueError(f'Prototipos inválidos: {path}: {e}') from e
                    trabajos.append((desc,rel))
    print(f'[FASE 2] Vectorización de {len(trabajos)} conjuntos de prototipos por embedder', flush=True)
    for m in seleccion(args.embedder):
        print(f'[EMBEDDER] {m}', flush=True)
        vectorizar(m,[(desc,(carpeta(m)/rel).with_suffix('.npy')) for desc,rel in trabajos],registrar_tiempo)
    registrar_tiempo(f'Módulo 2 | {args.prompt} | piloto={args.piloto} | TOTAL: {time.perf_counter()-inicio:.6f} s')
    print(f'[FIN] Módulo 02 | {time.perf_counter()-inicio:.2f} s', flush=True)
if __name__=='__main__': main()