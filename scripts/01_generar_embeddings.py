"""
01_generar_embeddings_muestra.py
Generación de embeddings, etiquetas reales y textos de muestra:
  - Modo balanceado (500 por clase -> Escenarios A y B)
  - Modo desbalanceado (cuotas reales asimétricas -> Escenario C)
Con normalización L2 explícita y medición de tiempos.
"""
import os
import json
import time
import numpy as np
import torch
from datetime import datetime
from datasets import load_dataset, concatenate_datasets
from sentence_transformers import SentenceTransformer

# ==============================================================================
# PARÁMETROS DE MUESTREO
# ==============================================================================
TIER_SELECCIONADO = "todos"     # "pequenos", "medianos", "gigantes" o "todos"
MODO_MUESTREO = "ambos"         # "balanceado", "desbalanceado" o "ambos"
MUESTRAS_POR_CLASE = 500        # Cantidad exacta por clase en modo balanceado
SEMILLA = 42                    # Garantiza reproducibilidad

ARCHIVO_TIEMPOS = os.path.join("resultados", "tiempos_ejecucion.txt")

DATASETS_POR_TAMANO = {
    "pequenos": [
        {
            "repo": "SetFit/sst5",
            "col_text": "text",
            "col_label": "label",
            "name": "sst5_500",
            "name_desb": "sst5_desb",
            "cuotas_desb": [800, 650, 500, 350, 200],          # K=5, N=2500
        },
        {
            "repo": "dair-ai/emotion",
            "col_text": "text",
            "col_label": "label",
            "name": "emotion_500",
            "name_desb": "emotion_desb",
            "cuotas_desb": [850, 700, 550, 400, 300, 200],     # K=6, N=3000
        },
        {
            "repo": "Sp1786/multiclass-sentiment-analysis-dataset",
            "col_text": "text",
            "col_label": "label",
            "name": "multiclass_sentiment_500",
            "name_desb": "multiclass_sentiment_desb",
            "cuotas_desb": [800, 500, 200],                    # K=3, N=1500
        },
    ],
    "medianos": [
        {
            "repo": "fancyzhx/ag_news",
            "col_text": "text",
            "col_label": "label",
            "name": "ag_news_500",
            "name_desb": "ag_news_desb",
            "cuotas_desb": [800, 600, 400, 200],               # K=4, N=2000 (Escenario C)
        },
    ],
    "gigantes": [
        {
            "repo": "community-datasets/yahoo_answers_topics",
            "col_text": "question_title",
            "col_label": "topic",
            "name": "yahoo_answers_500",
            "name_desb": "yahoo_answers_desb",
            "cuotas_desb": [800, 700, 650, 600, 550, 450, 400, 350, 300, 200],  # K=10, N=5000
        },
    ],
}

def registrar_tiempo(mensaje: str):
    """Guarda una línea con marca de tiempo en el archivo TXT de control."""
    os.makedirs(os.path.dirname(ARCHIVO_TIEMPOS), exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(ARCHIVO_TIEMPOS, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {mensaje}\n")

def obtener_muestra_por_cuotas(textos, etiquetas, cuotas_por_clase, seed=42):
    """
    Extrae exactamente 'cuotas_por_clase[idx]' documentos para cada clase ordenada.
    """
    rng = np.random.default_rng(seed)
    clases_unicas = np.unique(etiquetas)
    assert len(clases_unicas) == len(cuotas_por_clase), (
        f"Número de clases ({len(clases_unicas)}) != longitud de cuotas ({len(cuotas_por_clase)})"
    )
    indices_seleccionados = []

    print(f"[*] Extrayendo muestra con cuotas objetivo {list(cuotas_por_clase)}:")
    for clase, n_req in zip(clases_unicas, cuotas_por_clase):
        idx_clase = np.where(etiquetas == clase)[0]
        total_clase = len(idx_clase)

        if total_clase < n_req:
            print(f"    [!] Aviso: Clase {clase} solo tiene {total_clase} disponibles (se pidieron {n_req}).")
        n_muestra = min(total_clase, int(n_req))
        idx_elegidos = rng.choice(idx_clase, size=n_muestra, replace=False)
        indices_seleccionados.extend(idx_elegidos)
        print(f"    - Clase {clase}: {n_muestra} seleccionadas (de {total_clase:,} totales)")

    indices_seleccionados = np.array(indices_seleccionados)
    rng.shuffle(indices_seleccionados)

    textos_muestra = [textos[i] for i in indices_seleccionados]
    etiquetas_muestra = etiquetas[indices_seleccionados]

    return textos_muestra, etiquetas_muestra


def procesar_y_guardar_variante(
    modelo_sbert,
    textos_completos,
    etiquetas_completas,
    nombre_salida,
    cuotas,
    seed=42,
):
    """Genera y guarda textos, etiquetas y embeddings normalizados L2 para una variante."""
    emb_path = os.path.join("datos_tesis", "embeddings", f"embeddings_{nombre_salida}.npy")
    lbl_path = os.path.join("datos_tesis", "labels", f"labels_{nombre_salida}.npy")
    txt_path = os.path.join("datos_tesis", "textos", f"textos_{nombre_salida}.json")

    if os.path.exists(emb_path) and os.path.exists(lbl_path) and os.path.exists(txt_path):
        print(f"[➔] Archivos YA EXISTEN para '{nombre_salida}'. Omitiendo...")
        return

    textos_muestra, etiquetas_muestra = obtener_muestra_por_cuotas(
        textos_completos,
        etiquetas_completas,
        cuotas_por_clase=cuotas,
        seed=seed,
    )

    print(f"[*] Total de instancias en '{nombre_salida}': {len(textos_muestra):,}")

    np.save(lbl_path, etiquetas_muestra)
    with open(txt_path, "w", encoding="utf-8") as f:
        json.dump(textos_muestra, f, ensure_ascii=False)

    t_inicio = time.perf_counter()
    embeddings = modelo_sbert.encode(
        textos_muestra,
        batch_size=512,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    t_fin = time.perf_counter()
    np.save(emb_path, embeddings)

    print(f"[✓] Guardado: {emb_path} | Forma: {embeddings.shape}")
    duracion = t_fin - t_inicio
    registrar_tiempo(f"Módulo 1 | {nombre_salida} | Forma {embeddings.shape}: {duracion:.2f} s")
    print(f"[✓] Tiempo codificación '{nombre_salida}': {t_fin - t_inicio:.2f} s")


def main():
    tiempo_total_inicio = time.perf_counter()
    registrar_tiempo(f"=== INICIO MÓDULO 1: GENERACIÓN DE EMBEDDINGS (MODO: {MODO_MUESTREO.upper()}) ===")
    print(f"--- GENERACIÓN DE EMBEDDINGS | BLOQUE: {TIER_SELECCIONADO.upper()} | MODO: {MODO_MUESTREO.upper()} ---")

    if TIER_SELECCIONADO == "todos":
        lista_datasets = (
            DATASETS_POR_TAMANO["pequenos"]
            + DATASETS_POR_TAMANO["medianos"]
            + DATASETS_POR_TAMANO["gigantes"]
        )
    elif TIER_SELECCIONADO in DATASETS_POR_TAMANO:
        lista_datasets = DATASETS_POR_TAMANO[TIER_SELECCIONADO]
    else:
        print(f"[X] Error: '{TIER_SELECCIONADO}' no es válido.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Dispositivo detectado: {device.upper()}\n")

    print("[*] Cargando modelo Sentence-BERT ('all-MiniLM-L6-v2')...")
    modelo_sbert = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    for sub in ["embeddings", "labels", "textos"]:
        os.makedirs(os.path.join("datos_tesis", sub), exist_ok=True)

    for cfg in lista_datasets:
        repo = cfg["repo"]
        col_text = cfg["col_text"]
        col_label = cfg["col_label"]
        k_clases = len(cfg["cuotas_desb"])

        # Verificar de antemano si ya existen todas las variantes pedidas para no descargar el dataset innecesariamente
        pendientes = []
        if MODO_MUESTREO in ("balanceado", "ambos"):
            pendientes.append((cfg["name"], [MUESTRAS_POR_CLASE] * k_clases))
        if MODO_MUESTREO in ("desbalanceado", "ambos"):
            pendientes.append((cfg["name_desb"], cfg["cuotas_desb"]))

        faltantes = [
            (nom, cuo)
            for nom, cuo in pendientes
            if not (
                os.path.exists(os.path.join("datos_tesis", "embeddings", f"embeddings_{nom}.npy"))
                and os.path.exists(os.path.join("datos_tesis", "labels", f"labels_{nom}.npy"))
                and os.path.exists(os.path.join("datos_tesis", "textos", f"textos_{nom}.json"))
            )
        ]

        print(f"\n==========================================")
        print(f"[*] Dataset: {repo}")

        if not faltantes:
            print(f"[➔] Todas las variantes pedidas ya existen para '{repo}'. Omitiendo descarga...")
            continue

        try:
            ds_dict = load_dataset(repo)
            particiones = list(ds_dict.keys())

            splits_a_unir = [ds_dict[k] for k in particiones if k != "unsupervised"]
            ds_completo = concatenate_datasets(splits_a_unir)

            if col_text not in ds_completo.column_names:
                posibles = [
                    c for c in ds_completo.column_names
                    if c in ["text", "sentence", "review_text", "content", "question_title"]
                ]
                col_text = posibles[0] if posibles else col_text

            if col_label not in ds_completo.column_names:
                posibles_lbl = [
                    c for c in ds_completo.column_names
                    if c in ["label", "labels", "topic", "l1", "sentiment"]
                ]
                col_label = posibles_lbl[0] if posibles_lbl else col_label

            textos_completos = [t if t is not None else "" for t in ds_completo[col_text]]
            etiquetas_completas = np.array(ds_completo[col_label])

            for nombre_salida, cuotas in pendientes:
                procesar_y_guardar_variante(
                    modelo_sbert=modelo_sbert,
                    textos_completos=textos_completos,
                    etiquetas_completas=etiquetas_completas,
                    nombre_salida=nombre_salida,
                    cuotas=cuotas,
                    seed=SEMILLA,
                )

        except Exception as e:
            print(f"[X] Error al procesar {repo}: {e}")

    tiempo_total = time.perf_counter() - tiempo_total_inicio
    minutos = int(tiempo_total // 60)
    segundos = tiempo_total % 60

    print("\n==========================================")
    print(f"--- BLOQUE '{TIER_SELECCIONADO.upper()}' FINALIZADO ---")
    print(f"[⏱] TIEMPO TOTAL DE EJECUCIÓN DEL SCRIPT: {tiempo_total:.2f} segundos ({minutos} min {segundos:.2f} s)")
    print("==========================================")


if __name__ == "__main__":
    main()