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


def main():
    import argparse
    from embedders_comunes import ROOT, MODELOS, seleccion, carpeta, vectorizar
    p=argparse.ArgumentParser(); p.add_argument('--embedder',choices=[*MODELOS,'todos'],default='sbert'); args=p.parse_args()
    os.chdir(ROOT.parent)
    inicio=time.perf_counter(); corpus={}
    for sub in ('textos','labels'): (ROOT/sub).mkdir(parents=True,exist_ok=True)
    configs=[c for grupo in DATASETS_POR_TAMANO.values() for c in grupo] if TIER_SELECCIONADO=='todos' else DATASETS_POR_TAMANO[TIER_SELECCIONADO]
    for cfg in configs:
        variantes=[]
        if MODO_MUESTREO in ('balanceado','ambos'): variantes.append((cfg['name'],[MUESTRAS_POR_CLASE]*len(cfg['cuotas_desb'])))
        if MODO_MUESTREO in ('desbalanceado','ambos'): variantes.append((cfg['name_desb'],cfg['cuotas_desb']))
        fuente=None
        for nombre,cuotas in variantes:
            txt=ROOT/'textos'/f'textos_{nombre}.json'; lbl=ROOT/'labels'/f'labels_{nombre}.npy'
            if txt.exists()!=lbl.exists(): raise RuntimeError(f'Corpus incompleto: {nombre}; restaurar respaldo')
            if not txt.exists():
                if any((carpeta(m)/'embeddings'/f'embeddings_{nombre}.npy').exists() for m in MODELOS) or any((ROOT/'prototipos').glob(f'semilla_*/prototipos_*_{nombre}.*')): raise RuntimeError(f'Corpus ausente con derivados existentes: {nombre}')
                if fuente is None:
                    ds=load_dataset(cfg['repo']); ds=concatenate_datasets([ds[k] for k in ds if k!='unsupervised'])
                    fuente=([t if t is not None else '' for t in ds[cfg['col_text']]],np.array(ds[cfg['col_label']]))
                textos,y=obtener_muestra_por_cuotas(*fuente,cuotas,seed=SEMILLA)
                if len(y)!=sum(cuotas): raise ValueError(f'Cuotas incompletas: {nombre}')
                txt.write_text(json.dumps(textos,ensure_ascii=False),encoding='utf-8'); np.save(lbl,y)
            textos=json.loads(txt.read_text(encoding='utf-8')); y=np.load(lbl,allow_pickle=False)
            if len(textos)!=len(y) or np.unique(y,return_counts=True)[1].tolist()!=list(cuotas): raise ValueError(f'Corpus incompatible: {nombre}')
            corpus[nombre]=textos
    for m in seleccion(args.embedder):
        vectorizar(m,[(t,carpeta(m)/'embeddings'/f'embeddings_{n}.npy') for n,t in corpus.items()],registrar_tiempo)
    registrar_tiempo(f'Módulo 1 | TOTAL: {time.perf_counter()-inicio:.6f} s')
if __name__=='__main__': main()
