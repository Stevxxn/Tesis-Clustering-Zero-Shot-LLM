"""
scripts/03_correr_experimentos.py
=================================
Orquestador experimental que evalúa múltiples semillas de prototipos e inicialización
sobre corpus balanceados y desbalanceados bajo tres escenarios de cardinalidad:
  - Escenario A (A_Balanceado): Corpus balanceado [500, ...] + Cuotas balanceadas [500, ...]
  - Escenario B (B_Cuotas_Diferentes): Corpus balanceado [500, ...] + Cuotas asimétricas (ej. [400, 600, 450, 550])
  - Escenario C (C_Desbalanceado): Corpus desbalanceado real (ej. [800, 600, 400, 200]) + Cuotas balanceadas [500, ...]

Compara:
1. Baseline sin restricciones: K-Means++
2. Algoritmos del repositorio (sin LLM): KM-MILP, SCK1, CSCLP, HCAKC, K-MedoidsSC
3. Algoritmos guiados por LLM (Zero-Shot):
  - LLM-KM-MILP (Qwen 3.8 27B y Gemma 3 4B)
  - LLM-Greedy-KM (Qwen 3.8 27B y Gemma 3 4B)
"""
import os
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from algoritmos_base._common import compute_metrics, tabulate_clusters
from algoritmos_base.km_milp import clustering_with_size_constraints
from algoritmos_base.sck1_final import sck1_iterativo
from algoritmos_base.csclp import run_csclp_algo
from algoritmos_base.hcakc import hcakc_specified
from algoritmos_base.kmedoids import sc_medoids, pam_kaufman_rousseeuw
from algoritmos_llm.llm_km_milp import run_llm_km_milp
from algoritmos_llm.llm_greedy_km import run_llm_greedy_km

SEMILLAS = [42, 123, 2024, 7, 99]

DATASETS_EXPERIMENTOS = [
    # Corpus balanceados (Escenarios A y B)
    "ag_news_500",
    "emotion_500",
    "multiclass_sentiment_500",
    "sst5_500",
    "yahoo_answers_500",
    # Corpus desbalanceados (Escenario C)
    "ag_news_desb",
    "emotion_desb",
    "multiclass_sentiment_desb",
    "sst5_desb",
    "yahoo_answers_desb",
]

# Cuotas asimétricas (Escenario B) que suman exactamente N = K * 500
CUOTAS_DIFERENTES_POR_DS = {
    "ag_news_500": np.array([400, 600, 450, 550], dtype=int),                            # K=4, N=2000
    "emotion_500": np.array([400, 600, 450, 550, 420, 580], dtype=int),                  # K=6, N=3000
    "multiclass_sentiment_500": np.array([400, 600, 500], dtype=int),                    # K=3, N=1500
    "sst5_500": np.array([400, 600, 450, 550, 500], dtype=int),                          # K=5, N=2500
    "yahoo_answers_500": np.array([400, 600, 450, 550, 400, 600, 450, 550, 480, 520], dtype=int),  # K=10, N=5000
}

CARPETA_DATOS = ROOT_DIR / "datos_tesis"
CARPETA_RESULTADOS = ROOT_DIR / "resultados"

ARCHIVO_TIEMPOS = CARPETA_RESULTADOS / "tiempos_ejecucion.txt"


def registrar_tiempo(mensaje: str):
    """Guarda una línea con marca de tiempo en el archivo TXT de control."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(ARCHIVO_TIEMPOS, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {mensaje}\n")


def registrar_fila(
    resultados,
    escenario,
    semilla,
    dataset_name,
    nivel,
    algoritmo,
    y_true,
    y_pred,
    x_mat,
    dist_mat,
    exec_time,
    target,
):
    metrics = compute_metrics(y_true, y_pred, x_mat, dist_matrix=dist_mat)
    card_pred = tabulate_clusters(y_pred, len(target))
    dist_real = np.bincount(y_true)[1:]
    resultados.append({
        "Escenario": escenario,
        "Semilla": semilla,
        "Dataset": dataset_name,
        "Nivel": nivel,
        "Algoritmo": algoritmo,
        "N": len(y_pred),
        "K": len(target),
        "ARI": round(metrics["ARI"], 4),
        "AMI": round(metrics["AMI"], 4),
        "Silhouette": round(metrics["Silhouette_mean"], 4),
        "Tiempo_s": round(exec_time, 4),
        "Distribucion_Real": str(dist_real.tolist()),
        "Cardinalidad_Objetivo": str(target.tolist()),
        "Cardinalidad_Obtenida": str(card_pred.tolist()),
    })
    print(f"  [✓] {algoritmo:<24} | ARI: {metrics['ARI']:.4f} | AMI: {metrics['AMI']:.4f} | Sil: {metrics['Silhouette_mean']:.4f} | {exec_time:.2f}s")
    registrar_tiempo(
        f"Módulo 3 | {escenario} | Semilla {semilla} | {dataset_name} | {algoritmo}: {exec_time:.4f} s (ARI={metrics['ARI']:.4f}, AMI={metrics['AMI']:.4f})"
    )


def main():
    global CARPETA_RESULTADOS, ARCHIVO_TIEMPOS
    parser = argparse.ArgumentParser()
    parser.add_argument('--embedder', choices=['sbert','e5_base','bge_large','todos'], required=True)
    parser.add_argument("--piloto", action="store_true", help="AG News, escenario A, cinco semillas")
    parser.add_argument("--desde-cero", action="store_true", help="Recalcular también las configuraciones originales")
    args = parser.parse_args()
    if args.embedder == 'todos':
        import subprocess
        inicio_total = time.perf_counter()
        for modelo in ('sbert', 'e5_base', 'bge_large'):
            print(f'\n[EMBEDDER] {modelo}', flush=True)
            comando = [sys.executable, '-u', str(Path(__file__).resolve()), '--embedder', modelo]
            if args.piloto:
                comando.append('--piloto')
            if args.desde_cero:
                comando.append('--desde-cero')
            subprocess.run(comando, cwd=ROOT_DIR, check=True)
        print(f'\n[FIN] Todos los embedders | {time.perf_counter()-inicio_total:.2f} s', flush=True)
        return
    datasets = ["ag_news_500"] if args.piloto else DATASETS_EXPERIMENTOS
    vector_dir = CARPETA_DATOS if args.embedder == 'sbert' else CARPETA_DATOS / 'embedders' / args.embedder
    dim = {'sbert':384,'e5_base':768,'bge_large':1024}[args.embedder]
    origen = ROOT_DIR / 'resultados' / args.embedder / 'metricas_consolidadas.csv'
    CARPETA_RESULTADOS = ROOT_DIR / 'resultados' / 'v0.11' / args.embedder
    if args.piloto:
        CARPETA_RESULTADOS = CARPETA_RESULTADOS / "piloto"
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    ARCHIVO_TIEMPOS = CARPETA_RESULTADOS / 'tiempos_ejecucion.txt'
    t_global_ini = time.perf_counter()
    registrar_tiempo("=== INICIO MÓDULO 3 | VALIDACIÓN ===")
    for ds in datasets:
        y = np.load(CARPETA_DATOS / 'labels' / f'labels_{ds}.npy')
        x = np.load(vector_dir / 'embeddings' / f'embeddings_{ds}.npy')
        assert x.shape == (len(y), dim) and np.isfinite(x).all()
        for seed in SEMILLAS:
            for llm in ('qwen','gemma'):
                for directorio in ('prototipos', 'prototipos_sin_rol'):
                    v = np.load(vector_dir / directorio / f'semilla_{seed}' / f'prototipos_{llm}_{ds}.npy')
                    assert v.shape == (len(np.unique(y)), dim) and np.isfinite(v).all()
    registrar_tiempo(f"Validación inicial: {time.perf_counter()-t_global_ini:.4f} s")
    registrar_tiempo("=== INICIO MÓDULO 3: EXPERIMENTOS MULTI-SEMILLA Y MULTI-ESCENARIO (A, B, C) ===")
    resultados = []
    anteriores = None
    if not args.desde_cero:
        anteriores = pd.read_csv(origen)
        claves = ['Dataset', 'Escenario', 'Semilla', 'Algoritmo']
        assert len(anteriores) == 750 and not anteriores.duplicated(claves).any()
        assert anteriores['Embedder'].eq(args.embedder).all()
        assert set(anteriores['Semilla']) == set(SEMILLAS)
        assert np.isfinite(anteriores[['ARI','AMI','Silhouette','Tiempo_s']].to_numpy()).all()
        anteriores = anteriores.drop(columns=['NMI'], errors='ignore')
        if args.piloto:
            anteriores = anteriores[(anteriores.Dataset == 'ag_news_500') & (anteriores.Escenario == 'A_Balanceado')]
        assert len(anteriores) == (50 if args.piloto else 750)
        print(f'[REUTILIZACION] {len(anteriores)} registros v0.10', flush=True)


    for ds in datasets:
        emb_path = vector_dir / "embeddings" / f"embeddings_{ds}.npy"
        lbl_path = CARPETA_DATOS / "labels" / f"labels_{ds}.npy"

        if not (emb_path.exists() and lbl_path.exists()):
            print(f"[!] Saltando {ds}: faltan embeddings o labels en {CARPETA_DATOS}.")
            continue

        print(f"\n============================================================")
        print(f"CARGANDO CORPUS: {ds}")
        print(f"============================================================")

        x_mat = np.load(emb_path)
        y_raw = np.load(lbl_path)

        # Normalizar etiquetas reales a 1..K
        _, y_true_0 = np.unique(y_raw, return_inverse=True)
        y_true = y_true_0 + 1
        k = int(len(np.unique(y_true)))
        dist_real = np.bincount(y_true)[1:]
        target_balanceado = np.full(k, len(x_mat) // k, dtype=int)  # [500, 500, ...]

        # Definir escenarios aplicables según si el dataset es balanceado (*_500) o desbalanceado (*_desb)
        if ds.endswith("_desb"):
            escenarios = {
                "C_Desbalanceado": target_balanceado,
            }
        else:
            target_diferente = CUOTAS_DIFERENTES_POR_DS[ds]
            assert int(np.sum(target_diferente)) == len(x_mat), (
                f"Las cuotas de {ds} ({np.sum(target_diferente)}) no suman N={len(x_mat)}"
            )
            escenarios = {
                "A_Balanceado": target_balanceado,
                "B_Cuotas_Diferentes": target_diferente,
            }

        if args.piloto:
            escenarios = {"A_Balanceado": escenarios["A_Balanceado"]}

        # Matriz de distancia coseno única por dataset
        dist_mat = squareform(pdist(x_mat, metric="cosine"))

        for nombre_escenario, target in escenarios.items():
            print(f"\n************************************************************")
            print(f"ESCENARIO: {nombre_escenario} | Real: {dist_real.tolist()} | Cuotas: {target.tolist()}")
            print(f"************************************************************")

            if args.desde_cero:
                # Algoritmos determinísticos sin semilla se calculan una vez por escenario
                t0 = time.perf_counter()
                medoids = pam_kaufman_rousseeuw(dist_mat, k)
                res_kmed = sc_medoids(dist_mat, k, target, medoids)
                t_kmed = time.perf_counter() - t0

                t0 = time.perf_counter()
                df_tmp = pd.DataFrame(x_mat)
                df_tmp["class"] = y_true
                res_csclp = run_csclp_algo(df_tmp, target.tolist(), dist_method="cosine")
                t_csclp = time.perf_counter() - t0

            for seed in SEMILLAS:
                print(f"\n--- {ds} | {nombre_escenario} | SEMILLA {seed} ---")

                if anteriores is not None:
                    bloque = anteriores[(anteriores.Dataset == ds) & (anteriores.Escenario == nombre_escenario) & (anteriores.Semilla == seed)]
                    assert len(bloque) == 10
                    esperados = {'K-Means++ (Sin Restric.)','KM-MILP','SCK1','K-MedoidsSC','HCAKC','CSCLP'} | {f'{metodo} ({llm})' for metodo in ['LLM-Greedy-KM','LLM-KM-MILP'] for llm in ['QWEN','GEMMA']}
                    assert set(bloque.Algoritmo) == esperados
                    import ast
                    for fila in bloque.to_dict('records'):
                        assert fila['N'] == len(x_mat) and fila['K'] == k
                        assert ast.literal_eval(fila['Distribucion_Real']) == dist_real.tolist()
                        assert ast.literal_eval(fila['Cardinalidad_Objetivo']) == target.tolist()
                        fila.pop('Embedder')
                        fila['Prompt'] = 'con_rol' if fila['Algoritmo'].startswith('LLM-') else 'no_aplica'
                        fila['Origen'] = 'v0.10'
                        resultados.append(fila)
                else:
                    # --- NIVEL 1: BASELINE SIN RESTRICCIONES (Varía por semilla) ---
                    t0 = time.perf_counter()
                    km_pred = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x_mat) + 1
                    registrar_fila(resultados, nombre_escenario, seed, ds, "1_Baseline", "K-Means++ (Sin Restric.)", y_true, km_pred, x_mat, dist_mat, time.perf_counter() - t0, target)

                    # --- NIVEL 2: ALGORITMOS DEL REPOSITORIO (SIN LLM) ---
                    t0 = time.perf_counter()
                    res_milp = clustering_with_size_constraints(x_mat, target, seed = seed, time_limit=60.0)
                    t_milp = time.perf_counter() - t0
                
                    t0 = time.perf_counter()
                    pred_hcakc = hcakc_specified(
                        x_mat, k, target,
                        distance_method="cosine",
                        random_state=seed
                    )
                    t_hcakc = time.perf_counter() - t0

                    registrar_fila(resultados, nombre_escenario, seed, ds, "2_Base_Constrained", "KM-MILP", y_true, res_milp["p"], x_mat, dist_mat, t_milp, target)

                    # SCK1 varía por semilla (inicialización aleatoria)
                    t0 = time.perf_counter()
                    rng = np.random.default_rng(seed)
                    init_c = x_mat[rng.choice(len(x_mat), size=k, replace=False)]
                    res_sck1 = sck1_iterativo(x_mat, k, init_c, target)
                    registrar_fila(resultados, nombre_escenario, seed, ds, "2_Base_Constrained", "SCK1", y_true, res_sck1["assignments"], x_mat, dist_mat, time.perf_counter() - t0, target)

                    registrar_fila(resultados, nombre_escenario, seed, ds, "2_Base_Constrained", "K-MedoidsSC", y_true, res_kmed["y_predict"], x_mat, dist_mat, t_kmed, target)
                    registrar_fila(resultados, nombre_escenario, seed, ds, "2_Base_Constrained", "HCAKC", y_true, pred_hcakc, x_mat, dist_mat, t_hcakc, target)
                    registrar_fila(resultados, nombre_escenario, seed, ds, "2_Base_Constrained", "CSCLP", y_true, res_csclp["y_predict"], x_mat, dist_mat, t_csclp, target)

                # --- NIVEL 3: PROPUESTA GUIADA POR LLM (Prototipos de la semilla actual) ---
                for variante, directorio in ([('con_rol','prototipos'), ('sin_rol','prototipos_sin_rol')] if args.desde_cero else [('sin_rol','prototipos_sin_rol')]):
                    carpeta_proto_seed = vector_dir / directorio / f"semilla_{seed}"
                    for llm_name in ["qwen", "gemma"]:
                        proto_path = carpeta_proto_seed / f"prototipos_{llm_name}_{ds}.npy"
                        if not proto_path.exists():
                            raise FileNotFoundError(proto_path)

                        print(f"  [LLM] {llm_name} | {variante}", flush=True)
                        prototipos = np.load(proto_path)

                        # 3.1 LLM-Greedy-KM
                        res_g = run_llm_greedy_km(x_mat, y_true, prototipos, target, dist_matrix=dist_mat)
                        registrar_fila(resultados, nombre_escenario, seed, ds, "3_Propuesta_LLM", f"LLM-Greedy-KM ({llm_name.upper()})", y_true, res_g["y_predict"], x_mat, dist_mat, res_g["Execution_Time"], target)
                        resultados[-1]["Prompt"] = variante
                        resultados[-1]["Origen"] = "v0.11"

                        # 3.2 LLM-KM-MILP
                        res_m = run_llm_km_milp(x_mat, y_true, prototipos, target, dist_matrix=dist_mat, time_limit=60.0)
                        registrar_fila(resultados, nombre_escenario, seed, ds, "3_Propuesta_LLM", f"LLM-KM-MILP ({llm_name.upper()})", y_true, res_m["y_predict"], x_mat, dist_mat, res_m["Execution_Time"], target)
                        resultados[-1]["Prompt"] = variante
                        resultados[-1]["Origen"] = "v0.11"

    df_final = pd.DataFrame(resultados)
    out_csv = CARPETA_RESULTADOS / "metricas_consolidadas.csv"
    df_final['Prompt'] = df_final['Prompt'].fillna('no_aplica')
    df_final['Origen'] = df_final['Origen'].fillna('v0.11')
    assert len(df_final) == (70 if args.piloto else 1050)
    assert not df_final.duplicated(['Dataset','Escenario','Semilla','Algoritmo','Prompt']).any()
    assert df_final['Prompt'].value_counts().to_dict() == ({'no_aplica':30,'con_rol':20,'sin_rol':20} if args.piloto else {'no_aplica':450,'con_rol':300,'sin_rol':300})
    df_final.insert(0, "Embedder", args.embedder)
    temporal = out_csv.with_suffix(".tmp")
    df_final.to_csv(temporal, index=False)
    temporal.replace(out_csv)

    dt_global = time.perf_counter() - t_global_ini
    print(f"\n[★] EXPERIMENTOS FINALIZADOS EN {dt_global:.2f} s.")
    print(f"[★] Resultados guardados en: {out_csv}")
    print(f"[★] Tiempos registrados en:  {ARCHIVO_TIEMPOS}")
    registrar_tiempo(f"=== FIN MÓDULO 3 | TIEMPO GLOBAL: {dt_global:.2f} s ===\n")


if __name__ == "__main__":
    main()