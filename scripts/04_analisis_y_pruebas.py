"""
scripts/04_analisis_y_pruebas.py
================================
Módulo 4: Análisis de la Matriz de Costos, Inferencia Zero-Shot en tiempo real
y generación de resúmenes estadísticos (Media ± Desviación Estándar) y gráficas
multi-semilla y multi-escenario (A, B y C) para el documento de tesis.
"""
import argparse
import ast
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np

# Añadir la raíz del proyecto al path de Python para encontrar algoritmos_llm/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist




CARPETA_DATOS = ROOT_DIR / "datos_tesis"
CARPETA_RESULTADOS = ROOT_DIR / "resultados"
SEMILLAS = [42, 123, 2024, 7, 99]
SEMILLA_BASE_INSPECCION = SEMILLAS[0]
EMBEDDER = "sbert"
PROMPT = "con_rol"

def directorio_proto():
    return "prototipos" if PROMPT == "con_rol" else "prototipos_sin_rol"

CARPETA_VECTORES = CARPETA_DATOS
CARPETA_ENTRADA = CARPETA_RESULTADOS



def inspeccionar_matriz_costos(
    dataset_name: str = "ag_news_500",
    llm: str = "qwen",
    semilla: int = SEMILLA_BASE_INSPECCION,
):
    """
    Analiza la matriz de costos inicial C^(0) (n x k) antes y después de aplicar
    las restricciones de cardinalidad para una semilla de referencia.
    """
    print(f"\n============================================================")
    print(f"1. AUDITORÍA DE MATRIZ DE COSTOS: {dataset_name} ({llm.upper()} | Semilla {semilla} | {PROMPT})")
    print(f"============================================================")

    x_mat = np.load(CARPETA_VECTORES / "embeddings" / f"embeddings_{dataset_name}.npy")
    y_raw = np.load(CARPETA_DATOS / "labels" / f"labels_{dataset_name}.npy")
    prototipos = np.load(
        CARPETA_VECTORES / directorio_proto() / f"semilla_{semilla}" / f"prototipos_{llm}_{dataset_name}.npy"
    )

    _, y_true_0 = np.unique(y_raw, return_inverse=True)
    y_true = y_true_0 + 1
    k = len(np.unique(y_true))
    cupos = np.bincount(y_true)[1:]

    # Normalización L2 estricta (esférica)
    x_norm = x_mat / (np.linalg.norm(x_mat, axis=1, keepdims=True) + 1e-12)
    p_norm = prototipos / (np.linalg.norm(prototipos, axis=1, keepdims=True) + 1e-12)

    # Cálculo de la matriz de costos C^(0) (n x k)
    C = cdist(x_norm, p_norm, metric="cosine")
    print(f"[*] Dimensiones de la Matriz de Costos C^(0): {C.shape} (Documentos x Prototipos)")

    # Diagnóstico 1: Preferencia natural sin restricciones (argmin por fila)
    pref_natural = np.argmin(C, axis=1) + 1
    conteo_natural = np.bincount(pref_natural, minlength=k + 1)[1:]
    print(f"[*] Distribución natural (sin cupos):   {conteo_natural.tolist()}")
    print(f"[*] Distribución objetivo (con cupos):  {cupos.tolist()}")

    # Diagnóstico 2: Costo ideal vs. Costo tras aplicar restricción de tamaño
    costo_ideal = float(np.sum(np.min(C, axis=1)))
    from algoritmos_llm.llm_greedy_km import _greedy_constrained_assignment
    asignacion_restringida = _greedy_constrained_assignment(C, cupos)
    costo_restringido = float(sum(C[i, asignacion_restringida[i] - 1] for i in range(len(C))))
    incremento_pct = ((costo_restringido - costo_ideal) / costo_ideal) * 100 if costo_ideal > 0 else float("nan")

    print(f"[*] Costo total mínimo ideal (sin cupos): {costo_ideal:.2f}")
    print(f"[*] Costo total tras restricción tamaño:  {costo_restringido:.2f} (+{incremento_pct:.2f}% de ajuste por balanceo)")

    df_muestra = pd.DataFrame(
        C[:5],
        columns=[f"Prototipo_{j}" for j in range(k)],
        index=[f"Doc_{i}" for i in range(5)],
    )
    df_muestra["Asignado_Restringido"] = asignacion_restringida[:5]
    df_muestra.to_csv(CARPETA_RESULTADOS / f"auditoria_{dataset_name}_{llm}_{PROMPT}_s{semilla}.csv")
    return_row = dict(Embedder=EMBEDDER, Dataset=dataset_name, LLM=llm, Prompt=PROMPT, Semilla=semilla, Costo_ideal=costo_ideal, Costo_restringido=costo_restringido, Incremento_pct=incremento_pct)
    print("\n[*] Muestra de las primeras 5 filas de C^(0):")
    print(df_muestra.round(4))
    return return_row


def preparar_inferencia():
    from embedders_comunes import MODELOS
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(4)
    repo, dim, batch, prefix = MODELOS[EMBEDDER]
    modelo_sbert = SentenceTransformer(repo, device="cpu", local_files_only=True)

    textos_prueba = [
        "NASA launches a new deep space telescope to study distant exoplanets and galaxies.",
        "The central bank announced an unexpected interest rate cut amid inflation concerns.",
        "Real Madrid secured a dramatic victory in the Champions League final last night.",
        "United Nations leaders met in Geneva to negotiate a new international climate treaty.",
    ]

    emb_nuevos = modelo_sbert.encode([prefix + t for t in textos_prueba], batch_size=batch, normalize_embeddings=True)
    return textos_prueba, emb_nuevos


def probar_documentos_nuevos(
    dataset_name: str = "ag_news_500",
    llm: str = "qwen",
    semilla: int = SEMILLA_BASE_INSPECCION,
    datos_inferencia=None,
):
    """
    Prueba de inferencia Zero-Shot sobre textos nuevos no vistos, proyectándolos
    contra los prototipos descubiertos por el LLM.
    """
    print(f"\n============================================================")
    print(f"2. PRUEBA DE INFERENCIA ZERO-SHOT ({dataset_name} - {llm.upper()} | Semilla {semilla} | {PROMPT})")
    print(f"============================================================")

    carpeta_proto = CARPETA_VECTORES / directorio_proto() / f"semilla_{semilla}"
    proto_npy = carpeta_proto / f"prototipos_{llm}_{dataset_name}.npy"
    proto_json = CARPETA_DATOS / directorio_proto() / f"semilla_{semilla}" / f"prototipos_{llm}_{dataset_name}.json"

    if not proto_json.exists():
        raise FileNotFoundError(proto_json)

    prototipos = np.load(proto_npy)
    with open(proto_json, "r", encoding="utf-8") as f:
        info_temas = json.load(f)

    nombres_temas = [item.get("theme_name", f"Tema {i}") for i, item in enumerate(info_temas)]
    textos_prueba, emb_nuevos = datos_inferencia if datos_inferencia is not None else preparar_inferencia()
    matriz_costos_nuevos = cdist(emb_nuevos, prototipos, metric="cosine")

    filas = []
    for idx, texto in enumerate(textos_prueba):
        fila_costos = matriz_costos_nuevos[idx]
        ganador = int(np.argmin(fila_costos))
        print(f"\nTexto: '{texto}'")
        print(f"  -> Categoría descubierta: [{nombres_temas[ganador]}] (Costo coseno: {fila_costos[ganador]:.4f})")
        filas.append(dict(Embedder=EMBEDDER, Dataset=dataset_name, LLM=llm, Prompt=PROMPT, Semilla=semilla, Texto=texto, Cluster_Prototipo=ganador+1, Tema=nombres_temas[ganador], Costo_coseno=float(fila_costos[ganador])))
    return filas


def _graficar_subconjunto_ari(
    df: pd.DataFrame,
    datasets_lista: list,
    metodos: list,
    colores: list,
    titulo: str,
    nombre_archivo: str,
    ylim_max: float = None,
    mostrar_valores: bool = False,
):
    """Genera gráfica de barras agrupadas con media y desviación estándar entre semillas."""
    df_sub = df[(df["Dataset"].isin(datasets_lista)) & (df["Algoritmo"].isin(metodos))]
    if df_sub.empty:
        return

    pivote_mean = (
        df_sub.groupby(["Dataset", "Algoritmo"])["ARI"]
        .mean()
        .unstack("Algoritmo")
        .reindex(index=datasets_lista, columns=metodos)
    )
    pivote_std = (
        df_sub.groupby(["Dataset", "Algoritmo"])["ARI"]
        .std()
        .fillna(0.0)
        .unstack("Algoritmo")
        .reindex(index=datasets_lista, columns=metodos)
    )

    x = np.arange(len(datasets_lista))
    ancho = 0.8 / len(metodos)

    fig, ax = plt.subplots(figsize=(14 if len(datasets_lista) > 1 else 12, 5), dpi=300)

    for i, (metodo, color) in enumerate(zip(metodos, colores)):
        if metodo not in pivote_mean.columns:
            continue
        desplazamiento = (i - len(metodos) / 2 + 0.5) * ancho
        valores = pivote_mean[metodo].values
        errores = pivote_std[metodo].values

        barras = ax.bar(
            x + desplazamiento,
            valores,
            yerr=errores,
            capsize=2.5,
            error_kw={"elinewidth": 1, "ecolor": "#334155"},
            width=ancho,
            label=metodo,
            color=color,
        )

        if mostrar_valores:
            for barra, err in zip(barras, errores):
                h = barra.get_height()
                if not np.isnan(h):
                    ax.annotate(
                        f"{h:.4f}",
                        xy=(barra.get_x() + barra.get_width() / 2, h + err),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=6,
                        fontweight="bold",
                    )

    ax.set_title(titulo, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Adjusted Rand Index (ARI)", fontsize=11)
    ax.set_xlabel("Dataset", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(
        datasets_lista,
        rotation=15 if len(datasets_lista) > 1 else 0,
        ha="right" if len(datasets_lista) > 1 else "center",
    )
    if ylim_max:
        pass  # Escala automática: no recortar ARI negativos ni barras de error
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(title="Algoritmo", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    plt.tight_layout()
    img_out = CARPETA_RESULTADOS / nombre_archivo
    plt.savefig(img_out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[★] Gráfica guardada en alta resolución en: {img_out}")


def _graficar_comparativa_escenarios(
    df: pd.DataFrame,
    metodos: list,
    colores: list,
    nombre_archivo: str = "comparativa_escenarios_A_B_C.png",
):
    """Compara el ARI promedio global de cada algoritmo a través de los escenarios A, B y C."""
    if "Escenario" not in df.columns:
        return

    escenarios_orden = [
        e for e in ["A_Balanceado", "B_Cuotas_Diferentes", "C_Desbalanceado"]
        if e in df["Escenario"].unique()
    ]
    if len(escenarios_orden) < 2:
        return

    df_sub = df[df["Algoritmo"].isin(metodos)]
    pivote_mean = (
        df_sub.groupby(["Escenario", "Algoritmo"])["ARI"]
        .mean()
        .unstack("Algoritmo")
        .reindex(index=escenarios_orden, columns=metodos)
    )
    pivote_std = (
        df_sub.groupby(["Escenario", "Algoritmo"])["ARI"]
        .std()
        .fillna(0.0)
        .unstack("Algoritmo")
        .reindex(index=escenarios_orden, columns=metodos)
    )

    x = np.arange(len(escenarios_orden))
    ancho = 0.8 / len(metodos)

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)

    for i, (metodo, color) in enumerate(zip(metodos, colores)):
        if metodo not in pivote_mean.columns:
            continue
        desplazamiento = (i - len(metodos) / 2 + 0.5) * ancho
        valores = pivote_mean[metodo].values
        errores = pivote_std[metodo].values

        ax.bar(
            x + desplazamiento,
            valores,
            yerr=errores,
            capsize=2.5,
            error_kw={"elinewidth": 1, "ecolor": "#334155"},
            width=ancho,
            label=metodo,
            color=color,
        )

    ax.set_title("Impacto de Cardinalidad y Desbalanceo por Escenario (ARI Promedio)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Adjusted Rand Index (ARI)", fontsize=11)
    ax.set_xlabel("Escenario Experimental", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(escenarios_orden)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(title="Algoritmo", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    plt.tight_layout()
    img_out = CARPETA_RESULTADOS / nombre_archivo
    plt.savefig(img_out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[★] Gráfica comparativa de escenarios guardada en: {img_out}")


def generar_resumen_y_grafica():
    """
    Lee el CSV consolidado multi-semilla y multi-escenario del Módulo 3, calcula
    Media y Desviación Estándar por escenario/algoritmo y genera tablas y gráficas.
    """
    csv_path = CARPETA_ENTRADA / "metricas_consolidadas.csv"
    if not csv_path.exists():
        print(f"\n[!] Ejecuta primero scripts/03_correr_experimentos.py para generar {csv_path}")
        raise FileNotFoundError(csv_path)

    print(f"\n============================================================")
    print(f"3. RESUMEN GLOBAL MULTI-SEMILLA Y MULTI-ESCENARIO (A, B, C)")
    print(f"============================================================")

    df = pd.read_csv(csv_path)
    keys = ["Dataset", "Escenario", "Algoritmo", "Prompt", "Semilla"]
    if len(df) != 1050 or df.duplicated(keys).any() or set(df["Embedder"]) != {EMBEDDER}:
        raise ValueError("CSV definitivo inválido o embedder incorrecto")
    if not df.groupby(keys[:4])["Semilla"].apply(lambda x: set(x)=={42,123,2024,7,99}).all():
        raise ValueError("Semillas incompletas")
    if not np.isfinite(df[["ARI","AMI","Silhouette","Tiempo_s"]].to_numpy()).all():
        raise ValueError("Métricas no finitas")
    if df.Prompt.value_counts().to_dict() != {'no_aplica':450,'con_rol':300,'sin_rol':300}:
        raise ValueError('Variantes incompletas')
    if not df.groupby(['Dataset','Escenario','Semilla']).size().eq(14).all():
        raise ValueError('Configuraciones incompletas')
    exportar_estadisticas(df)
    llm_df = df[df.Prompt != 'no_aplica']
    metricas = ['ARI','AMI','Silhouette']
    llm_df.groupby(['Dataset','Escenario','Algoritmo','Prompt'])[metricas].agg(['mean','std']).to_csv(CARPETA_RESULTADOS / 'comparativa_prompts.csv')
    pares = llm_df.pivot(index=['Dataset','Escenario','Algoritmo','Semilla'], columns='Prompt', values=metricas)
    delta = pares.xs('con_rol',axis=1,level=1) - pares.xs('sin_rol',axis=1,level=1)
    delta = delta.rename(columns={m: f'{m}_con_menos_sin' for m in metricas})
    delta.to_csv(CARPETA_RESULTADOS / 'diferencias_pareadas_prompts.csv')
    df.groupby(['Algoritmo','Prompt'])['Tiempo_s'].agg(['mean','std','count']).to_csv(CARPETA_RESULTADOS / 'tiempos_clustering.csv')
    for metrica in metricas:
        tabla = llm_df.groupby(['Algoritmo','Prompt'])[metrica].mean().unstack()
        ax = tabla.plot.bar(figsize=(10,5), rot=15)
        ax.set_ylabel(metrica)
        ax.set_title(f'{EMBEDDER}: comparación de prompts ({metrica})')
        ax.figure.tight_layout()
        ax.figure.savefig(CARPETA_RESULTADOS / f'comparativa_prompts_{metrica}.png', dpi=300)
        plt.close(ax.figure)
    df = df.copy()
    df['Algoritmo'] = df['Algoritmo'] + df.Prompt.map({'no_aplica':'','con_rol':' [con rol]','sin_rol':' [sin rol]'})

    metricas_cols = ["ARI", "AMI", "Silhouette"]

    # Tabla numérica agrupada por Escenario, Nivel y Algoritmo
    resumen_mean = (
        df.groupby(["Escenario", "Nivel", "Algoritmo"])[metricas_cols]
        .mean()
        .round(4)
        .sort_values(by=["Escenario", "ARI"], ascending=[True, False])
    )
    resumen_std = (
        df.groupby(["Escenario", "Nivel", "Algoritmo"])[metricas_cols]
        .std()
        .fillna(0.0)
        .round(4)
        .reindex(resumen_mean.index)
    )

    print(resumen_mean)
    resumen_mean.to_csv(CARPETA_RESULTADOS / "tabla_promedios_tesis.csv")

    # Tabla formateada "Media ± Desviación" lista para el artículo científico
    tabla_paper = pd.DataFrame(index=resumen_mean.index)
    for col in metricas_cols:
        tabla_paper[col] = [
            f"{m:.4f} ± {s:.4f}" for m, s in zip(resumen_mean[col], resumen_std[col])
        ]
    tabla_paper.to_csv(CARPETA_RESULTADOS / "tabla_paper_mean_std.csv", encoding="utf-8-sig")
    print(f"\n[★] Tabla académica (Media ± Std) guardada en: {CARPETA_RESULTADOS / 'tabla_paper_mean_std.csv'}")

    metodos_clave = [
        "SCK1", "HCAKC", "K-MedoidsSC",
        "CSCLP",
        "K-Means++ (Sin Restric.)",
        "KM-MILP",
        "LLM-Greedy-KM (GEMMA)",
        "LLM-Greedy-KM (QWEN)",
        "LLM-KM-MILP (GEMMA)",
        "LLM-KM-MILP (QWEN)",
    ]
    colores_clave = ["#7f7f7f", "#bcbd22", "#e377c2", "#1f77b4", "#ff7f0e", "#2ca02c", "#17becf", "#d62728", "#9467bd", "#8c564b"]

    metodos_clave = [m + sufijo for m in metodos_clave for sufijo in ([" [con rol]", " [sin rol]"] if m.startswith("LLM-") else [""])]
    colores_clave = list(plt.get_cmap("tab20").colors[:14])
    print("")
    # Gráficas detalladas por cada escenario (A, B, C)
    for escenario in df["Escenario"].unique():
        df_esc = df[df["Escenario"] == escenario]
        ds_ag = ["ag_news_desb"] if escenario == "C_Desbalanceado" else ["ag_news_500"]
        ds_otros = (
            ["emotion_desb", "multiclass_sentiment_desb", "sst5_desb", "yahoo_answers_desb"]
            if escenario == "C_Desbalanceado"
            else ["emotion_500", "multiclass_sentiment_500", "sst5_500", "yahoo_answers_500"]
        )

        _graficar_subconjunto_ari(
            df=df_esc,
            datasets_lista=ds_ag,
            metodos=metodos_clave,
            colores=colores_clave,
            titulo=f"ARI en AG News — {escenario} (Media ± Std en 5 Semillas)",
            nombre_archivo=f"comparativa_ari_ag_news_{escenario}.png",
            ylim_max=0.74,
            mostrar_valores=True,
        )

        _graficar_subconjunto_ari(
            df=df_esc,
            datasets_lista=ds_otros,
            metodos=metodos_clave,
            colores=colores_clave,
            titulo=f"ARI en Datasets Subjetivos y Multiclase — {escenario} (Media ± Std)",
            nombre_archivo=f"comparativa_ari_otros_datasets_{escenario}.png",
            ylim_max=0.35,
            mostrar_valores=False,
        )

    # Gráfica comparativa resumen entre escenarios A, B y C
    _graficar_comparativa_escenarios(
        df=df,
        metodos=metodos_clave,
        colores=colores_clave,
        nombre_archivo="comparativa_escenarios_A_B_C.png",
    )


def exportar_asignacion_documentos(
    dataset_name: str = "ag_news_500",
    llm: str = "qwen",
    metodo: str = "milp",
    semilla: int = SEMILLA_BASE_INSPECCION,
    mostrar_primeros: int = 15,
):
    """
    Ejecuta la asignación final y muestra/exporta exactamente a qué clúster
    ingresó cada documento (Doc_1 -> Clúster X).
    """
    print(f"\n============================================================")
    print(f"4. DETALLE DE ASIGNACIÓN POR DOCUMENTO: {dataset_name} ({llm.upper()} - {metodo.upper()} | Semilla {semilla} | {PROMPT})")
    print(f"============================================================")

    carpeta_proto = CARPETA_VECTORES / directorio_proto() / f"semilla_{semilla}"
    x_mat = np.load(CARPETA_VECTORES / "embeddings" / f"embeddings_{dataset_name}.npy")
    y_raw = np.load(CARPETA_DATOS / "labels" / f"labels_{dataset_name}.npy")
    prototipos = np.load(carpeta_proto / f"prototipos_{llm}_{dataset_name}.npy")

    proto_json = CARPETA_DATOS / directorio_proto() / f"semilla_{semilla}" / f"prototipos_{llm}_{dataset_name}.json"
    nombres_temas = {}
    if proto_json.exists():
        with open(proto_json, "r", encoding="utf-8") as f:
            info_temas = json.load(f)
        for idx, item in enumerate(info_temas):
            nombres_temas[idx + 1] = item.get("theme_name", f"Clúster {idx + 1}")

    _, y_true_0 = np.unique(y_raw, return_inverse=True)
    y_true = y_true_0 + 1
    cupos = np.bincount(y_true)[1:]

    from algoritmos_llm.llm_greedy_km import run_llm_greedy_km
    from algoritmos_llm.llm_km_milp import run_llm_km_milp
    if metodo == "milp":
        res = run_llm_km_milp(x_mat, y_true, prototipos, cupos, time_limit=60.0)
    else:
        res = run_llm_greedy_km(x_mat, y_true, prototipos, cupos)

    asignaciones = res["y_predict"]

    filas = []
    for i, cluster_id in enumerate(asignaciones):
        filas.append({
            "Prompt": PROMPT,
            "Documento": f"Doc_{i + 1}",
            "Indice_0": i,
            "Cluster_Asignado": int(cluster_id),
            "Nombre_Tema_LLM": nombres_temas.get(int(cluster_id), f"Clúster {cluster_id}"),
            "Clase_Real_Dataset": int(y_true[i]),
        })

    df_asignaciones = pd.DataFrame(filas)

    print(f"[*] Mostrando los primeros {mostrar_primeros} documentos de {len(df_asignaciones)}:\n")
    for _, row in df_asignaciones.head(mostrar_primeros).iterrows():
        print(f"  {row['Documento']:<8} -> Clúster {row['Cluster_Asignado']} ({row['Nombre_Tema_LLM']})")

    out_csv = CARPETA_RESULTADOS / f"asignaciones_{dataset_name}_{llm}_{metodo}_{PROMPT}_s{semilla}.csv"
    df_asignaciones.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[★] Listado completo de los {len(df_asignaciones)} documentos guardado en:\n    {out_csv}")


def exportar_estadisticas(df):
    metricas = ["ARI", "AMI", "Silhouette"]
    grupos = ["Dataset", "Escenario", "Algoritmo", "Prompt"]
    resumen = df.groupby(grupos)[metricas].agg(["mean", "std"])
    resumen.columns = [f"{m}_{e}" for m,e in resumen.columns]
    resumen.to_csv(CARPETA_RESULTADOS / "resumen_estadistico.csv", encoding="utf-8-sig")
    df.groupby(["Algoritmo","Prompt"])[metricas].mean().to_csv(CARPETA_RESULTADOS / "tabla_global.csv")
    objetivo = df.Cardinalidad_Objetivo.map(ast.literal_eval)
    obtenido = df.Cardinalidad_Obtenida.map(ast.literal_eval)
    for a,b,n,k in zip(objetivo, obtenido, df.N, df.K):
        if len(a)!=k or len(b)!=k or sum(a)!=n or sum(b)!=n:
            raise ValueError("Cardinalidades inconsistentes")
    control = df[grupos + ["Semilla"]].copy()
    control["Exacto_orden"] = [a==b for a,b in zip(objetivo,obtenido)]
    control["Exacto_sin_orden"] = [sorted(a)==sorted(b) for a,b in zip(objetivo,obtenido)]
    control.to_csv(CARPETA_RESULTADOS / "cardinalidad_detalle.csv", index=False)
    control.groupby(["Escenario","Algoritmo","Prompt"])[["Exacto_orden","Exacto_sin_orden"]].agg(["sum","count","mean"]).to_csv(CARPETA_RESULTADOS / "cumplimiento_cardinalidad.csv")


def main():
    global EMBEDDER, CARPETA_VECTORES, CARPETA_RESULTADOS, CARPETA_ENTRADA, PROMPT
    parser = argparse.ArgumentParser(description="Análisis individual por embedder")
    parser.add_argument("--embedder", choices=["sbert","e5_base","bge_large","todos"], default="todos")
    parser.add_argument("--modo", choices=["estadisticas","auditoria","inferencia","asignaciones","todo"], default="estadisticas")
    parser.add_argument("--llm", choices=["qwen","gemma","todos"], default="todos")
    parser.add_argument("--prompt", choices=["con_rol","sin_rol","todos"], default="todos", help="Filtro para pruebas complementarias; estadísticas siempre completas")
    args = parser.parse_args()
    modelos = ["sbert","e5_base","bge_large"] if args.embedder == "todos" else [args.embedder]
    for EMBEDDER in modelos:
        CARPETA_VECTORES = CARPETA_DATOS if EMBEDDER == "sbert" else CARPETA_DATOS / "embedders" / EMBEDDER
        CARPETA_ENTRADA = ROOT_DIR / "resultados" / "v0.11" / EMBEDDER
        CARPETA_RESULTADOS = CARPETA_ENTRADA / "analisis"
        CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {EMBEDDER} | {args.modo} ===")
        inicio_embedder = time.perf_counter()
        if args.modo in ("estadisticas","todo"):
            generar_resumen_y_grafica()
        datos_inferencia = preparar_inferencia() if args.modo in ("inferencia", "todo") else None
        filas_inferencia = []
        llms = ["qwen", "gemma"] if args.llm == "todos" else [args.llm]
        filas_auditoria = []
        for PROMPT in (["con_rol","sin_rol"] if args.prompt == "todos" else [args.prompt]):
            for llm in llms:
                for semilla in SEMILLAS:
                    if args.modo in ("auditoria","todo"):
                        filas_auditoria.append(inspeccionar_matriz_costos(llm=llm, semilla=semilla))
                    if args.modo in ("inferencia","todo"):
                        filas_inferencia.extend(probar_documentos_nuevos(llm=llm, semilla=semilla, datos_inferencia=datos_inferencia))
                    if args.modo in ("asignaciones","todo"):
                        for metodo in ("milp","greedy"):
                            exportar_asignacion_documentos(llm=llm, metodo=metodo, semilla=semilla)

        if filas_auditoria:
            pd.DataFrame(filas_auditoria).to_csv(CARPETA_RESULTADOS / f"resumen_auditoria_{args.llm}_{args.prompt}.csv", index=False)
        if filas_inferencia:
            pd.DataFrame(filas_inferencia).to_csv(CARPETA_RESULTADOS / f"inferencias_{args.llm}_{args.prompt}.csv", index=False, encoding="utf-8-sig")
        with (CARPETA_RESULTADOS / "tiempos_ejecucion.txt").open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} | {EMBEDDER} | {args.modo} | {args.llm} | {args.prompt} | OK | {time.perf_counter()-inicio_embedder:.6f} s\n")


if __name__ == "__main__":
    inicio = time.perf_counter()
    estado = "ERROR"
    try:
        main()
        estado = "OK"
    finally:
        elapsed = time.perf_counter() - inicio
        ruta = ROOT_DIR / "resultados" / "v0.11" / "tiempos_modulo04.txt"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with ruta.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} | {' '.join(sys.argv[1:])} | {estado} | TOTAL: {elapsed:.6f} s\n")
        print(f"Tiempo global módulo 04: {elapsed:.4f} s ({estado})")

