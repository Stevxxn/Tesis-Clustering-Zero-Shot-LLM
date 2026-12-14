
import json
import time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "datos_tesis"

MODELOS = {
    "sbert": 384,
    "e5_base": 768,
    "bge_large": 1024
}

DATASETS = [
    f"{ds}_{variante}"
    for ds in [
        "ag_news",
        "emotion",
        "multiclass_sentiment",
        "sst5",
        "yahoo_answers"
    ]
    for variante in ["500", "desb"]
]

SEMILLAS = [42, 123, 2024, 7, 99]


def validar_matriz(ruta, filas, dimension):

    matriz = np.load(ruta, allow_pickle=False)

    assert matriz.shape == (filas, dimension), (
        f"Dimensiones incorrectas: {ruta}"
    )

    assert matriz.dtype == np.float32, (
        f"Tipo de dato incorrecto: {ruta}"
    )

    assert np.isfinite(matriz).all(), (
        f"Valores invalidos: {ruta}"
    )

    normas = np.linalg.norm(matriz, axis=1)

    assert np.allclose(normas, 1.0, atol=1e-5), (
        f"Normalizacion incorrecta: {ruta}"
    )


inicio = time.perf_counter()
total = 0

for modelo, dimension in MODELOS.items():

    print("\n" + "=" * 65)
    print(f"MODELO: {modelo} | Dimension: {dimension}")
    print("=" * 65)

    if modelo == "sbert":
        carpeta = ROOT
    else:
        carpeta = ROOT / "embedders" / modelo

    documentos = 0
    prototipos = {"con_rol": 0, "sin_rol": 0}

    for ds in DATASETS:

        ruta_textos = ROOT / "textos" / f"textos_{ds}.json"

        with open(ruta_textos, encoding="utf-8") as f:
            textos = json.load(f)

        etiquetas = np.load(
            ROOT / "labels" / f"labels_{ds}.npy"
        )

        n = len(etiquetas)
        k = len(np.unique(etiquetas))

        assert len(textos) == n

        validar_matriz(
            carpeta / "embeddings" / f"embeddings_{ds}.npy",
            n,
            dimension
        )

        documentos += 1

        for variante, directorio in [("con_rol", "prototipos"), ("sin_rol", "prototipos_sin_rol")]:
            for semilla in SEMILLAS:
                for llm in ["qwen", "gemma"]:

                    nombre = f"prototipos_{llm}_{ds}"

                    relativa = (
                        Path(directorio) / f"semilla_{semilla}"
                    )

                    with open(
                        ROOT / relativa / f"{nombre}.json",
                        encoding="utf-8"
                    ) as f:
                        descripciones = json.load(f)

                    assert len(descripciones) == k

                    validar_matriz(
                        carpeta / relativa / f"{nombre}.npy",
                        k,
                        dimension
                    )

                    prototipos[variante] += 1


        print(
            f"[OK] {ds:<30} "
            f"N={n:<5} K={k:<3} "
            f"Dimension={dimension}"
        )

    total += documentos + sum(prototipos.values())

    print(f"\nMatrices de documentos: {documentos}")
    print(f"Matrices de prototipos con rol: {prototipos['con_rol']}")
    print(f"Matrices de prototipos sin rol: {prototipos['sin_rol']}")
    print(f"Total validado: {documentos + sum(prototipos.values())}")

print("\n" + "=" * 65)
assert total == 630, f"Total inesperado: {total}"
print("VALIDACION COMPLETADA CORRECTAMENTE")
print(f"Total de matrices validadas: {total}")
print(f"Tiempo total: {time.perf_counter() - inicio:.4f} s")
print("=" * 65)
