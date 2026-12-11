
import time
import gc
import torch
import numpy as np
from sentence_transformers import SentenceTransformer

torch.set_num_threads(4)

modelos = [
    ("SBERT", "sentence-transformers/all-MiniLM-L6-v2", 32, 384),
    ("E5", "intfloat/e5-base-v2", 16, 768),
    ("BGE", "BAAI/bge-large-en-v1.5", 8, 1024)
]

documentos = [
    "Artificial intelligence is transforming technology.",
    "The football team won the championship.",
    "The stock market experienced significant growth.",
    "Scientists discovered a new medical treatment.",
    "Machine learning enables automatic text classification."
]

for nombre, ruta, batch, dimension in modelos:

    print("\n" + "=" * 60)
    print("Modelo:", nombre)
    print("Repositorio:", ruta)

    inicio = time.perf_counter()

    modelo = SentenceTransformer(ruta, device="cpu")

    tiempo_carga = time.perf_counter() - inicio

    textos = documentos.copy()

    if nombre == "E5":
        textos = ["query: " + texto for texto in textos]

    inicio = time.perf_counter()

    embeddings = modelo.encode(
        textos,
        batch_size=batch,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    tiempo = time.perf_counter() - inicio

    normas = np.linalg.norm(embeddings, axis=1)

    print("\nRESULTADOS")
    print("Dimensiones:", embeddings.shape)
    print("Tipo de dato:", embeddings.dtype)
    print("Tokens maximos:", modelo.max_seq_length)
    print("Tiempo de carga:", round(tiempo_carga, 4), "s")
    print("Tiempo de vectorizacion:", round(tiempo, 4), "s")
    print("Documentos por segundo:", round(len(textos) / tiempo, 4))
    print("Normalizacion L2:", np.allclose(normas, 1.0, atol=1e-5))

    assert embeddings.shape == (len(documentos), dimension)
    assert np.isfinite(embeddings).all()
    assert np.allclose(normas, 1.0, atol=1e-5)

    print("Validacion: CORRECTA")

    del modelo
    del embeddings

    gc.collect()

print("\nTODAS LAS PRUEBAS FINALIZADAS CORRECTAMENTE.")
