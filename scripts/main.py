"""Orquestador del pipeline experimental. Ejecutar desde cualquier directorio."""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
MODELOS = ['sbert', 'e5_base', 'bge_large']

def plan(args):
    modelos = MODELOS if args.embedder == 'todos' else [args.embedder]
    etapas = []
    def agregar(nombre, *opciones):
        etapas.append([sys.executable, str(SCRIPTS / nombre), *opciones])
    if args.modo in ('completo', 'embeddings'):
        agregar('01_generar_embeddings.py', '--embedder', args.embedder)
    if args.modo in ('completo', 'prototipos'):
        agregar('02_prototipos_llm.py', '--embedder', args.embedder)
    if args.modo in ('completo', 'validacion'):
        agregar('07_validar_embeddings.py')
    if args.modo in ('completo', 'experimentos'):
        for modelo in modelos:
            agregar('03_correr_experimentos.py', '--embedder', modelo)
    if args.modo in ('completo', 'analisis'):
        agregar('04_analisis_y_pruebas.py', '--embedder', args.embedder, '--llm', args.llm, '--modo', args.modo_04)
    if args.modo == 'comparacion' or (args.modo in ('completo', 'analisis') and args.embedder == 'todos'):
        agregar('06_comparar_embedders.py')
    return etapas

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--embedder', choices=MODELOS+['todos'], default='todos')
    p.add_argument('--modo', choices=['completo','embeddings','prototipos','validacion','experimentos','analisis','comparacion'], default='analisis')
    p.add_argument('--llm', choices=['qwen','gemma','todos'], default='todos', help='Solo afecta diagnósticos del módulo 04')
    p.add_argument('--modo-04', choices=['estadisticas','auditoria','inferencia','asignaciones','todo'], default='estadisticas')
    p.add_argument('--simular', action='store_true', help='Mostrar el plan sin ejecutar ni escribir archivos')
    args = p.parse_args()
    if args.modo in ('validacion','comparacion','completo') and args.embedder != 'todos':
        p.error('Este modo requiere --embedder todos: los módulos 06 y 07 verifican los tres modelos.')
    etapas = plan(args)
    print('Plan de ejecución:', flush=True)
    for i, cmd in enumerate(etapas,1):
        print(f'  {i}. {subprocess.list2cmdline(cmd)}', flush=True)
    if args.simular:
        return 0
    faltantes = [cmd[1] for cmd in etapas if not Path(cmd[1]).is_file()]
    if faltantes:
        p.error('Scripts no encontrados: '+', '.join(faltantes))
    log = ROOT / 'resultados' / 'tiempos_pipeline.txt'
    log.parent.mkdir(parents=True, exist_ok=True)
    def registrar(msg):
        print(msg, flush=True)
        with log.open('a',encoding='utf-8') as f:
            f.write(f'{datetime.now().isoformat(timespec="seconds")} | {msg}\n')
    inicio = time.perf_counter(); estado = 'ERROR'; codigo = 1
    registrar(f'INICIO | {args}')
    try:
        for i, cmd in enumerate(etapas,1):
            t = time.perf_counter()
            nombre = Path(cmd[1]).name + ' ' + ' '.join(cmd[2:])
            registrar(f'[{i}/{len(etapas)}] INICIO | {nombre}')
            res = subprocess.run(cmd, cwd=ROOT, check=False)
            registrar(f'FIN | {nombre} | código {res.returncode} | {time.perf_counter()-t:.6f} s')
            if res.returncode:
                codigo = res.returncode if res.returncode > 0 else 1
                return codigo
        estado = 'OK'; codigo = 0
        return codigo
    except KeyboardInterrupt:
        estado = 'INTERRUMPIDO'; return 130
    finally:
        registrar(f'PIPELINE | {estado} | TOTAL: {time.perf_counter()-inicio:.6f} s')

if __name__ == '__main__':
    sys.exit(main())
