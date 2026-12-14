"""Orquestador del pipeline experimental. Ejecutar desde cualquier directorio."""
import argparse
import csv
import json
from uuid import uuid4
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
        etapas.append([sys.executable, "-u", str(SCRIPTS / nombre), *opciones])
    if args.modo in ('completo', 'embeddings'):
        agregar('01_generar_embeddings.py', '--embedder', args.embedder)
    if args.modo in ('completo', 'prototipos'):
        agregar('02_prototipos_llm.py', '--embedder', args.embedder, '--prompt', 'todos')
    if args.modo in ('completo', 'validacion'):
        agregar('07_validar_embeddings.py')
    if args.modo in ('completo', 'experimentos'):
        for modelo in modelos:
            agregar('03_correr_experimentos.py', '--embedder', modelo, *(['--desde-cero'] if args.desde_cero else []))
    if args.modo in ('completo', 'analisis'):
        agregar('04_analisis_y_pruebas.py', '--embedder', args.embedder, '--llm', args.llm, '--modo', args.modo_04, '--prompt', 'todos')
    if args.modo == 'benchmarking':
        agregar('05_generar_nuevos_embeddings.py', '--embedder', args.embedder)
    if args.modo == 'comparacion' or (args.modo in ('completo', 'analisis') and args.embedder == 'todos'):
        agregar('06_comparar_embedders.py')
    return etapas

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--embedder', choices=MODELOS+['todos'], default='todos')
    p.add_argument('--modo', choices=['completo','embeddings','prototipos','validacion','experimentos','analisis','comparacion','benchmarking'], default='analisis')
    p.add_argument('--llm', choices=['qwen','gemma','todos'], default='todos', help='Solo afecta diagnósticos del módulo 04')
    p.add_argument('--modo-04', choices=['estadisticas','auditoria','inferencia','asignaciones','todo'], default='estadisticas')
    p.add_argument('--simular', action='store_true', help='Mostrar el plan sin ejecutar ni escribir archivos')
    p.add_argument('--desde-cero', action='store_true', help='Recalcular experimentos; en modo completo exige carpetas de datos y resultados ausentes o vacías')
    p.add_argument('--reanudar', action='store_true', help='Continuar el último pipeline completo registrado por esta versión')
    args = p.parse_args()
    checkpoint = ROOT / 'resultados' / 'v0.11' / 'checkpoint_pipeline.json'
    estado_guardado = None
    if args.reanudar:
        if args.modo != 'completo': p.error('--reanudar requiere --modo completo')
        if not checkpoint.is_file(): p.error('No existe checkpoint de un pipeline completo iniciado con esta versión')
        estado_guardado = json.loads(checkpoint.read_text(encoding='utf-8'))
        if estado_guardado['estado'] == 'OK': p.error('El pipeline registrado ya terminó correctamente')
        for clave, valor in estado_guardado['config'].items():
            setattr(args, clave, valor)
    config = {k:getattr(args,k) for k in ('modo','embedder','llm','modo_04','desde_cero')}
    if args.desde_cero and args.modo not in ('completo','experimentos'):
        p.error('--desde-cero solo admite completo o experimentos')
    if args.modo in ('validacion','comparacion','completo') and args.embedder != 'todos':
        p.error('Este modo requiere --embedder todos: los módulos 06 y 07 verifican los tres modelos.')
    etapas = plan(args)
    firma = [cmd[2:] for cmd in etapas]
    if estado_guardado and estado_guardado['plan'] != firma: p.error('El plan guardado no coincide con el actual')
    completadas = estado_guardado['completadas'] if estado_guardado else 0
    if type(completadas) is not int or not 0 <= completadas <= len(etapas): p.error('Checkpoint inválido')
    print('Plan de ejecución:', flush=True)
    for i, cmd in enumerate(etapas,1):
        print(f'  {i}. {subprocess.list2cmdline(cmd)}' + (' [COMPLETADO]' if i <= completadas else ''), flush=True)
    if args.simular:
        return 0
    faltantes = [cmd[2] for cmd in etapas if not Path(cmd[2]).is_file()]
    if faltantes:
        p.error('Scripts no encontrados: '+', '.join(faltantes))
    if args.modo == 'completo' and not args.reanudar and checkpoint.exists():
        p.error('Ya existe un checkpoint. Reanude o archive el checkpoint antes de iniciar otro pipeline.')
    if args.desde_cero and args.modo == 'completo' and not args.reanudar:
        for folder in (ROOT/'datos_tesis', ROOT/'resultados'):
            if folder.exists() and any(folder.iterdir()):
                p.error(f'Ejecución limpia requiere carpeta vacía o ausente: {folder}. No se elimina nada.')
    log = ROOT / 'resultados' / 'v0.11' / 'tiempos_pipeline.txt'
    log.parent.mkdir(parents=True, exist_ok=True)
    def registrar(msg):
        print(msg, flush=True)
        with log.open('a',encoding='utf-8') as f:
            f.write(f'{datetime.now().isoformat(timespec="seconds")} | {msg}\n')
    run_id = estado_guardado['run_id'] if estado_guardado else uuid4().hex
    acumulado = estado_guardado.get('tiempo_acumulado_s', 0.0) if estado_guardado else 0.0
    def guardar(estado):
        if args.modo != 'completo': return
        datos = dict(run_id=run_id, config=config, plan=firma, completadas=completadas,
                     estado=estado, tiempo_acumulado_s=acumulado + time.perf_counter()-inicio)
        tmp = checkpoint.with_suffix('.tmp')
        tmp.write_text(json.dumps(datos, indent=2), encoding='utf-8')
        tmp.replace(checkpoint)
    csv_path = log.with_suffix('.csv')
    def fila(modulo, embedder, start, elapsed, status, code):
        header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open('a', encoding='utf-8', newline='') as f:
            w=csv.writer(f)
            if header: w.writerow(['Run_ID','Modulo','Embedder','Fecha_Inicio','Fecha_Fin','Tiempo_s','Estado','Codigo_Salida'])
            w.writerow([run_id,modulo,embedder,start,datetime.now().isoformat(timespec='seconds'),f'{elapsed:.6f}',status,code])
    fecha_inicio = datetime.now().isoformat(timespec='seconds')
    inicio = time.perf_counter(); estado = 'ERROR'; codigo = 1
    registrar(f'{"REANUDACION" if args.reanudar else "INICIO"} | {run_id} | {args}')
    guardar('EN_CURSO')
    try:
        for i, cmd in enumerate(etapas,1):
            if i <= completadas:
                registrar(f'[{i}/{len(etapas)}] OMITIDO | etapa previamente completada')
                continue
            t = time.perf_counter()
            nombre = Path(cmd[2]).name + ' ' + ' '.join(cmd[3:])
            registrar(f'[{i}/{len(etapas)}] INICIO | {nombre}')
            fecha = datetime.now().isoformat(timespec='seconds')
            emb = cmd[cmd.index('--embedder')+1] if '--embedder' in cmd else 'todos'
            try:
                res = subprocess.run(cmd, cwd=ROOT, check=False)
            except KeyboardInterrupt:
                fila(Path(cmd[2]).name,emb,fecha,time.perf_counter()-t,'INTERRUMPIDO',130)
                raise
            except Exception:
                fila(Path(cmd[2]).name,emb,fecha,time.perf_counter()-t,'ERROR',1)
                raise
            fila(Path(cmd[2]).name,emb,fecha,time.perf_counter()-t,'OK' if res.returncode==0 else 'ERROR',res.returncode)
            registrar(f'FIN | {nombre} | código {res.returncode} | {time.perf_counter()-t:.6f} s')
            if res.returncode:
                codigo = res.returncode if res.returncode > 0 else 1
                return codigo
            completadas = i
            guardar('EN_CURSO')
        estado = 'OK'; codigo = 0
        return codigo
    except KeyboardInterrupt:
        estado = 'INTERRUMPIDO'; codigo = 130; return codigo
    finally:
        guardar(estado)
        fila('PIPELINE',args.embedder,fecha_inicio,time.perf_counter()-inicio,estado,codigo)
        registrar(f'PIPELINE | {estado} | TOTAL SESION: {time.perf_counter()-inicio:.6f} s | ACUMULADO: {acumulado+time.perf_counter()-inicio:.6f} s')

if __name__ == '__main__':
    sys.exit(main())
