# Aclaraciones para el equipo

Este archivo junta lo que antes estaba en los notebooks como notas internas: comandos de reconstrucción, rutas locales, máquinas, commits, recibos, cortes de ejecución y decisiones de organización. Lo sacamos de los notebooks para que la entrega se lea como un informe y no como una bitácora. Nada de lo que está acá cambia los resultados, que siguen en los notebooks.

Los pendientes y su estado están en `PENDIENTES.md`. Las salidas de código no se tocaron, así que algunas todavía muestran numeraciones viejas («notebook 06», «notebook 12», «notebook21») o rutas y nombres de host de la máquina donde se ejecutaron. En cada caso lo aclaramos abajo.

## 02_experimentos_opus

### `02_experimentos_opus`, sección 02 (baseline bilingüe)

Para preparar y correr desde la raíz, con las dependencias de `requirements.txt`:

```bash
python3 scripts/run_baseline.py --prepare-only
python3 scripts/run_baseline.py
```

La descarga inicial ocupa unos 95 MB. El script verifica fuentes y particiones si ya existen y no sobrescribe una corrida. Para otra semilla o configuración, guardar otra configuración JSON con un `experiment` nuevo, y si cambia la preparación, usar otro `data.name`. Con `tokenizers: ["bpe", "bpe_a"]` se pueden comprobar otras variantes existentes. La salida de la celda de corridas todavía menciona «notebook 06», que es la sección 03 actual.

### `02_experimentos_opus`, sección 03 (BPE e información en libros y noticias)

Para entrenar desde la raíz, con `requirements.txt` instalado:

```bash
python3 scripts/run_baseline.py --config configs/comparison_books.json
python3 scripts/run_baseline.py --config configs/comparison_globalvoices.json
```

El script no sobrescribe corridas. Para repetir, guardar otra configuración con un `experiment` nuevo, y si cambia la preparación, otro `data.name`. Los resultados quedan en `outputs/comparison_*_v1/`. Las celdas del notebook no reentrenan: leen resultados y completan la auditoría de libros, cuyas primeras corridas son anteriores a esa instrumentación. El resumen se guarda en `outputs/comparison_summary_v1.json` y la figura en `outputs/comparison_bpb.png`.

### `02_experimentos_opus`, sección 04 (desarrollo, controles y reserva)

Para preparar, entrenar y analizar desde la raíz:

```bash
python3 scripts/run_iteration.py --stage prepare
python3 scripts/run_iteration.py --workers 2
python3 scripts/analyze_iteration.py
```

`configs/iteration_v2.json` define el protocolo. La reanudación lee resultados guardados y no vuelve a evaluar la reserva. Los archivos de apertura identifican por hash la selección congelada y los checkpoints. `execution_notes.json` registra los dos intentos de entrenamiento repetidos y el cambio de dos a cuatro procesos. El análisis se exporta a `outputs/iteration_v2/analysis.json` y la figura a `outputs/iteration_v2/reserved_bpb.png`. Los textos de la reserva no se cargan en el análisis, solo las métricas ya guardadas.

### `02_experimentos_opus`, sección 05 (inicialización y réplicas)

Requiere los archivos locales de `iteration_v2`. Para ejecutar fuera del notebook, desde la raíz:

```bash
python3 scripts/run_replication.py --stage prepare --corpus GlobalVoices --language en
python3 scripts/run_replication.py --stage train --corpus GlobalVoices --language en
python3 scripts/run_replication.py --stage train
```

El último comando completa las cuatro condiciones y reutiliza noticias/inglés si ya terminó. En el notebook, `PREPARAR` y `ENTRENAR` empiezan en `False`: activarlos inicia la preparación o el entrenamiento. Los intentos incompletos se reentrenan y sus registros se archivan. Las corridas nuevas se guardan en `outputs/replication_v3/`. Los hashes de código, selección, datos y tokenizadores se registran antes de entrenar, y cambiar esas entradas requiere otro nombre de experimento. La salida de la lectura histórica lista los archivos de código modificados después del entrenamiento.

### `02_experimentos_opus`, sección 06 (diagnóstico de fusiones)

El código de análisis y las entradas quedan firmados, y la caché va en `outputs/merge_diagnostics_v1/`. Cambiar el diagnóstico requiere otro nombre de experimento. Se registran el tiempo de CPU y los bytes de train y de la muestra, sin estimar FLOPs. La lectura histórica de los 72 modelos lista cuatro archivos de código modificados después del entrenamiento (`bpe_cohesion.py`, `cohesion_experiment.py`, `merge_diagnostics.py` y `replication.py`).

### `02_experimentos_opus`, sección 07 (cohesión predictiva)

Pasos para preparar y entrenar desde el notebook: activar `PREPARAR = True` con `ENTRENAR = False` y revisar las tablas de la sección 5. Si se cumple el margen, activar `ENTRENAR = True` con `PREPARAR = False`. Al terminar, dejar ambos en `False` y volver a ejecutar el análisis. `CORPUS = None` e `IDIOMA = None` recorren las cuatro condiciones (12 modelos). Con `'GlobalVoices'` y `'en'` se entrenan tres. `ENTRENAR = True` también prepara lo que falte.

Desde la raíz:

```bash
python3 scripts/run_cohesion.py --stage prepare
python3 scripts/run_cohesion.py --stage train
```

El runner registra configuración y hashes antes de preparar y usa `outputs/cohesion_v1/`. Una corrida completa se reanuda solo con firmas coincidentes, y cambiar código o parámetros requiere otro nombre de experimento. Para no modificar la implementación histórica de la señal cruzada, la preparación ajusta sus tres n-gramas y reconstruye los dos de mitades que el helper no devuelve. Para publicar el notebook se omitió el log de entrenamiento y se desactivaron las opciones de ejecución.

### `02_experimentos_opus`, sección 08 (estabilidad)

Fases del notebook, todas con `False` por defecto: `PREPARAR = True` fija el protocolo y revisa grupos y copias. `EVALUAR_EXISTENTES = True` evalúa los 84 modelos anteriores sin entrenar. `ENTRENAR_NUEVAS = True` agrega las semillas 3 a 5 (84 entrenamientos). `EVALUAR_DISPONIBLES = True` evalúa todo lo completo y reutiliza evaluaciones firmadas. Desactivar cada opción al terminar su fase. Con `CORPUS = 'Books'` e `IDIOMA = 'en'` se empieza por libros/inglés (21 modelos anteriores y 21 nuevos).

Desde la raíz:

```bash
python3 scripts/run_stability.py --stage prepare
python3 scripts/run_stability.py --stage evaluate_existing
python3 scripts/run_stability.py --stage train
python3 scripts/run_stability.py --stage evaluate
```

Cada fase admite `--corpus Books --language en`. Reanudar verifica firmas, y cambiar código o parámetros requiere otro nombre de experimento. Los resultados van a `outputs/stability_v1/`. Para publicar el notebook se omitió el log de evaluación y se desactivaron las opciones de ejecución.

## 03_medicion_y_diagnostico

### `03_medicion_y_diagnostico`, sección 01 (pérdida por token)

El exportador es `scripts/export_token_losses.py`, que se invoca con el Python del kernel, en CPU, con 2 hilos y batch 32. Los checkpoints son de `stability_v1`, los tokenizadores de `replication_v3` y las particiones de `iteration_v2`. Los archivos `.npz` quedan en `outputs/token_losses/validation_v1/` y guardan los hashes del checkpoint, el tokenizador y la partición, las versiones y los parámetros de evaluación. `lm.py` no se modifica porque los protocolos de las secciones 07 y 08 de `02_experimentos_opus` exigen su hash.

### `03_medicion_y_diagnostico`, sección 02 (pipeline)

Con los artefactos locales, `python scripts/run_pipeline.py --stage all` corre ingesta, registro, análisis y plan según `configs/pipeline_v1.json`. `--stage train` ejecuta celdas del barrido de escala y no forma parte de `all`. Escribe en `outputs/tidy/`, `outputs/scale_plan/` y `configs/partition_ledger.json`. La ingesta busca el resumen de entrenamiento en la ruta de `stability._model_path`. El plan integrado del equipo, que antes era el apartado 8 de esta sección, está más abajo en este archivo.

### `03_medicion_y_diagnostico`, sección 04 (categorías y documentos)

Configuración: `configs/category_diagnostics_v1.json`. Módulo: `survey/category_diagnostics.py`. Comando completo: `python scripts/run_category_diagnostics.py --stage all`. `--stage freeze` verifica entradas y protocolo, `--stage extract` reanuda resultados compatibles y `--stage analyze` reconstruye contrastes y ejemplos. Antes de evaluar se congela `outputs/category_diagnostics_v1_reviewed/protocol.json` con la configuración, los hashes de 462 archivos de entrada y del código, y las versiones de Python, NumPy y PyTorch. Cambiar esa firma requiere otra carpeta.

La primera ejecución usó `outputs/category_diagnostics_v1/`. Se corrigió solo un metadato que contaba los estratos vacíos como documentos elegidos, y se repitió la misma evaluación en otra carpeta para no sobrescribir el protocolo original. No cambiaron datos, semillas, comparadores, categorías, intervalos ni reglas de selección.

Los textos, contextos y piezas de los ejemplos están solo en `outputs/category_diagnostics_v1_reviewed/examples_local.json`, fuera de Git. El JSON local también guarda los contrastes contra todos los controles.

## 04_tokenizadores_a_escala

### `04_tokenizadores_a_escala`, sección 01 (motor incremental)

La sección se reejecutó entera con el motor corregido: seis celdas de código con contadores 1 a 6, sin errores guardados, con Python 3.12.12 y el kernel `base`. Se retiraron metadatos de tiempos de celda heredados de ejecuciones anteriores. La atribución de tiempos a Apple Silicon de una corrida anterior no se conserva porque esta ejecución no registró hardware. La reserva antigua de TinyStories ya fue consultada y no sirve como evaluación independiente. La celda de validación numérica (apartado 7) tiene contador 6, después de las construcciones.

### `04_tokenizadores_a_escala`, sección 02 (pretokenización)

Los resultados completos y su procedencia de `compare_pretokenization.py` quedan locales en `outputs/pretokenization_real_v1/`. Los pilotos se preparan con `python scripts/prepare_dolma_pilot.py --config configs/dolma_pilot_v1.json --stage all` o con `configs/dolma_scale_pilot_v1.json`. El módulo `survey/` no toca los archivos de primer nivel porque los protocolos de las secciones 04 a 08 de `02_experimentos_opus` firman sus hashes (ver su docstring).

### `04_tokenizadores_a_escala`, sección 03 (dispersión y cohesión)

El piloto real se construyó con:

```bash
python scripts/build_pilot_tokenizers.py --train data/dolma_pilot_v1/train.jsonl --dev data/dolma_pilot_v1/signal_dev.jsonl --language en --pretokenization gpt2 --order 3 --alpha 0.9 --train-max-bytes 8388608 --sizes 512 2048 8192 16384 32768 --out-dir outputs/pilot_dolma_v1
```

Los tokenizadores de Dolma de `outputs/pilot_dolma_v1` identifican las corridas en GPU, por eso la prueba de reanudación usa un directorio temporal. Los tiempos de la sección 03 cambiaron respecto de ejecuciones anteriores.

## 05_piloto_dolma

### `05_piloto_dolma`, sección 01 (barrido de escala)

La revisión de la RTX 4090 lee artefactos locales de `outputs/scale_dolma_gpu_v1/` y escribe los derivados en `outputs/scale_dolma_gpu_v1_audit/`. El backend simulado escribe en `outputs/_dryrun/scale_v1`. La salida del apartado 4 dice «notebook 12», que es la numeración vieja de la sección 01 de `04_tokenizadores_a_escala`, y no se puede cambiar sin reejecutar. La mejora de 512 piezas que se diluye es la del «smoke test» inicial con una sola semilla.

### `05_piloto_dolma`, sección 02 (categorías en Dolma)

El diagnóstico se corre con `python scripts/run_category_diagnostics.py --config configs/scale_categories_dolma_v1.json --stage all`. Los textos, contextos y piezas de los ejemplos se guardan solo en `outputs/`, nunca en el notebook ni en Git. Las piezas se guardan en hexadecimal para no perder bytes UTF-8. Los derivados revisados están en `outputs/scale_categories_dolma_v1_reviewed/`.

### `05_piloto_dolma`, sección 03 (contexto en bytes)

Los insumos se verifican contra el registro de artefactos del piloto, `docs/datos/dolma_pilot_handoff.json` (105 archivos). Python 3.13.12, torch 2.14.1, numpy 2.5.4. La revisión del límite de bytes (apartado 8) se comparó con los planes del commit `6910384` y se ejecutó en CPU. El apartado 9 se agregó y ejecutó el 16 de noviembre de 2026 en una máquina local con macOS. El resto de las salidas es de la ejecución original. La condición de 512 piezas aparece repartida entre `vocab_sweep` (4 corridas) y `smoke` (2). `doc_bits.npz` no existe en ninguna carpeta y no hace falta. Las salidas de los modelos de OPUS no estaban en esa máquina, y las carpetas `outputs/04_modelo_chico` y `data/tinystories` no se verificaron. Al escribir el apartado 2, la primera versión de la aserción esperaba un inicio en 3 para el objetivo 4, y el error estaba en el valor esperado, no en la función.

La propuesta para los modelos nuevos, que después quedó adoptada como sensibilidad predeclarada en `docs/protocolo-escala-principal.md`, era mantener la evaluación original como medida principal, agregar una sensibilidad con contexto comparable en bytes con un presupuesto fijado antes de entrenar y una muestra por hash, y preferir la política en bytes para el análisis por documento o los ejemplos locales.

### `05_piloto_dolma`, sección 04 (intervención en embeddings)

Requiere los artefactos locales del piloto, fuera de Git: `outputs/pilot_dolma_v1/{bpe,information}_32768.json`, los seis directorios `outputs/scale_dolma_gpu_v1/vocab_sweep__v32768__xs__x1__*` y `data/dolma_scale_pilot_v1/train.jsonl`. Sin ellos los apartados 2 a 5 informan NO EJECUTADO. La ejecución completa tardó unos 15 minutos en una laptop con MPS, y los resultados por modelo quedan en `outputs/embedding_intervention_v1.json`. Python 3.13.12, NumPy 2.5.4, PyTorch 2.14.1.

## 06_datos_dolma

### `06_datos_dolma`, sección 01 (preparación con SQLite)

La celda de prefijos truncados del apartado 2 se agregó y ejecutó el 16 de noviembre de 2026 en macOS con Python 3.13.12. Las demás salidas son de la ejecución del 14 de noviembre en Linux (Python 3.12.12, NumPy 1.26.4, SQLite 3.51.1) y no se regeneraron, porque los apartados 6 y 7 miden memoria con `/proc`. Con el código corregido se volvieron a correr en macOS los apartados 1 a 5 sin fallos, y el CLI sobre los cuatro prefijos reales dio los mismos tres JSONL que el piloto.

Reconstrucción: instalar `requirements.txt` y ejecutar la sección desde la raíz (kernel python3, nbclient con timeout de 180 s por celda). Los ejemplos no necesitan red. La parte real requiere `data/dolma_scale_pilot_v1/raw` y su manifiesto original. Si faltan, informa NO EJECUTADO y no descarga. Los reportes de `outputs/nb24_real_*/verification.json` solo se reutilizan si coinciden código e insumos. Para preparar otra salida con los prefijos existentes:

```bash
python scripts/prepare_dolma_disk.py --config configs/dolma_scale_pilot_v1.json --raw-root data/dolma_scale_pilot_v1/raw --output-root data/dolma_disk_local --max-seconds 600
python scripts/prepare_dolma_disk.py --stage audit --output-root data/dolma_disk_local
```

Un corte cooperativo devuelve 75 y repetir el primer comando sigue desde la etapa en que quedó. El presupuesto de tiempo se revisa en checkpoints, no es un límite exacto. Cambiar configuración científica, código o entorno requiere una base de trabajo nueva. El runner puede leer los mismos JSONL, pero quien lea manifiestos tiene que distinguir el formato nuevo y conservar los archivos de grupos. Este trabajo no necesita GPU.

### `06_datos_dolma`, sección 02 (corpus principal)

La comprobación con la lista oficial necesita la copia local `data/dolma_v1_7_urls.txt`, que no se versiona. El ensayo y el corpus principal se prepararon en una máquina local con macOS. El tiempo del piloto usado como comparación es 15,2 s para 24.133 documentos en esa misma máquina. La muestra de 256 MiB también entra en las máquinas del laboratorio según la extrapolación. El manifiesto queda ligado al entorno donde se preparó, así que `prepare()` no lo reutiliza en otra máquina, pero la auditoría sí funciona.

Reconstrucción, con `requirements.txt` instalado, desde la raíz:

```bash
python -c "import json,sys; sys.path.insert(0,'src'); from pathlib import Path; from information_guided_bpe.survey import dolma_pilot; dolma_pilot.download(Path('.'), json.load(open('configs/dolma_scale_trial_v1.json')))"
python scripts/prepare_dolma_disk.py --config configs/dolma_scale_trial_v1.json --output-root data/dolma_scale_trial_v1
python scripts/prepare_dolma_disk.py --stage audit --output-root data/dolma_scale_trial_v1
```

La descarga pide solo los primeros 32 MiB de cada shard y exige respuesta parcial. Para el corpus principal se usan los mismos tres comandos con `dolma_scale_main_v1`. La descarga son 4,5 GiB y conviene repetirla si se corta, porque los recibos evitan bajar lo ya verificado. Los tiempos de los apartados 3 a 5 se leen de archivos `outputs/*_medicion.json`, escritos a mano a partir de `/usr/bin/time -l` en cada corrida. Corpus, SQLite y mediciones quedan fuera de Git, y sin ellos la sección informa NO EJECUTADO.

## 07_regimen_principal

### `07_regimen_principal`, sección 01 (runner de escala, apartados 1 a 12)

Los apartados 1 a 6 conservan las salidas de una Mac (Python 3.13.12, torch 2.14.1, numpy 2.5.4). Los apartados 7 y 8 se corrieron después en CPU con PyTorch 2.5.1+cpu. Los insumos se verifican contra el registro de artefactos del piloto. Las corridas del piloto se produjeron con el código del commit `7d20b78`, que se exporta con `git archive` como `code_root`. Antes del commit, la celda del apartado 4 dio resultados idénticos con ese código, comparación hecha fuera del notebook. Para repetir la auditoría completa de los 42 resultados hacen falta sus `doc_bits.npz` y checkpoints originales, que están en la máquina donde se entrenaron. Los estados v1 de corridas en curso hay que reiniciarlos con un directorio de resultados nuevo.

El inventario local del apartado 10 se hizo en la máquina de un integrante del equipo, y en su salida el nombre del host quedó tachado. Se genera con `python scripts/inspect_scale_resources.py` (salida en `outputs/resource_inventory/`). En cada máquina remota hay que correrlo con el Python de entrenamiento y agregar `--storage-root` por cada ruta de datos o checkpoints. No sumar el espacio de rutas del mismo filesystem. Cuota, persistencia y mantenimiento se confirman con el laboratorio. En esa etapa no se creó `scale_main_v1.json` con valores inventados.

La calibración del apartado 11 se corrió en `labo-s004-06` con `python -u scripts/validate_scale_cuda.py --calibrate --calibration-steps 100` en un checkout limpio de `e8f8c1b`. El Python del sistema no tenía torch y se usó el entorno de entrenamiento. Train y BPE de 32K verificados con hashes `6aff404e…` y `fc806d0e…`. Solo los recibos chicos se copiaron a la máquina local (`outputs/resource_inventory/labs004_training_env_*.json` y `labs004_calibration_100_20261118.json`, fuera de Git). El estado de unos 1,3 GB y los datos quedaron en el laboratorio. `procedencia.json` identifica commit, estado limpio y hashes. Después de la calibración se dejó de usar la GPU por instrucción del equipo hasta nuevo aviso.

### `07_regimen_principal`, sección 02 (igual cómputo)

Reconstrucción: dependencias en `requirements.txt`. Ejecutar las celdas desde la raíz con Jupyter o con `nbclient.NotebookClient`, kernel `python3` y timeout de 180 s por celda. Las salidas y checkpoints de los ejemplos quedan en `outputs/nb23_compute_*`, fuera de Git. `python -u scripts/validate_compute_comparison.py` corre estas mismas comprobaciones en CUDA y guarda una copia con salidas y procedencia en `outputs/validacion_computo_cuda_*`, sin Jupyter remoto. El script selecciona las celdas de código de esta sección por su `origen` (`23_comparacion_igual_computo.ipynb`). `--device cpu` completó las seis celdas en CPU, y la copia en GPU se guarda aparte sin sobrescribir las salidas del notebook. La salida del apartado 6 menciona «la calibración de 20 pasos», que es el valor por defecto de la calibración del apartado 9 de la sección 01.

### `07_regimen_principal`, sección 03 (tokenizadores finales)

Los cachés del constructor anteriores al recibo con huellas por documento requieren otra carpeta. La máquina de selección tenía 181 GiB de disco libre. El ejecutor secuencial vigila tiempo y VmRSS/VmHWM en Linux cada 50 ms, y un exceso breve invalida la búsqueda. El constructor individual no impone esas cotas. Las cotas no se aumentan porque otra máquina tenga más RAM. En un primer intento, la prueba del apartado 8.2 suponía que el worker imprimiría su PID antes del corte y falló. Se corrigió para usar el PID registrado por el padre y se repitió la sección completa.

Reconstrucción con el corpus principal, desde la raíz y con el snapshot extraído en `data/dolma_scale_main_v1/`:

```bash
python scripts/select_main_tokenizers.py --snapshot-root data/dolma_scale_main_v1 --out-dir outputs/tokenizers_main_selection_v1
python -u scripts/select_main_tokenizers.py --config outputs/tokenizers_main_selection_v1/registered_config.json --snapshot-root data/dolma_scale_main_v1 --out-dir outputs/tokenizers_main_selection_v1 --stage build --max-seconds 3600
```

El primer comando exige el manifiesto publicado y corre la auditoría completa antes de seleccionar. Puede leer `model_dev` para integridad, nunca para elegir. El presupuesto de una hora empieza después de la auditoría. `selection.json` conserva decisiones, exposiciones, código, comandos y cortes. Un intento cortado requiere otra salida. No pisar evidencia.

Recepción: copia comprimida en `outputs/traspaso_dolma_v1/` y contenido en `data/dolma_scale_main_v1/` (extracción de 59,4 s). Primera auditoría interrumpida con SIGINT (código 130) a las 19:47:18 UTC del 18/11. Durante la selección del 19/11 el padre terminó con 143/SIGTERM. Los recibos y el auxiliar forense quedan en el paquete. La construcción se detuvo el 19/11 a las 22:14:54 UTC por pedido del equipo de cerrar y continuar después. El intento quedó en `outputs/tokenizers_main_selection_v1/interrupted_final_20261119T221454Z/` y `registered_config.json` conserva la configuración exacta.

La selección y la matriz principal usaron el código de `9bddc41`, contrastado con Git. Para reconstruir la identidad histórica: `9bddc41`, el snapshot identificado y `registered_config.json` del paquete en un directorio nuevo. El código corregido de SIGTERM cambia la huella de procedencia pero no los algoritmos. Los JSON incluyen tiempos, así que reconstruir piezas y fusiones no reproduce el SHA de los JSON con telemetría. Paquete final: `outputs/traspaso_dolma_v1/tokenizers_main_final_v1_20261120.zip` (22.712.266 bytes), SHA-256 `5e7d75cc89614ad6f15902929f04490a1c4c6fb2e310dae12865a6218a611b29`, con CRC y hashes de sus 49 miembros verificados. Corpus, vocabularios y logs quedan fuera de Git.

### `07_regimen_principal`, sección 04 (preflight y protocolo, apartados 13 a 16)

Preflight: `python scripts/prepare_scale_preflight.py --out-dir outputs/scale_main_preflight_v2 --probe`, con directorio de salida nuevo y el snapshot y los tokenizadores finales en las rutas de `configs/scale_main_preflight_v1.json`. SHA-256 del recibo v2: `1d1f47c1692e116a91053d5a3f89fe33b5cd378f528078bee974e7ff26d52c9b`. Hash de configuración: `af90da3f7d8cc618697373d981ea8d8cdddb1336b6ad1f027b08bcfbc829d14e`. Las celdas reconstruyen las pruebas en CPU en directorios nuevos. No confundir espacio libre con cuota ni «una GPU por persona» con horas ilimitadas.

Paquete de calibración: `python scripts/prepare_scale_preflight.py --out-dir outputs/scale_main_preflight_v3 --probe --calibration-bundle`. La calibración se corrió en un checkout limpio de `99bb6d5c6ba92d411153d9f643e49c8ebdb160c9` con `python -u scripts/calibrate_scale_main.py --bundle outputs/scale_calibration_bundle_v1 --out-dir outputs/calibration_final_v1`. Para reconstruir, usar como `--bundle` la ruta `outputs/scale_main_preflight_v3/calibration_bundle`. El orquestador ejecuta solo las dos celdas con la etiqueta `calibrate_main_inputs_cuda`. Los recibos (`procedencia.json`, `calibration.json`, `inventory.json`, `encoding.json` y `calibration_execution.ipynb`) quedan en `outputs/calibration_final_remote_v1/`, fuera de Git. Los estados quedaron en el laboratorio: `bpe_train_state.pt` (1.326.529.024 bytes, SHA-256 `1d853ff361ea67885e344655f10b384a65c10f0d50cc53b80b6e21dbbf441dc9`) y `information_train_state.pt` (1.326.532.336 bytes, SHA-256 `6b5c0fc6aec79018ea4f324574d5a9c5d41a5e9e0de03b9685735506d8d3e6f8`). Son estados del corte de 600 actualizaciones, no modelos del estudio. La propuesta de un techo de 110 horas quedó retirada.

Flujos completos: `python scripts/prepare_main_streams.py --output-root outputs/main_streams_v1` (fuera de Git). Operación entre sesiones: por defecto una GPU en la máquina ya calibrada. El reparto 3/3/2 se usa solo después de registrar cada máquina. No terminar una sesión sin verificar el respaldo local fuera del laboratorio. Si falla, conservar el checkpoint remoto y no iniciar otra sesión. Traer solo los archivos de la corrida a un staging local con `rsync` o `scp`, excluyendo `_streams/`, `previous_attempts/`, corpus y `.part`, y verificar con:

```bash
python scripts/backup_scale_checkpoints.py --source outputs/lab_checkpoint_staging_v1/worker_0 --destination outputs/checkpoint_backups_v1/worker_0 --config configs/scale_main_v1.json --retain-generations 2
```

Cada worker usa su propio destino. Para restaurar, usar la generación en una raíz nueva con los mismos datos, tokenizadores y código, y reconstruir los flujos si no se conservaron. No elegir generaciones por pérdida.

Las conclusiones originales del apartado 16 mencionaban además que la cohorte externa está auditada pero no abierta, que BLiMP y la reversión tienen procedimientos y pilotos en CPU, y que ByteSpan tiene una comparación intrínseca final. Eso se trata en `08_capacidades_y_h4` y `10_extensiones_vocabulario`.

### `07_regimen_principal`, sección 05 (contrato de H2 y tablas)

Los ocho checkpoints reutilizados son los del preflight del viejo notebook 21 (ahora sección 04 de este notebook). La salida dice «notebook21». Artefactos locales: `outputs/results_contract_v1/historical_tidy.csv`, `historical_tables/`, `t1_current_selection.csv` y `summary.json`. Resumen versionado: `docs/datos/results_contract_v1_summary.json`. Reconstrucción: ejecutar solo esta sección con `outputs/scale_dolma_gpu_v1`, `outputs/pilot_dolma_v1` y `outputs/scale_categories_dolma_v1_reviewed` disponibles. No reejecutar las celdas anteriores con otra API. Los costos son los recibos observados, no presupuestos de GPU aprobados. El estado de los ocho modelos está en `PENDIENTES.md`.

## 08_capacidades_y_h4

### `08_capacidades_y_h4`, sección 01 (detectores de H4 y H2)

La primera celda imprime la raíz del repositorio (`information-guided-bpe-main`), que es la de la copia donde se ejecutó. Las pérdidas por token de los 42 modelos no estaban en ese entorno, por eso el apartado 6 usa los `loss_cv` agregados.

### `08_capacidades_y_h4`, sección 02 (capacidades y cruce de reservas)

BLiMP no está en el repositorio (CC-BY 4.0, se obtiene de `alexwarstadt/blimp`). La verificación con 5 de los 67 paradigmas reales se hizo fuera del notebook y no se reproduce. Los apartados 4 y 5 se llamaban 9 y 10 en el notebook original (los apartados intermedios nunca existieron en esta sección). Se conservaron las APIs ya integradas en `main` en lugar de duplicar los módulos que preveían las issues. Las dos celdas que repiten las pruebas (ids `27-bc218613` y `27-3a952e7c`) leen este notebook filtrando por `origen`. Las salidas muestran la raíz de la copia donde se ejecutaron (`information-guided-bpe-main`, `igbpe-main-preparation`).

Cruce real: recibos versionados `docs/datos/reserve_opening_v1_receipt.json`, `reserve_overlap_main_v1_report.json` y `dolma_final_accepted_v1_manifest.json`. `configs/main_reserve_ledger_v1.json` registra `opened/integrity_audit` con grupos externos verificados por SHA. Artefactos locales: `data/dolma_reserved_v1` (prefijos), `data/dolma_final_candidate_v1` (pool), `outputs/reserve_overlap_main_v1` (índice y primer cruce), `data/dolma_final_accepted_v1` (cohorte y verificación extendida). Reconstrucción: `scripts/prepare_reserved_sources.py --output data/dolma_reserved_v1`, `scripts/prepare_reserved_pool.py --raw-root data/dolma_reserved_v1 --output data/dolma_final_candidate_v1`, y ver `--help` de `audit_reserve_overlap.py` y `accept_reserved_cohort.py` para rutas y autorización. Usar configuración idéntica y rutas nuevas. El primer cruce se interrumpió y retomó: los 1.550,6 s del último tramo no son el costo total. La aceptación en CPU sumó unos nueve minutos.

BLiMP y reversión: `python scripts/prepare_blimp.py --output data/blimp_v1` y ejecutar solo esa sección. Checkpoints y tokenizadores en `outputs/scale_dolma_gpu_v1` y `outputs/tokenizers_main_selection_v1`. Resultados locales en `outputs/blimp_preparation_v1`, `outputs/reversal_preparation_v1` y `outputs/reversal_preparation_v2`. Los pesos del ajuste quedan en memoria y no alteran los originales.

## 09_extension_multilingue

### `09_extension_multilingue`, sección 01 (protocolo y corpus)

La condición para correr la matriz era revisar el protocolo, que el equipo confirmara la lista de idiomas y la matriz, y un turno de GPU que no compitiera con los ocho modelos principales. Al final los modelos se entrenaron en CPU (sección 02).

Reconstrucción, con `requirements.txt` instalado, desde la raíz y para cada idioma (`en`, `es`, `de`, `fi`, `tr`, `ru`, `eu`, `sw`):

```bash
python -c "import json,sys; sys.path.insert(0,'src'); from pathlib import Path; from information_guided_bpe.survey import multilingual_data as ml; ml.prepare_language(Path('.'), json.load(open('configs/multilingual_pilot_v1.json')), 'fi')"
python scripts/build_pilot_tokenizers.py --train data/multilingual_pilot_v1/fi/train.jsonl --dev data/multilingual_pilot_v1/fi/signal_dev.jsonl --language en --pretokenization gpt2 --order 3 --alpha 0.9 --sizes 8192 16384 --rules bpe information --train-max-bytes 33554432 --out-dir outputs/multilingual_pilot_v1/fi
```

`--language en` es el nombre del campo de texto en los JSONL, no el idioma. Cada idioma descarga 32 MiB, se prepara en medio minuto y construye sus tokenizadores en unos tres minutos con cerca de 3 GiB de RAM. El diagnóstico de japonés necesita su prefijo de 8 MiB: `ml.download_diagnostic(Path('.'), config, 'ja')`. Corpus y tokenizadores quedan en `data/multilingual_pilot_v1` y `outputs/multilingual_pilot_v1`, fuera de Git. Sin ellos los apartados 2 y 3 informan que no están preparados.

### `09_extension_multilingue`, sección 02 (resultados)

Requiere los corpus y tokenizadores de la sección 01 y los controles de `outputs/multilingual_controls_v1`. Para cada idioma, desde la raíz:

```python
import json, sys; sys.path.insert(0, 'src')
from pathlib import Path
from information_guided_bpe.survey import multilingual_data as ml, scale, scale_run
config = json.load(open('configs/multilingual_pilot_v1.json'))
settings = ml.scale_config(config, 'ru', 'cpu')            # o ml.control_scale_config(Path('.'), config, 'ru', 17, 'cpu')
for cell in scale.expand_grids(settings):
    scale_run.run_cell(cell, settings, Path('.'), backend='torch')   # reanudable
```

Cada modelo con 32 MiB tarda de 6 a 10 minutos en CPU con 4 hilos, y uno con 2 MiB unos 2 minutos. Los resultados quedan en `outputs/multilingual_models_v1` y `outputs/multilingual_model_controls_v1`, fuera de Git. Sin ellos, los apartados 4 a 6 informan que no se ejecutaron.

## 10_extensiones_vocabulario

### `10_extensiones_vocabulario`, sección 01 (ByteSpan)

El apartado 5 se llamaba 8 en el notebook original. Sus celdas se ejecutaron aparte y sus salidas se incorporaron sin reejecutar el piloto. No se modificó `SurveyBPE`. En la salida de su tercera celda se tachó la ruta local donde se guardó el recibo. El caché pickle de la señal es propio y local: no distribuirlo ni cargar uno de terceros, y no se versiona.

Reconstrucción del piloto, con `requirements.txt` instalado y los datos locales del corpus de ensayo (`data/dolma_scale_trial_v1`) y del piloto (`data/dolma_scale_pilot_v1`), primero las referencias y después la sección:

```bash
python scripts/build_pilot_tokenizers.py --train data/dolma_scale_trial_v1/train.jsonl --dev data/dolma_scale_trial_v1/signal_dev.jsonl --language en --pretokenization gpt2 --order 3 --alpha 0.9 --sizes 16384 32768 --rules bpe bpe_a information dispersion --train-max-bytes 33554432 --out-dir outputs/bytespan_pilot_v1/referencias
```

La sección tarda unos 10 minutos y necesita varios GiB de RAM por la señal de orden 7. Los tokenizadores y `resumen.json` quedan en `outputs/bytespan_pilot_v1`. Sin los datos, los apartados 2 a 4 informan NO EJECUTADO, y sin las referencias la tabla solo muestra ByteSpan.

Construcción final: se preservaron dos intentos anteriores en `outputs/bytespan_main_v1` y `outputs/bytespan_main_v1_verified`, que fallaron por comprobaciones del harness (metadatos y claves duplicadas del reporte), no por entrenamiento ni selección. El primer ajuste de señal costó 436,416 s. El segundo está en el recibo de costos. Para reconstruir, ejecutar solo el apartado 5 con los datos y dependencias de los tokenizadores finales, en una carpeta de salida nueva (`mkdir(exist_ok=False)` evita sobrescribir). Resultados en `outputs/bytespan_main_v1_validated`. `docs/datos/bytespan_main_v1_results.json` conserva métricas y hashes.

### `10_extensiones_vocabulario`, sección 02 (Scaffold y SA)

El train de los tokenizadores del piloto que no está disponible tiene hash `4dae5e2e…`. La construcción con 32 MiB se hizo con `scripts/build_pilot_tokenizers.py`, y la medición previa que reproduce los 1.868.157 tokens es la del 16 de noviembre en `outputs/tokenizer_scaling_32m`. El criterio de decisión se fijó en la issue #14, y la referencia de la sección 04 de `05_piloto_dolma` es la vieja #26 (así aparece en la salida del apartado 6). El cambio de la matriz prevista (BPE, información, Scaffold, SA y combinación) a Scaffold e información lo aprobó el equipo. El piloto está en el PR #69 (ver `PENDIENTES.md`). El primer paso es sin modelos (compresión, CV y uso del vocabulario con 16K).

Reconstrucción, con `data/dolma_scale_trial_v1` preparado (sección 02 de `06_datos_dolma`), desde la raíz:

```bash
python scripts/build_pilot_tokenizers.py --train data/dolma_scale_trial_v1/train.jsonl --dev data/dolma_scale_trial_v1/signal_dev.jsonl --language en --pretokenization gpt2 --order 3 --alpha 0.9 --sizes 16384 32768 --rules bpe information dispersion --train-max-bytes 33554432 --out-dir outputs/scaffold_sa_diag_v1/tokenizers
```

Tarda unos 5 minutos con 3,1 GiB de RAM. Los tokenizadores quedan en `outputs/scaffold_sa_diag_v1/`, fuera de Git. Sin ellos, los apartados 2 a 6 informan que no se ejecutaron.

## Plan integrado del equipo

Era el apartado 8 de la sección 02 de `03_medicion_y_diagnostico`. Lo conservamos como estaba, salvo la puntuación. Cuando dice «este notebook» o «esta sección» se refiere a `03_medicion_y_diagnostico`, y sus pendientes ya están reflejados en `PENDIENTES.md`.

### Plan integrado de continuidad y extensión (12/11/2026)

Decisión operativa del 12 de noviembre de 2026. La prioridad es preparar y ejecutar la comparación BPE/información en el régimen de mayor escala que pide el survey, después del piloto de la sección 01 de `05_piloto_dolma`. Scaffold-BPE + SA-BPE es una extensión secundaria acotada que reutiliza la evidencia y las herramientas del proyecto. La comparación principal no depende de que esa combinación mejore. Esta sección sustituye las propuestas de orden anteriores. No constituye una ejecución nueva ni modifica las salidas históricas. El [plan para compartir con el equipo](docs/plan-trabajo-equipo.md) distribuye entregables, revisiones y decisiones con este mismo orden.

#### 1. Un argumento que utiliza todo el recorrido anterior

La pregunta del survey sigue siendo si cambiar la selección de fusiones por información mejora BPB, con igual exposición a bytes y restricciones de eficiencia/capacidades. Las observaciones existentes justifican examinar los mecanismos y la generalización de esa selección, aunque el resultado no sea favorable.

- `01_tokenizadores`: fundamentos, BPE/BPE-A y ahorro sin superposición. Referencias para las propiedades de cualquier extensión.
- `02_experimentos_opus`, secciones 01–05: construcción del experimento, comparación bilingüe, desarrollo/reserva e inicialización por identidad de pieza. La sección 01 de `02_experimentos_opus` es histórica y tiene diferencias de evaluación. Las reservas consultadas no recuperan independencia.
- `02_experimentos_opus`, secciones 06–08: aproximación por tipos, margen de elección, cohesión, controles y estabilidad. Los 168 modelos muestran que reducir CV no basta para identificar una ventaja predictiva general. No prueban que el problema se resuelva corrigiendo solo la aproximación por tipos.
- `04_tokenizadores_a_escala` y sección 01 de este notebook: motor incremental, pretokenización común `gpt2` para nuevos pilotos Dolma, pérdidas alineadas a bytes y 40 tokenizadores hasta 32K. Incluyen dispersión y controles aleatorios. No hay que reconstruir esta infraestructura.
- Secciones 02 y 03 de este notebook: pipeline tidy, exposición de particiones y calibración de intervalos. La configuración histórica ejecutada arriba deja T1/T3/T4 vacías. La integración posterior de Dolma sí genera T1–T5. Son configuraciones distintas, no resultados contradictorios.
- Secciones 01 y 02 de `05_piloto_dolma` y sección 04 de este notebook: 42 modelos pequeños Dolma, siete condiciones y categorías/documentos. Ningún intervalo conservador global respalda una mejora de información. Más vocabulario o datos con `xs` no equivale a estudiar la capacidad de ~100M. En los fragmentos elegidos de la sección 02 de `05_piloto_dolma`, 62/63 tienen las mismas piezas locales y 63/63 posiciones de ventana distintas: es una limitación de atribución de esa muestra, no una frecuencia estimada para todo el corpus ni una invalidación del BPB original.

Todas las secciones anteriores son evidencia del recorrido. No todos tienen que ocupar una sección del paper ni reejecutarse. OPUS, piloto Dolma, régimen mayor y extensión se identifican por separado. Sus efectos no se mezclan como si fueran réplicas equivalentes.

#### 2. Preguntas, prioridades y condiciones de avance

Principal: ¿persiste el resultado mixto de información/BPE en un régimen mayor, con datos dimensionados, cómputo registrado y evaluación independiente? Es la continuación del survey, no una pregunta sustituida por combinar métodos. Si cambian capacidad y cantidad de datos, se estudia el nuevo régimen. No se atribuye causalmente toda diferencia al tamaño del modelo sin controles adicionales.

Secundaria: ¿controlar uso residual del vocabulario y diversidad de fuentes aporta algo distinto de uniformar información? La combinación Scaffold+SA permite una ablación, pero primero necesita una intervención medible, propiedades correctas y viabilidad. No se ha demostrado que esos mecanismos expliquen nuestros resultados.

Orden único: evidencia actual → cierre acotado de medición y preparación de escala → ejecución principal y piloto secundario con presupuesto separado → decisión de integración antes del test → tablas y escritura. La extensión puede avanzar durante la preparación de datos, pero no bloquear ni consumir los recursos reservados al principal. La escritura empieza con las tablas existentes y continúa durante todos los hitos.

#### 3. Hito 1: tres entregas de preparación, sin entrenamientos grandes

A — Evidencia y contexto. Asociar resultados de las secciones 02–04 de este notebook y de las secciones 01–02 de `05_piloto_dolma` con datos, configuraciones, código, entorno y hashes. Distinguir reconstrucción de derivados, reevaluación y entrenamiento. Mantener la política histórica como referencia y completar una sensibilidad acotada a cortes/contextos comparables en bytes con checkpoints existentes. Fijar fragmentos por una regla reproducible, rangos objetivo, exclusiones, contexto máximo en tokens y tratamiento de fronteras diferentes antes de medir. Una pérdida repartida proporcionalmente a bytes no es una sorpresa observada por byte. Declarar si la equivalencia de contexto solo es aproximada. Cierre: inventario y política de evaluación documentados, con resultado y límites del diagnóstico. No reejecutar todas las secciones para reorganizar.

Alcance inicial de A: 32K/×1, BPE/información, tres semillas (seis checkpoints existentes), por conexión con el vocabulario del survey. Fijar por hash hasta 64 documentos de desarrollo antes de medir. Documentar límites de muestra, no presentarla como confirmación ni ampliar automáticamente a todo el barrido.

B — Datos y cómputo de la comparación original. Preparar un régimen principal ~100M/32K, sin lanzar la grilla diagonal completa. Usar `survey.scale` para dimensionar y la infraestructura `scale_run`, `scale_audit` y pipeline para ejecutar/auditar. Agrupar hosts/copias y deduplicar antes del split. Fijar train, desarrollo y grupos/fuentes finales nuevos. Las fuentes reservadas del manifiesto actual aún necesitan auditoría cruzada. Registrar separadamente bytes de entrenamiento del tokenizador/señal y del Transformer. Elegir α y señal solo con train/desarrollo. Orden 3 y α=0,9 eran decisiones operativas del piloto, no una selección confirmatoria completada.

Dimensionamiento, no resultado experimental. `MODEL_LADDER['xl']` con 32K produce 110.532.864 parámetros totales y 84.973.056 no embebidos. Con 20 tokens únicos por parámetro no embebido y 4,574377947740193 bytes/token del BPE del piloto, se obtienen 7.773.977.470 bytes, unos 7,24 GiB, frente a 33.554.187 bytes de train actual. La cuenta se reconstruye con `scale.parameter_counts` y `configs/scale_dolma_gpu_v1.json`. Usa una heurística y una compresión aproximada, no establece un requisito empírico de suficiencia. Repetir épocas no agrega datos únicos. Medir nuevamente compresión y calibrar memoria/velocidad en la arquitectura objetivo antes de presupuestar. Los supuestos de `scale_v1.json` y los tiempos de `xs` no son mediciones del principal. Cierre B: manifiestos auditados, configuración con rutas/valores reales, matriz y recursos acordados. Si no es viable, revisar el alcance.

Adecuaciones de ejecución identificadas: `scale_run._torch` materializa flujos completos y guarda solo `model.pt` final. No conecta `TrainConfig.comparison_flops`, aunque `lm.train` ya admite evaluación a ese presupuesto. Antes del principal medir RAM/VRAM y, si hace falta, preparar lectura/codificación por bloques manteniendo flujo y bytes, conectar el presupuesto de cómputo y guardar el estado requerido para su auditoría/evaluación. `scale_audit.audit` compara BPE/información con tres semillas y supuestos del piloto: adaptar cobertura y controles a la matriz nueva. Estas adecuaciones se verifican con ejemplos pequeños en notebooks y no implican modificar resultados ni firmas históricas. No confundir reutilización del circuito con soporte completo ya implementado.

C — Pertinencia de la extensión. Revisar antecedentes y especificaciones. Medir en BPE/información existentes uso residual, piezas poco/nunca usadas, componentes intermedios y concentración entre grupos. Comparar intrínsecamente con `dispersion` si las entradas coinciden, sin renombrarla SA-BPE. Relacionar descriptivamente con pérdidas en bytes, sin confundir rareza con un embedding probado como poco entrenado ni asociación con causalidad. No seleccionar vocabularios por su BPB favorable. Cierre: una decisión fundamentada de implementar/descartar, una intervención verificable y un presupuesto de piloto. Si se descarta, A/B y la comparación original siguen adelante.

Alcance inicial de C: seis tokenizadores existentes (BPE/información/dispersión × 16K/32K), mismo prefijo de train usado en su construcción y desarrollo identificado. No hay nueva búsqueda de parámetros ni entrenamiento neuronal.

#### 4. Hito 2: comparación principal y piloto de la extensión

Prioridad principal — ocho modelos grandes según el survey. BPE e información con tres semillas cada uno. BPE-A y dispersión con una cada uno, exploratorios. Mantener textos, exposición a bytes, arquitectura, tamaño de vocabulario, inicialización controlada, pretokenización y codificación comunes dentro de este método. ByteSpan se completa como comparador del piloto de tokenizadores, no se agrega automáticamente al entrenamiento principal. Definir checkpoints del presupuesto fijo y al alcanzar los FLOPs de BPE antes de entrenar. No elegir el mejor retrospectivamente. Auditar cobertura de bytes, firmas, pérdidas y costos como en 18/20. Cierre: matriz completa o interrupción documentada y T1–T5 de desarrollo reconstruidas. El resultado nulo se informa y no dispara otra grilla automática.

Prioridad secundaria — extensión acotada. Si C justifica avanzar, implementar referencia pequeña y versión eficiente en `src/`, con comprobaciones explicadas en notebooks: reversibilidad, determinismo, cobertura UTF-8, ahorro sin superposición, reactivación/descomposición y recuperación de componentes. No crear suite separada de tests ni modificar silenciosamente protocolos históricos firmados. Presupuestar primero tokenizadores de 16K piezas activas, con entradas compartidas y costos separados de nodos internos.

Si el piloto intrínseco y los recursos permiten pasar a modelos pequeños, la matriz de análisis es BPE, información/CV, Scaffold, SA adaptado y Scaffold+SA × tres semillas = quince modelos. BPE/Scaffold/SA/combinación forman la ablación de dos factores. Información conecta la extensión con la propuesta original y no es un tercer componente. Quince es el total de modelos analizados: reutilizar los existentes solo tras verificar identidad completa de datos, tokenizador, inicialización, entrenamiento y evaluación. Presupuestar los faltantes. Mantener bytes, arquitectura y vocabulario activo comparables y registrar cómputo. Cerrar estadístico, intervalos, categorías, ejemplos y fallos antes de ejecutar. Cierre: una matriz auditada y una decisión de escala, con efectos favorables/desfavorables. No reservar la conclusión solo para un promedio ganador ni añadir variantes sin una pregunta nueva. Este piloto no tiene prioridad sobre los ocho principales.

#### 5. Especificación y antecedentes de Scaffold + SA

Scaffold-BPE (AAAI 2025): usa tokens intermedios marcados durante la construcción y descompone los que sobreviven al codificar. El presupuesto final cuenta piezas activas. Sus autores reportan mejoras neuronales y ya evalúan Scaffold+BPE-Dropout. Fuentes: [artículo con algoritmos](https://arxiv.org/html/2404.17808v3), [publicación AAAI](https://ojs.aaai.org/index.php/AAAI/article/download/34633/36788), [repositorio consultado](https://github.com/Aaron-LHR/Scaffold-BPE), cuyo README aún anuncia futura publicación del código. No asumir una implementación oficial utilizable.

SA-BPE (ACL 2026): regulariza selección por cobertura de repositorios/lenguajes y reporta menos tokens poco entrenados en código. No demuestra mejora de BPB en Dolma. Fuentes: [publicación](https://aclanthology.org/2026.acl-long.1812/), [artículo completo](https://arxiv.org/html/2604.14053v1), [código oficial](https://github.com/pchizhov/sa-bpe) y [puntuaciones](https://raw.githubusercontent.com/pchizhov/sa-bpe/main/sabpe/scoring.py). El artículo propone extensión a lenguaje natural y combinación con PickyBPE. También estudia poda posterior. Son antecedentes cercanos, no una combinación genérica sin precedente.

Hipótesis propia: diversidad de fuentes evita algunas piezas específicas, mientras Scaffold recupera espacio de intermediarios incluso de palabras comunes. Pueden ser complementarios, redundantes o perjudiciales. Se mide contra ambos componentes y contra información/BPE. Mejorar BPE no basta para demostrar utilidad de combinar y mejorar ambos componentes no prueba superaditividad sin un estadístico/escala de interacción definidos.

Adaptación de protocolo: usar grupos de host/copia en lugar de repositorios, comprobando diversidad efectiva. Una variante monolingüe publicada que sirve de punto de partida es `f(par) × log(1 + G(par))`. No incluir factor de lenguajes de programación ni agregar α como tercer componente. La dispersión del proyecto minimiza DP dentro de un filtro de ahorro y no equivale a esa fórmula. Separar frecuencia residual cruda del score de selección: una posible extensión conserva el umbral de Scaffold con la máxima frecuencia cruda vigente, en una estructura separada de la cola ponderada. Debe recuperar Scaffold al apagar SA. Esa equivalencia no está verificada aún. Definir IDs internos, piezas base protegidas, reactivación, desempates y casos de autorrepetición.

Cambio de alcance explícito: Scaffold modifica la codificación/conjunto activo, algo que `SurveyBPE` no soporta agregando solo otra función de selección. La extensión debe registrar esa diferencia y su codificador compartido/política de descomposición como factor controlado antes de implementar. No afirmar que conserva la codificación estándar ni modificar por ello el método principal del survey. Conservar `gpt2` y los bytes entre brazos comparables.

Registro de búsqueda del 12 de noviembre: artículos primarios, discusión/apéndices y repositorios. Consultas incluyeron `"Scaffold-BPE" "SA-BPE"`, `"Scaffold-BPE" "source-attributed"`, `"Scaffold-BPE" "source attribution"`, `"Scaffold-BPE" "dispersion"`, `"Scaffold-BPE" "SuperBPE"` y `"SA-BPE" "PickyBPE"`. No se encontró una evaluación específica Scaffold+SA en lenguaje natural. No es prueba de ausencia ni revisión exhaustiva de citas/implementaciones. La contribución plausible sería evidencia de complementariedad/transferencia controlada, no haber inventado combinar regularización y poda. SuperBPE+Scaffold quedó secundario porque amplía además fronteras de pretokenización. No se verificó su novedad. No se entrenó ninguna combinación.

#### 6. Hito 3: decidir integración antes del test y evaluar

Mientras el survey siga vigente, conservar un único contraste confirmatorio principal información/BPE. Antes de abrir test fijar métodos, checkpoints, semillas, estadístico/esquema de intervalos, categorías, capacidades y márgenes. La sección 03 advierte subcobertura con pocas semillas: el esquema exploratorio no se convierte automáticamente en una garantía confirmatoria. Las categorías actuales no equivalen a entidades/idioma. H4 completa necesita detectores validados. Conservar los márgenes del survey: tokens/byte <1,03, BLiMP >−2 puntos y reversión >−3 puntos, con la inferencia acordada antes del test. La comparación a igual bytes tampoco reemplaza la de igual cómputo.

La combinación solo escala con propiedades correctas, aporte interpretable y recursos adicionales acordados, no por una media favorable. Tres semillas de Scaffold, SA y combinación suman nueve modelos grandes adicionales a los ocho principales. Compartir BPE/información solo bajo identidad de protocolo. Es opcional y no está presupuestado. Menos semillas exige declarar su limitación exploratoria. Cerrar antes del test si participa como análisis secundario fijado o queda como estudio de desarrollo. Una validación futura posterior requiere grupos nuevos, no reabrir el test para elegir variantes.

Agrupar relacionados antes del split y registrar exposición. Las reservas históricas abiertas no recuperan independencia. Si el presupuesto no permite la extensión grande, se conserva principal+piloto secundario. Si no permite el principal, acordar reducción explícita del alcance, sin presentar modelos pequeños como cumplimiento de ~100M. Ningún resultado nulo obliga a expandir la grilla.

#### 7. Tablas, escritura, responsabilidades y cierre

- T1: compresión, CV, uso del vocabulario, fuentes, margen de elección, error de aproximación y costos. Distinguir métricas por tipos/ocurrencia. El error de OPUS no se traslada numéricamente a Dolma.
- T2: BPB y CV de pérdida del principal y controles. Extensión en panel separado con condiciones comparables. Distinguir razón de totales de media de razones e intervalos de políticas de contexto diferentes.
- T3: categorías con soporte, contribuciones que reconstruyen ΔBPB y heterogeneidad documental. Ejemplos deterministas favorables/desfavorables/neutros.
- T4: asociaciones descriptivas entre mecanismos y resultado, sin mezclar escalas/corpus/presupuestos como réplicas ni afirmar causalidad.
- T5: exposición separada, costos de señal/tokenizador/búsqueda/modelo, FLOPs aproximados, tiempos medidos y capacidades realmente evaluadas.

La ingesta integrada existente es `configs/pipeline_dolma_categories_v1.json`. `scripts/run_pipeline.py` tiene etapas de resultados y entrenamiento separadas. La configuración principal nueva y su comando se documentarán cuando haya datos/valores reales. No presentar `scale_v1.json`, con supuestos y rutas incompletas, como principal listo para ejecutar. Reutilizar código y circuito, no asumir compatibilidad automática de artefactos.

Reparto propuesto, sin nombres/fechas asignados: A evidencia/contexto/tablas. B datos/calibración/escala principal. C literatura/especificación/piloto secundario. Escribir desde ahora método y evidencia existente y completar resultados al cerrar hitos. El primer entregable conjunto es un protocolo principal viable y una decisión documentada sobre la extensión, no otra grilla exploratoria abierta.

Embeddings y aplicación permanecen como líneas posteriores con pregunta y presupuesto propios. Ya hay control de inicialización por pieza. En el modelo entrada y salida comparten pesos. No comparar coordenadas de espacios entrenados por separado como si estuvieran alineados, ni atribuir utilidad predictiva a un visor. No bloquean los hitos anteriores.

## Evaluación final del régimen principal (notebook 07, sección 06)

Registramos una única apertura el 1/12/2026 a las 01:02 UTC, a nombre de María Saráchaga y con autorización de Estanislao. El alcance previo figura en `configs/final_evaluation_v1.json` y en la issue #18. Verificamos los 14 checkpoints contra la auditoría de desarrollo y persistimos el recibo y el consumo antes de calcular pérdidas.

Las pasadas de pérdidas, BLiMP y reversión corrieron en `labo-s004-05` (RTX 4090). Los comandos de entrada son `scripts/evaluate_final_bpb.py`, `scripts/evaluate_final_capabilities.py` y `scripts/evaluate_final_information.py`. La sección 06 lee los agregados versionados en `docs/datos/final_evaluation_v1_*.json`. Los SHA coinciden con los del laboratorio y las pérdidas por token quedan fuera de Git. El [registro de la ejecución en #18](https://github.com/estanislaomolina/information-guided-bpe/issues/18#issuecomment-7299462512) y el [respaldo verificado en Drive](https://github.com/estanislaomolina/information-guided-bpe/issues/18#issuecomment-7299836524) documentan la reconstrucción.
