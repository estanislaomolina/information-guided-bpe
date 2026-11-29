# Protocolo congelado de la comparación principal

Versión operativa del 21 de noviembre de 2026, adoptada bajo el encargo explícito de Estanislao de resolver las decisiones pendientes. Completa #15 con las evidencias de #12/#13/#30/#31 y los procedimientos de #33/#34/#35. Distingue el diseño del survey de estas decisiones operativas. **No se iniciaron las ocho corridas ni se abrió predictivamente el test.**

## Alcance y entradas fijadas

Se mantiene el contraste principal único información/BPE del survey: Transformers de unos 100M, vocabulario 32K, misma pretokenización GPT-2, codificación común BPE y mismos textos. La matriz consta de BPE/información con semillas 0/1/2 y BPE-A/dispersión con semilla 0: ocho modelos, sin diagonal adicional. ByteSpan es un comparador intrínseco separado porque cambia la codificación; Scaffold+SA está fuera de este encargo. La aplicación se pospone según #41.

La configuración ejecutable es `configs/scale_main_v1.json`; la evaluación está fijada en `configs/evaluation_main_v1.json`. `docs/datos/main_protocol_lock_v1.json` identifica por SHA la configuración, las dependencias científicas efectivas, los protocolos de capacidades y las entradas. Cambiar una identidad exige una enmienda explícita antes de continuar; una sesión incompatible falla antes de consultar CUDA, sin archivar ni sustituir silenciosamente estados anteriores.

El corpus principal es `data/dolma_scale_main_v1`: train contiene 7.773.977.386 bytes, 2.675.983 documentos y 1.182.504 grupos, con signal_dev/model_dev separados de aproximadamente 64 MiB cada uno. Manifiesto y auditoría en `docs/datos/dolma_scale_main_v1_manifest.json` y notebook 25. Se conserva una época completa, sin repetir bytes para igualar tokens ni extender controles para alcanzar un corte. El dimensionamiento de 20 tokens por parámetro no embebido fue una heurística de planificación, no prueba de suficiencia estadística.

Los tokenizadores finales de #30 se encuentran en `outputs/tokenizers_main_selection_v1/final`. Selección solo con train/desarrollo: orden de señal 5 y α=0,8, con 33.553.352 bytes train y 4.193.602 bytes signal_dev; evidencia por hashes en `docs/datos/tokenizers_main_v1_results.json`. No se atribuye confirmación independiente de H1 a ese signal_dev. BPE-A y dispersión conservan sus reglas predefinidas, sin seleccionar por pérdidas del modelo.

La cohorte de evaluación externa aceptada por #31 es `data/dolma_final_accepted_v1/final_test.jsonl`: 60.762 documentos, 111.662.507 bytes y 30.939 grupos, procedentes de pes2o, StackExchange y MegaWika. Se excluyó Wikipedia por host histórico compartido. Se cruzaron train/desarrollos principales y seis particiones Dolma históricas antes de excluir componentes completos. La verificación posterior detectó cero coincidencias exactas/aproximadas/host. Son prefijos acotados, no fuentes representativas: MinHash puede omitir recortes/paráfrasis y algunos análisis por fuente tienen pocos hosts. El manifiesto versionado es `docs/datos/dolma_final_accepted_v1_manifest.json`.

## Arquitectura, optimización e identidad de comparación

Se usa `xl`: 12 capas, 12 cabezas, ancho 768, contexto 512, 110.532.864 parámetros totales y 84.973.056 no embebidos. Vocabulario 32.768 piezas y BOS común en el modelo. Inicialización por piezas con la misma semilla de modelo; no se aprende el tokenizador durante preentrenamiento. FP32, batch 8, tasa 0,0003, calentamiento 2 %, AdamW β=(0,9;0,95), weight decay 0,1 y recorte de gradiente 1, conforme a las implementaciones fijadas de lm/scale_run. Dos evaluaciones programadas de model_dev informan resultados; no eligen hiperparámetros ni el checkpoint ganador. No hay búsqueda nueva de arquitectura, semillas o tasa.

La exposición se cuenta en bytes de texto una vez, separando BOS, padding, tokens útiles y posiciones computadas. El contexto primario usa ventanas consecutivas de 512 objetivos tokenizados; el piloto xs utilizó 128, por lo que no se mezclan sus filas como si pertenecieran al mismo régimen. La sensibilidad predeclarada usa rangos de contexto de 128/256 bytes y hasta 64 documentos model_dev seleccionados por hash, con `survey.context_eval`; es diagnóstico separado. Antes de su ejecución se debe registrar el hash de la selección común y las exclusiones por fronteras de token. No se eligen ejemplos según su BPB.

## Igual exposición y cómputo

Se adopta `bpe_checkpoint_v1`: se conserva el modelo final a igual exposición y el primer checkpoint de cada variante que alcanza los FLOPs analíticos finales de BPE sobre los mismos documentos, calculados antes de entrenar. No se escoge por pérdida. Se cuentan posiciones con padding/BOS según la fórmula ya verificada del runner, no horas de reloj ni operaciones reales del dispositivo. Las dos comparaciones se reportan separadamente.

Los flujos completos se prepararon en CPU y se verificaron por SHA, límites de IDs, suma de longitudes y documentos (notebook 21 §15). BPE contiene 1.730.734.523 tokens con BOS, información 1.731.197.794, BPE-A 1.730.725.028 y dispersión 1.730.612.621. Las diferencias relativas de FLOPs finales frente a BPE son +0,0267724 %, −0,0005325 % y −0,0070407 %. Bajo la autorización del 21/11 se adopta **max_relative_gap=0,01** como guarda de diseño: el mayor desvío observado es unas 37 veces menor. Esta tolerancia no proviene del margen de 3 % de tokens del survey y no permite llamar idénticos a los cómputos; el exceso real de cada corte se informa por separado.

BPE e información alcanzan el objetivo; BPE-A/dispersión terminan la época ligeramente antes y deben figurar como **no alcanzado**, sin extrapolación ni épocas extra. El corte de información tiene resolución de un batch, no de 1 %: registrar posiciones, FLOPs y desvío efectivo del primer cruce. Los cuatro flujos compactos (~13,85 GB) se reutilizan desde `outputs/main_streams_v1/_streams`, compartidos entre semillas. Los pesos principales todavía no existen.

## Inferencia y criterios del survey

El estimando primario es la razón de bits totales información/BPE sobre los mismos bytes, agrupando por los componentes de host/copias y emparejando semillas 0/1/2. No es la media de razones por documento. Se reporta bootstrap cruzado de semillas/grupos con 10.000 réplicas, 95 %, y el intervalo conservador como unión de su percentil y el IC t de los contrastes entre semillas; mejora solo si el límite superior conservador es estrictamente menor que 1. Es una precisión operativa más conservadora que el bootstrap literal del survey, motivada por la cobertura insuficiente observada con tres semillas en notebook 17. No se aumenta el número de semillas según el resultado. Un IC que incluye 1 es inconcluso, no prueba de equivalencia. Los controles de una semilla son descriptivos.

Se conserva el margen estricto de tokens/byte información/BPE <1,03 sobre textos comunes. Para capacidades se usan diferencias de exactitud pareadas, agrupadas por paradigma/familia, con unión bootstrap/IC t y límites inferiores estrictamente mayores que −2 pp (BLiMP) y −3 pp (reversión). Tres semillas ofrecen poca resolución: puede no certificarse no inferioridad aunque las medias sean similares. No se sustituye por un intervalo más permisivo después de medir.

H1 es CV de información con señal común de evaluación independiente de la selección; H2 es CV de pérdida observada por token del modelo. Se reportan por separado, con BPB y tokens/byte. La distribución diferente de tokens no autoriza interpretar automáticamente CV menor como mejor compresión. T1–T5 conservan identidad de corpus, split, régimen, semilla, política, costos y estado de completitud; los faltantes nunca se transforman en ceros. Los escenarios de interpretación previos a entrenar están en el plan §8, preparados por Sofía (#27/#28).

## Capacidades, ByteSpan y H4

BLiMP está fijado en `configs/blimp_eval_v1.json`: commit oficial 3e56b06, CC-BY 4.0, 67.000 pares y 67 paradigmas con hashes. Puntaje primario: suma de log2 de probabilidad de oración, BOS sin EOS y sin normalización por longitud. Empates 0,5; se preservan siete pares idénticos oficiales y se fuerza igualdad numérica de su puntuación. Azar por elección aleatoria =0,5; el control por número de tokens es un prior de longitud distinto. Máscaras comunes para exceso de contexto; la comprobación de tokenización dio máximo 32 tokens y cero exclusiones en ambos tokenizadores finales. Se verificó el evaluador con probabilidades conocidas y seis checkpoints xs sobre pares sintéticos. **No se puntuó BLiMP oficial con modelos.** Resultados y comandos: notebook 27 §10 y docs/datos/blimp_*.

Reversión se congela en `configs/reversal_eval_v2.json`: 1.000/100/200 familias disjuntas por s/reverso(s), alfabeto abcd, largos lógicos 3–6, caracteres separados por un espacio ASCII, unidad codepoint y salida literal invertida. Ajuste idéntico de 300 actualizaciones, batch 16, tasa 0,001, warmup 0,1 y weight decay 0, semillas pareadas 0/1/2, objetivo solo respuesta y decodificación greedy hasta nueva línea. Misma exposición de ejemplos, no idéntico cómputo entre tokenizadores. Cada semilla BPE debe superar Wilson inferior > max(azar analítico, Wilson superior del control permutado)+1 pp en desarrollo antes de interpretar no inferioridad.

El piloto V1 sin espacios falló (BPE 0/2/0 %), se conserva y contabiliza. V2 fue una única revisión anunciada antes de medir y sin mirar test: BPE 100/92/100 %, controles 0 %; información 84/100/96 %. Su IC de desarrollo no demuestra no inferioridad. El resultado valida el procedimiento en una tarea limitada; no reversión general. Los 200 ejemplos test siguen sin puntuar. Largos 7–12 y Unicode son exploratorios predeclarados. No se extienden automáticamente pasos ni se cambian semillas si falla el aprendizaje. Costos CPU V1/V2: 162,831/274,650 s. Notebook 27 §10 conserva todas las observaciones y límites.

ByteSpan #35 se completó a 16K/32K con exposición y señal de #30, determinismo y reversibilidad de los 1.421 documentos; notebook 32 §8. T1 descriptiva: razón tokens frente a BPE 1,271606/1,313921 y CV 0,613813/0,621022. El adaptador aproximado declarado no reproduce un Transformer de bytes; no agrega modelos neuronales principales ni evidencia H1 independiente.

**H4 todavía requiere #32 antes de evaluar esas categorías:** fijar versiones/licencias de NER/LID, frecuencias de entidad medidas solo en train, umbrales, offsets UTF-8, prioridades de solapamiento y calidad/error/abstención sobre anotaciones independientes de desarrollo. Los adaptadores existentes no son validación de detectores reales. Rareza de tipo y script extranjero no se presentarán como entidad/idioma. La suma de bits por categorías debe conservarse; repartir pérdida proporcionalmente por bytes es atribución, no sorpresa observada por byte. Esta dependencia concreta no obliga a rediseñar o bloquear el preentrenamiento #17, pero sí su análisis final H4 en #18.

## Operación, recursos y fallos

Disponibilidad confirmada por Estanislao: una GPU por persona, todo el día salvo mantenimiento. Se usa un worker por defecto; reparto estable opcional 3/3/2 con tres workers solo tras inventariar los otros hosts. No se presume que sean idénticos. La calibración corta real en labo-s004-06 (RTX4090) usó FP32/batch8/contexto512 y tokenizadores finales: 600 pasos por regla, 100 calentamiento/500 medidos, aproximadamente 44.711/44.364 posiciones/s, pico asignado 5,542 GiB, estado completo ~1,235 GiB. No son velocidades sostenidas ni una promesa de horas totales. Los ~89,54 h-GPU históricos eran una proyección, no un presupuesto aprobado. No se impone techo total obligatorio: el equipo revisa consumo real por sesión.

Se adoptan sesiones de 3.600 s y checkpoint periódico cada 300 s, más guardado cooperativo SIGINT/SIGTERM en frontera de batch. El límite por sesión organiza pausas/reanudación, no cancela una época. Un corte abrupto puede perder trabajo desde el último checkpoint; se registra ese gasto. El estado conserva modelo, optimizador, RNG, paso, acumulados y el corte de cómputo. Cada reanudación exige exactamente la misma identidad. Los estados completos contienen optimizador y pueden ser mayores que los pesos.

Antes de iniciar se verifica entorno calibrado (Python3.12.3, torch2.5.1+cu124, NumPy1.26.4), hashes y al menos 64 GiB libres. Este mínimo es una guarda operativa, no cuota otorgada. El inventario previo observó 525 GiB de scratch libres, sin certificar cuota ni persistencia administrativa. Después de cada sesión detenida se transfieren estados/resultados a la máquina local **fuera del scratch remoto** y se verifican con `scripts/backup_scale_checkpoints.py`, dos generaciones. No se reanuda una nueva sesión sin confirmar el respaldo. El guardado periódico remoto no sustituye ese respaldo. Los estados de calibración aún están en /scratch/emolinaabeniacar/work/information-guided-bpe-preflight-20261120/outputs/calibration_final_v1 y su ubicación ya está registrada en notebook 21; no se afirma haberlos descargado.

El runner aborta ante ocupación ajena; no mata otros procesos. NaN/OOM/incompatibilidad detienen el trabajo para documentar causa y enmienda, sin cambiar silenciosamente tasa/batch ni reemplazar semilla. Se reportan todos los intentos, trabajo perdido, preparación, entrenamiento, evaluación, traslado y respaldo separadamente. Un conjunto incompleto de semillas produce comparación incompleta; no se escoge el subconjunto favorable. El checkpoint final y el primer cruce están fijados por exposición/cómputo, no por mejor desarrollo.

## Comandos y apertura final

Plan local sin CUDA ni entrenamiento:

```bash
python scripts/run_udesa_scale.py --config configs/scale_main_v1.json --grid main,controls --workers 1 --worker-index 0 --limit 8 --plan
```

Comando **para el futuro encargo de #17**, después de desplegar el checkout congelado, corpus, tokenizadores y flujos y verificar su identidad en el host; no ejecutado en esta tarea:

```bash
python scripts/run_udesa_scale.py --config configs/scale_main_v1.json --grid main,controls --workers 1 --worker-index 0 --limit 8 --execute-main-session
```

Repetir conserva estados y avanza sobre las celdas asignadas; `--stop-at` permite indicar mantenimiento con zona horaria. No se inició SSH ni GPU en este cierre. El código/prefijos de calibración remotos no equivalen a tener ya desplegado el corpus completo: esa transferencia y su comprobación forman parte de #17.

Ejemplo de respaldo sobre estados ya transferidos y detenidos:

```bash
python scripts/backup_scale_checkpoints.py --source outputs/lab_checkpoint_staging_v1/worker_0 --destination outputs/checkpoint_backups_v1/worker_0 --config configs/scale_main_v1.json --retain-generations 2
```

La apertura limitada de #31 se registra como `opened/integrity_audit` en `configs/main_reserve_ledger_v1.json`, junto con el ledger histórico `configs/partition_ledger.json`. No se vuelve a sellar exposición histórica ni se llama «texto nunca leído» a la cohorte auditada. #18 debe cargar y combinar ambos ledgers, validar los grupos externos por hash, registrar `consume()` **antes** de calcular cualquier pérdida predictiva y guardar el estado irreversible. No se ajustan tokenizadores, hiperparámetros, categorías ni escenarios tras abrir test. La evaluación final requiere checkpoints completos #17 y las preparaciones específicas aplicables, incluida validación H4 #32 y contratos de resultados #36. Cerrar #15 significa fijar el protocolo y dependencias, no ejecutar ni concluir esos experimentos.
