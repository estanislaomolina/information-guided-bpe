# Tokenización guiada por información

Proyecto de investigación sobre cómo la selección de fusiones de BPE afecta la calidad predictiva y la eficiencia de modelos de lenguaje. La referencia vigente es el [survey en formato ACL](docs/propuesta/Survey_NLP_formato_ACL.pdf).

La etapa actual usa modelos chicos, inglés/español y dos dominios: libros y noticias. Los resultados documentados son mixtos y exploratorios; todavía no constituyen la evaluación confirmatoria del survey. Se completó también un piloto Dolma v1.7 en inglés con 42 modelos pequeños en GPU. Modelos de unos 100M de parámetros, ByteSpan, BLiMP, reversión de cadenas y evaluación confirmatoria siguen pendientes.

El [plan de trabajo del equipo](docs/plan-trabajo-equipo.md) organiza una continuación única de los notebooks originales 01–20: cerrar medición y preparar datos/cómputo para BPE/información a mayor escala, con Scaffold-BPE + SA-BPE como extensión secundaria acotada. Define entregables, responsables por asignar y decisiones antes de entrenar o abrir test. El detalle técnico, los antecedentes y los límites de la propuesta están en el plan integrado de [ACLARACIONES_ALUMNOS.md](ACLARACIONES_ALUMNOS.md).

La [propuesta de protocolo de la comparación principal](docs/protocolo-escala-principal.md) (#15) concreta matriz, inferencia, igual cómputo y capacidades, e identifica las decisiones que faltan; el [borrador del paper](docs/borrador-paper.md) (#40) integra método, evidencia existente y límites, con los resultados pendientes marcados.

La [versión PDF del plan](docs/plan-trabajo-equipo.pdf) está disponible para descargar y compartir; regenerarla desde la versión editable cuando cambie su contenido.

El seguimiento está en la [issue de coordinación #10](https://github.com/estanislaomolina/information-guided-bpe/issues/10). `AGENTS.md`, importado por `CLAUDE.md`, establece qué leer y cómo actualizar las issues con evidencia y próximos pasos; la plantilla del repositorio estructura las tareas nuevas.

## Recorrido del proyecto

Los notebooks contienen las explicaciones, las decisiones operativas, las comprobaciones esenciales y el análisis. Los algoritmos reutilizables están en `src/information_guided_bpe/`.

Desde el 29 de noviembre de 2026 hay diez notebooks, uno por etapa del trabajo. Cada uno reúne, sin reejecutarlos, varios notebooks anteriores como secciones, numeradas de nuevo dentro del notebook (01, 02, 03…), con sus salidas y observaciones. Cuando un documento, una issue, un commit o el texto de una sección cita «notebook 18», usa la numeración anterior: la tabla de correspondencia de abajo indica en qué notebook y sección está ahora. Las versiones anteriores están en la etiqueta `notebooks-originales-2026-11-29`.

| Notebook | Qué contiene | Secciones |
| --- | --- | --- |
| [01 · Tokenizadores: BPE y BPE-A](notebooks/01_tokenizadores.ipynb) | BPE y BPE-A paso a paso: frecuencia frente a ahorro efectivo, reversibilidad y desempates | 01–03 |
| [02 · Experimentos OPUS](notebooks/02_experimentos_opus.ipynb) | Modelos chicos con libros y noticias en inglés y español: información frente a BPE, controles, réplicas, reserva y diagnóstico de fusiones (H1/H3 exploratorias) | 01–08 |
| [03 · Medición y diagnóstico](notebooks/03_medicion_y_diagnostico.ipynb) | Pérdida por token, pipeline tidy, intervalo conservador y diferencias por categorías sobre esos modelos | 01–04 |
| [04 · Tokenizadores a escala](notebooks/04_tokenizadores_a_escala.ipynb) | Motor incremental hasta 16K/32K, pretokenización `gpt2` y controles de dispersión y cohesión | 01–03 |
| [05 · Piloto Dolma](notebooks/05_piloto_dolma.ipynb) | 42 modelos chicos: escala, dónde cambia la pérdida (H4 parcial), contexto comparable y embeddings de las piezas exclusivas | 01–04 |
| [06 · Datos Dolma](notebooks/06_datos_dolma.ipynb) | Preparación reproducible de Dolma y corpus del régimen principal | 01–02 |
| [07 · Régimen principal](notebooks/07_regimen_principal.ipynb) | Runner, igual cómputo, tokenizadores finales, protocolo congelado de los ocho modelos y tablas T1–T5 | 01–05 |
| [08 · Capacidades y H4](notebooks/08_capacidades_y_h4.ipynb) | BLiMP, reversión de cadenas, detectores de H4, H2 y cohorte de evaluación final | 01–02 |
| [09 · Varios idiomas](notebooks/09_extension_multilingue.ipynb) | Extensión secundaria en ocho idiomas | 01–02 |
| [10 · Otras construcciones de vocabulario](notebooks/10_extensiones_vocabulario.ipynb) | ByteSpan como comparador y la extensión Scaffold+SA | 01–02 |

Lo que falta hacer, y lo que ya se resolvió de cada pendiente anterior, está en [PENDIENTES.md](PENDIENTES.md). Los comandos de reconstrucción, rutas locales, máquinas y demás notas internas del equipo que no van en la entrega están en [ACLARACIONES_ALUMNOS.md](ACLARACIONES_ALUMNOS.md).

Los notebooks siguen el orden en que se hizo la investigación, así que se leen del 01 al 10: cada uno usa solo resultados de los anteriores.

**Correspondencia de los números anteriores.** El 42 se llamaba 26 hasta el 28/11/2026.

| Notebook anterior | Dónde está ahora |
| --- | --- |
| 01 · `01_bpe_paso_a_paso` | [01_tokenizadores](notebooks/01_tokenizadores.ipynb), sección 01 |
| 02 · `02_bpe_a_paso_a_paso` | [01_tokenizadores](notebooks/01_tokenizadores.ipynb), sección 02 |
| 03 · `03_comparacion_bpe_bpe_a` | [01_tokenizadores](notebooks/01_tokenizadores.ipynb), sección 03 |
| 04 · `04_bpe_modelo_chico` | [02_experimentos_opus](notebooks/02_experimentos_opus.ipynb), sección 01 |
| 05 · `05_baseline_bilingue` | [02_experimentos_opus](notebooks/02_experimentos_opus.ipynb), sección 02 |
| 06 · `06_comparacion_informacion_bilingue` | [02_experimentos_opus](notebooks/02_experimentos_opus.ipynb), sección 03 |
| 07 · `07_desarrollo_y_reserva` | [02_experimentos_opus](notebooks/02_experimentos_opus.ipynb), sección 04 |
| 08 · `08_control_inicializacion_y_replicas` | [02_experimentos_opus](notebooks/02_experimentos_opus.ipynb), sección 05 |
| 09 · `09_diagnostico_fusiones_y_tipos` | [02_experimentos_opus](notebooks/02_experimentos_opus.ipynb), sección 06 |
| 10 · `10_cohesion_predictiva_piloto` | [02_experimentos_opus](notebooks/02_experimentos_opus.ipynb), sección 07 |
| 11 · `11_estabilidad_semillas_y_grupos` | [02_experimentos_opus](notebooks/02_experimentos_opus.ipynb), sección 08 |
| 12 · `12_motor_incremental_16k_32k` | [04_tokenizadores_a_escala](notebooks/04_tokenizadores_a_escala.ipynb), sección 01 |
| 13 · `13_pretokenizacion` | [04_tokenizadores_a_escala](notebooks/04_tokenizadores_a_escala.ipynb), sección 02 |
| 14 · `14_perdida_por_token` | [03_medicion_y_diagnostico](notebooks/03_medicion_y_diagnostico.ipynb), sección 01 |
| 15 · `15_dispersion_y_cohesion_incremental` | [04_tokenizadores_a_escala](notebooks/04_tokenizadores_a_escala.ipynb), sección 03 |
| 16 · `16_pipeline_tidy_y_registro` | [03_medicion_y_diagnostico](notebooks/03_medicion_y_diagnostico.ipynb), sección 02 |
| 17 · `17_bootstrap_intervalos_y_calibracion` | [03_medicion_y_diagnostico](notebooks/03_medicion_y_diagnostico.ipynb), sección 03 |
| 18 · `18_barrido_de_escala` | [05_piloto_dolma](notebooks/05_piloto_dolma.ipynb), sección 01 |
| 19 · `19_categorias_documentos_y_controles` | [03_medicion_y_diagnostico](notebooks/03_medicion_y_diagnostico.ipynb), sección 04 |
| 20 · `20_dolma_categorias_y_documentos` | [05_piloto_dolma](notebooks/05_piloto_dolma.ipynb), sección 02 |
| 21 · `21_runner_escala_memoria_y_reanudacion` | [07_regimen_principal](notebooks/07_regimen_principal.ipynb), secciones 01 (apartados 1–12) y 04 (apartados 13–16) |
| 22 · `22_contexto_comparable_bytes` | [05_piloto_dolma](notebooks/05_piloto_dolma.ipynb), sección 03 |
| 23 · `23_comparacion_igual_computo` | [07_regimen_principal](notebooks/07_regimen_principal.ipynb), sección 02 |
| 24 · `24_preparacion_dolma_sqlite` | [06_datos_dolma](notebooks/06_datos_dolma.ipynb), sección 01 |
| 25 · `25_corpus_principal_dolma` | [06_datos_dolma](notebooks/06_datos_dolma.ipynb), sección 02 |
| 26 · `26_detectores_h4_y_h2` | [08_capacidades_y_h4](notebooks/08_capacidades_y_h4.ipynb), sección 01 |
| 27 · `27_capacidades_y_cruce_de_reservas` | [08_capacidades_y_h4](notebooks/08_capacidades_y_h4.ipynb), sección 02 |
| 27 · `27_tokenizadores_regimen_principal` | [07_regimen_principal](notebooks/07_regimen_principal.ipynb), sección 03 |
| 32 · `32_bytespan_piloto` | [10_extensiones_vocabulario](notebooks/10_extensiones_vocabulario.ipynb), sección 01 |
| 33 · `33_tablas_principal_y_h2` | [07_regimen_principal](notebooks/07_regimen_principal.ipynb), sección 05 |
| 34 · `34_protocolo_multilingue` | [09_extension_multilingue](notebooks/09_extension_multilingue.ipynb), sección 01 |
| 35 · `35_resultados_multilingue` | [09_extension_multilingue](notebooks/09_extension_multilingue.ipynb), sección 02 |
| 37 · `37_diagnostico_scaffold_sa` | [10_extensiones_vocabulario](notebooks/10_extensiones_vocabulario.ipynb), sección 02 |
| 42 · `42_intervencion_embeddings` | [05_piloto_dolma](notebooks/05_piloto_dolma.ipynb), sección 04 |

**Cómo ejecutar.** Cada sección empieza con su propia celda de configuración y se ejecuta sola. No conviene ejecutar un notebook entero: muchas secciones necesitan artefactos locales fuera de Git y, sin ellos, reemplazan salidas válidas por avisos de «no ejecutado». Un trabajo nuevo se agrega como sección del notebook de su tema, no como un notebook aparte.

## Organización

| Carpeta | Contenido |
| --- | --- |
| `notebooks/` | Explicación, exploración, comprobaciones y resultados |
| `src/information_guided_bpe/` | Tokenizadores, señal de información, datos, modelo y análisis reutilizables |
| `configs/` | Parámetros reproducibles de cada etapa |
| `scripts/` | Entradas de consola para preparar, entrenar y analizar |
| `docs/propuesta/` | Propuesta vigente |
| `docs/bibliografia/` | Lecturas previas, sin resultados del proyecto |
| `docs/archivo/` | Antecedentes históricos; no definen requisitos actuales |
| `data/` | Corpus y particiones locales |
| `outputs/` | Modelos, métricas y artefactos locales |

## Entorno y ejecución

Python 3.10 o posterior. Desde la raíz:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Seleccionar `.venv` como kernel en VS Code o Jupyter y ejecutar, en orden, las celdas de la sección que se quiere reproducir. Reiniciar el kernel después de cambiar módulos. Para usar Jupyter en el navegador, instalar además JupyterLab o Notebook. Las secciones 01–03 y los tokenizadores usan solo la biblioteca estándar; entrenar requiere PyTorch.

Las configuraciones corresponden a estas etapas:

| Configuración | Ejecución con el Python del entorno |
| --- | --- |
| `baseline_books.json` | `.venv/bin/python scripts/run_baseline.py --config configs/baseline_books.json` |
| `comparison_books.json` | `.venv/bin/python scripts/run_baseline.py --config configs/comparison_books.json` |
| `comparison_globalvoices.json` | `.venv/bin/python scripts/run_baseline.py --config configs/comparison_globalvoices.json` |
| `iteration_v2.json` | `.venv/bin/python scripts/run_iteration.py --workers 2` |
| `replication_v3.json` | `.venv/bin/python scripts/run_replication.py --stage prepare` |

El baseline admite `--prepare-only`. La iteración v2 admite `--stage prepare` y `--stage development`; su análisis se ejecuta con `.venv/bin/python scripts/analyze_iteration.py`. La réplica v3 requiere los artefactos locales de v2; `--stage train` inicia entrenamiento y `--corpus GlobalVoices --language en` limita la condición. Sus parámetros ya elegidos se reutilizan sin abrir la reserva.

Antes de ejecutar entrenamientos, consultar el notebook de la etapa: documenta datos, exposición a bytes, cómputo, selección y condiciones de reanudación. Los resultados históricos de la sección 01 de `02_experimentos_opus` no reproducen exactamente la evaluación actual, que incluye el resto final.

Con los artefactos históricos locales, `python scripts/run_pipeline.py --stage all` ejecuta ingesta, registro de particiones, análisis y planificación según `configs/pipeline_v1.json`; no entrena. Escribe derivados en `outputs/` y `configs/partition_ledger.json`. La sección 02 de `03_medicion_y_diagnostico` verifica completitud y separa resultados reales de simulados. La sección 01 de ese notebook ejecuta el exportador de pérdidas por token con los checkpoints existentes y registra sus hashes y parámetros. Los datos y modelos no se distribuyen en Git: estos pasos requieren los artefactos identificados en cada notebook.

La prioridad operativa registrada el 9 de noviembre es completar evidencia reproducible y analizar dónde cambia el comportamiento, aun si no mejora el BPB global. La elección de corpus/pretokenización y el piloto de tokenizadores preceden al barrido neuronal. La intervención en embeddings, que en ese momento era una propuesta, se ejecutó después como análisis exploratorio en la sección 04 de `05_piloto_dolma`. No forma parte del método del survey.

El diagnóstico de categorías se ejecuta con `python scripts/run_category_diagnostics.py --stage all` y `configs/category_diagnostics_v1.json`. Usa únicamente checkpoints existentes y desarrollo, congela hashes de entradas/código/entorno y permite reanudar pérdidas ya verificadas. `--stage analyze` reconstruye contrastes y ejemplos desde esas pérdidas. Los NPZ y ejemplos con texto quedan solo en `outputs/category_diagnostics_v1_reviewed/`; la sección 04 de `03_medicion_y_diagnostico` conserva resultados pequeños e interpretación sin textos del corpus. Requiere el mismo entorno registrado y los artefactos históricos locales.

El piloto Dolma se prepara con `python scripts/prepare_dolma_pilot.py --config configs/dolma_pilot_v1.json --stage all` y su ampliación con `configs/dolma_scale_pilot_v1.json`. La sección 02 de `04_tokenizadores_a_escala` documenta fuentes, agrupación, presupuestos y la elección de pretokenización, y la sección 03 de ese notebook describe cómo se construyeron los tokenizadores. Los corpus y los checkpoints requieren descarga o transferencia local y no se distribuyen en Git.

Para reproducir el entorno neuronal usado en S004: Python 3.12.3, `torch==2.5.1` (la instalación de PyPI resolvió CUDA 12.4) y `numpy==1.26.4`. El runner `python scripts/run_udesa_scale.py --grid smoke --limit 2 --max-seconds 1800` comprueba CUDA y ocupación, limita celdas y evita comenzar otra sin margen temporal estimado; el límite de tiempo es blando, no interrumpe una celda ya iniciada. Las grillas `vocab_sweep` (28 celdas adicionales) y `data_x2_x4` (12) completaron 42 corridas. No lanzar `diagonal` como experimento principal con este corpus. El empaquetador `scripts/package_gpu_pilot.py` permite transferir una instantánea con hashes; después de modificar archivos, la verificación de esa instantánea deja de describirlos.

La sección 01 de `05_piloto_dolma` audita firmas, hashes de entradas/código/checkpoints, cobertura de bytes y métricas por token antes de analizar. Guarda intervalos y recibos en `outputs/scale_dolma_gpu_v1_audit/`. Con `configs/pipeline_dolma_v1.json`, las etapas `ingest`, `ledger` y `analyze` de `scripts/run_pipeline.py` producen el archivo tidy, registran los grupos expuestos y reconstruyen tablas desde artefactos existentes. Ninguno de los siete contrastes exploratorios respalda una mejora de información con el intervalo conservador; aumentar datos mejora ambas reglas. Esto no prueba equivalencia. El diagnóstico por categorías y documentos de estos modelos se documenta en la sección 02 de `05_piloto_dolma`. El diseño confirmatorio sigue pendiente.

La sección 02 de `05_piloto_dolma` ejecuta `python scripts/run_category_diagnostics.py --config configs/scale_categories_dolma_v1.json --stage all` sobre las pérdidas existentes. Fija rareza según el train de los tokenizadores, conserva el flujo original y reconstruye 28 contrastes exploratorios, 21 casos documentales (nueve documentos distintos) y 63 fragmentos. Los contextos/piezas quedan solo en `outputs/scale_categories_dolma_v1_reviewed/`; la sección conserva resúmenes y una figura sin texto de corpus. El mismo runner admite el diagnóstico histórico sin cambiar su configuración.

Con `configs/pipeline_dolma_categories_v1.json`, las etapas `ingest`, `ledger` y `analyze` integran 504 filas de categorías en 113.376 filas totales y producen T3. Los intervalos por categoría y sus contribuciones están en el JSON del diagnóstico. La mejora media de 8K/×4 se concentra en números/tipos raros y compensa un deterioro del resto; no es uniforme entre condiciones. En 62 de los 63 fragmentos elegidos las piezas locales coinciden y las posiciones de ventana cambian: estos ejemplos no aíslan una ventaja causal de fusiones locales. La comparación con contexto equivalente en bytes está en la sección 03 de `05_piloto_dolma` y los detectores de entidades e idiomas en la sección 01 de `08_capacidades_y_h4`. La evaluación sobre test sigue pendiente (ver [PENDIENTES.md](PENDIENTES.md)).

## Criterio de mantenimiento

Decisión de organización del 29 de octubre de 2026: mantener las comprobaciones esenciales en los notebooks, junto al método que explican, y retirar la suite separada de `tests/`. Se conservan las validaciones del código para detectar particiones incompatibles, cambios de protocolo y errores de reconstrucción. Esta simplificación responde a la preferencia de trabajo del proyecto; no modifica el protocolo experimental.

Se versionan código, configuraciones, notebooks y documentación. Corpus, checkpoints y artefactos masivos permanecen locales. Las condiciones de cada fuente se documentan en los notebooks; la licencia del código sigue pendiente de definir.
