# Tokenización guiada por información

Proyecto de investigación sobre cómo la selección de fusiones de BPE afecta la calidad predictiva y la eficiencia de modelos de lenguaje. La referencia vigente es el [survey en formato ACL](docs/propuesta/Survey_NLP_formato_ACL.pdf).

La etapa actual usa modelos chicos, inglés/español y dos dominios: libros y noticias. Los resultados documentados son mixtos y exploratorios; todavía no constituyen la evaluación confirmatoria del survey. Se completó también un piloto Dolma v1.7 en inglés con 42 modelos pequeños en GPU. Modelos de unos 100M de parámetros, ByteSpan, BLiMP, reversión de cadenas y evaluación confirmatoria siguen pendientes.

El [plan de trabajo del equipo](docs/plan-trabajo-equipo.md) organiza una continuación única de los notebooks 01–20: cerrar medición y preparar datos/cómputo para BPE/información a mayor escala, con Scaffold-BPE + SA-BPE como extensión secundaria acotada. Define entregables, responsables por asignar y decisiones antes de entrenar o abrir test. El detalle técnico, los antecedentes y los límites de la propuesta están en la sección 8 del notebook 16.

La [propuesta de protocolo de la comparación principal](docs/protocolo-escala-principal.md) (#15) concreta matriz, inferencia, igual cómputo y capacidades, e identifica las decisiones que faltan; el [borrador del paper](docs/borrador-paper.md) (#40) integra método, evidencia existente y límites, con los resultados pendientes marcados.

La [versión PDF del plan](docs/plan-trabajo-equipo.pdf) está disponible para descargar y compartir; regenerarla desde la versión editable cuando cambie su contenido.

El seguimiento está en la [issue de coordinación #10](https://github.com/estanislaomolina/information-guided-bpe/issues/10). `AGENTS.md`, importado por `CLAUDE.md`, establece qué leer y cómo actualizar las issues con evidencia y próximos pasos; la plantilla del repositorio estructura las tareas nuevas.

## Recorrido del proyecto

Los notebooks contienen las explicaciones, las decisiones operativas, las comprobaciones esenciales y el análisis. Los algoritmos reutilizables están en `src/information_guided_bpe/`.

| Notebook | Para qué sirve |
| --- | --- |
| [01 · BPE](notebooks/01_bpe_paso_a_paso.ipynb) | Entender el algoritmo y sus fusiones |
| [02 · BPE-A](notebooks/02_bpe_a_paso_a_paso.ipynb) | Selección por ahorro sin superposición |
| [03 · Comparación didáctica](notebooks/03_comparacion_bpe_bpe_a.ipynb) | Comparar reglas con ejemplos pequeños |
| [04 · Modelo chico](notebooks/04_bpe_modelo_chico.ipynb) | Pipeline inicial con TinyStories; salidas históricas |
| [05 · Baseline bilingüe](notebooks/05_baseline_bilingue.ipynb) | Primera ejecución BPE en libros inglés/español |
| [06 · BPE e información](notebooks/06_comparacion_informacion_bilingue.ipynb) | Comparación exploratoria de 24 modelos en libros y noticias |
| [07 · Desarrollo y reserva](notebooks/07_desarrollo_y_reserva.ipynb) | Selección en desarrollo y evaluación posterior; 36 modelos documentados |
| [08 · Inicialización y réplicas](notebooks/08_control_inicializacion_y_replicas.ipynb) | Diagnóstico por identidad de pieza; 72 modelos completados y resultados comentados |
| [09 · Diagnóstico de fusiones](notebooks/09_diagnostico_fusiones_y_tipos.ipynb) | Estados comunes de BPE/información y error por tipos; análisis de train sin nuevos modelos neuronales |
| [10 · Cohesión predictiva](notebooks/10_cohesion_predictiva_piloto.ipynb) | Ablación de señal dentro de BPE; 12 modelos nuevos completados y resultados comentados |
| [11 · Estabilidad](notebooks/11_estabilidad_semillas_y_grupos.ipynb) | Reglas fijas y seis semillas; 84 modelos nuevos y 168 evaluados, con resultados comentados |
| [12 · Motor incremental](notebooks/12_motor_incremental_16k_32k.ipynb) | Mismas fusiones que la referencia, a escala 16K/32K; ensayo de bytes por token y CV de información sin modelos |
| [13 · Pretokenización](notebooks/13_pretokenizacion.ipynb) | Comparación real OPUS/Dolma, decisión `gpt2` para nuevos pilotos y preparación reproducible |
| [14 · Pérdida por token](notebooks/14_perdida_por_token.ipynb) | Rangos de bytes, cuatro checkpoints reales verificados y diferencias descriptivas por categoría/documento |
| [15 · Dispersión y cohesión incremental](notebooks/15_dispersion_y_cohesion_incremental.ipynb) | Equivalencia sintética y 40 tokenizadores Dolma hasta 32K; reversibilidad y costos |
| [16 · Pipeline y registro](notebooks/16_pipeline_tidy_y_registro.ipynb) | Ingesta real de los 168 modelos, particiones usadas y plan de evidencia desde las tablas finales |
| [17 · Intervalos y calibración](notebooks/17_bootstrap_intervalos_y_calibracion.ipynb) | Simulaciones, comprobaciones de agrupación y dispersión real entre semillas para orientar el diseño |
| [18 · Escala](notebooks/18_barrido_de_escala.ipynb) | Plan, circuito simulado y auditoría de 42 entrenamientos GPU con intervalos exploratorios |
| [19 · Categorías, documentos y controles](notebooks/19_categorias_documentos_y_controles.ipynb) | Diagnóstico de seis semillas con BPE, BPE-A, información y tres controles aleatorios; protocolo y ejemplos reproducibles |
| [20 · Categorías y documentos en Dolma](notebooks/20_dolma_categorias_y_documentos.ipynb) | Pérdidas de 42 modelos existentes, 28 contrastes, contribuciones por categoría y ejemplos con contexto |
| [26 · Detectores H4 y H2](notebooks/26_detectores_h4_y_h2.ipynb) | Detectores de entidades poco frecuentes e idioma (reconocedor/clasificador inyectados, sin validar con datos reales) y H2 con intervalo; tabla de H2 de los 42 modelos Dolma |
| [27 · Capacidades y cruce de reservas](notebooks/27_capacidades_y_cruce_de_reservas.ipynb) | Evaluador de BLiMP, reversión de cadenas con ajuste idéntico y control de azar, criterio de no inferioridad y cruce de copias con reservas (`scripts/audit_reserve_overlap.py`); comprobado con juguetes y datos sintéticos |

Para entender el método, empezar por 01–03. Para revisar el avance experimental, leer 06–08. Los notebooks distinguen resultados ejecutados de tareas pendientes y conservan las limitaciones de cada etapa.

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

Seleccionar `.venv` como kernel en VS Code o Jupyter y ejecutar las celdas en orden. Reiniciar el kernel después de cambiar módulos. Para usar Jupyter en el navegador, instalar además JupyterLab o Notebook. Los notebooks 01–03 y los tokenizadores usan solo la biblioteca estándar; entrenar requiere PyTorch.

Las configuraciones corresponden a estas etapas:

| Configuración | Ejecución con el Python del entorno |
| --- | --- |
| `baseline_books.json` | `.venv/bin/python scripts/run_baseline.py --config configs/baseline_books.json` |
| `comparison_books.json` | `.venv/bin/python scripts/run_baseline.py --config configs/comparison_books.json` |
| `comparison_globalvoices.json` | `.venv/bin/python scripts/run_baseline.py --config configs/comparison_globalvoices.json` |
| `iteration_v2.json` | `.venv/bin/python scripts/run_iteration.py --workers 2` |
| `replication_v3.json` | `.venv/bin/python scripts/run_replication.py --stage prepare` |

El baseline admite `--prepare-only`. La iteración v2 admite `--stage prepare` y `--stage development`; su análisis se ejecuta con `.venv/bin/python scripts/analyze_iteration.py`. La réplica v3 requiere los artefactos locales de v2; `--stage train` inicia entrenamiento y `--corpus GlobalVoices --language en` limita la condición. Sus parámetros ya elegidos se reutilizan sin abrir la reserva.

Antes de ejecutar entrenamientos, consultar el notebook de la etapa: documenta datos, exposición a bytes, cómputo, selección y condiciones de reanudación. Los resultados históricos del notebook 04 no reproducen exactamente la evaluación actual, que incluye el resto final.

Con los artefactos históricos locales, `python scripts/run_pipeline.py --stage all` ejecuta ingesta, registro de particiones, análisis y planificación según `configs/pipeline_v1.json`; no entrena. Escribe derivados en `outputs/` y `configs/partition_ledger.json`. El notebook 16 verifica completitud y separa resultados reales de simulados. El notebook 14 ejecuta el exportador de pérdidas por token con los checkpoints existentes y registra sus hashes y parámetros. Los datos y modelos no se distribuyen en Git: estos pasos requieren los artefactos identificados en cada notebook.

La prioridad operativa registrada el 9 de noviembre en el notebook 16 es completar evidencia reproducible y analizar dónde cambia el comportamiento, aun si no mejora el BPB global. La elección de corpus/pretokenización y el piloto de tokenizadores preceden al barrido neuronal. Las intervenciones en embeddings son una propuesta por precisar; no forman parte del método confirmado ni se ejecutaron.

El diagnóstico de categorías se ejecuta con `python scripts/run_category_diagnostics.py --stage all` y `configs/category_diagnostics_v1.json`. Usa únicamente checkpoints existentes y desarrollo, congela hashes de entradas/código/entorno y permite reanudar pérdidas ya verificadas. `--stage analyze` reconstruye contrastes y ejemplos desde esas pérdidas. Los NPZ y ejemplos con texto quedan solo en `outputs/category_diagnostics_v1_reviewed/`; el notebook 19 conserva resultados pequeños e interpretación sin textos del corpus. Requiere el mismo entorno registrado y los artefactos históricos locales.

El piloto Dolma se prepara con `python scripts/prepare_dolma_pilot.py --config configs/dolma_pilot_v1.json --stage all` y su ampliación con `configs/dolma_scale_pilot_v1.json`. El notebook 13 documenta fuentes, agrupación, presupuestos y la elección de pretokenización; el 15 incluye el comando ejecutado para construir tokenizadores. Los corpus y los checkpoints requieren descarga o transferencia local y no se distribuyen en Git.

Para reproducir el entorno neuronal usado en S004: Python 3.12.3, `torch==2.5.1` (la instalación de PyPI resolvió CUDA 12.4) y `numpy==1.26.4`. El runner `python scripts/run_udesa_scale.py --grid smoke --limit 2 --max-seconds 1800` comprueba CUDA y ocupación, limita celdas y evita comenzar otra sin margen temporal estimado; el límite de tiempo es blando, no interrumpe una celda ya iniciada. Las grillas `vocab_sweep` (28 celdas adicionales) y `data_x2_x4` (12) completaron 42 corridas. No lanzar `diagonal` como experimento principal con este corpus. El empaquetador `scripts/package_gpu_pilot.py` permite transferir una instantánea con hashes; después de modificar archivos, la verificación de esa instantánea deja de describirlos.

El notebook 18 audita firmas, hashes de entradas/código/checkpoints, cobertura de bytes y métricas por token antes de analizar. Guarda intervalos y recibos en `outputs/scale_dolma_gpu_v1_audit/`. Con `configs/pipeline_dolma_v1.json`, las etapas `ingest`, `ledger` y `analyze` de `scripts/run_pipeline.py` producen el archivo tidy, registran los grupos expuestos y reconstruyen tablas desde artefactos existentes. Ninguno de los siete contrastes exploratorios respalda una mejora de información con el intervalo conservador; aumentar datos mejora ambas reglas. Esto no prueba equivalencia. El diagnóstico por categorías y documentos de estos modelos se documenta en el notebook 20; el diseño confirmatorio sigue pendiente.

El notebook 20 ejecuta `python scripts/run_category_diagnostics.py --config configs/scale_categories_dolma_v1.json --stage all` sobre las pérdidas existentes. Fija rareza según el train de los tokenizadores, conserva el flujo original y reconstruye 28 contrastes exploratorios, 21 casos documentales (nueve documentos distintos) y 63 fragmentos. Los contextos/piezas quedan solo en `outputs/scale_categories_dolma_v1_reviewed/`; el notebook conserva resúmenes y una figura sin texto de corpus. El mismo runner admite el diagnóstico histórico sin cambiar su configuración.

Con `configs/pipeline_dolma_categories_v1.json`, las etapas `ingest`, `ledger` y `analyze` integran 504 filas de categorías en 113.376 filas totales y producen T3. Los intervalos por categoría y sus contribuciones están en el JSON del diagnóstico. La mejora media de 8K/×4 se concentra en números/tipos raros y compensa un deterioro del resto; no es uniforme entre condiciones. En 62 de los 63 fragmentos elegidos las piezas locales coinciden y las posiciones de ventana cambian: estos ejemplos no aíslan una ventaja causal de fusiones locales. Comparar contextos equivalentes en bytes, precisar entidades/idiomas y completar controles y test son pasos futuros.

## Criterio de mantenimiento

Decisión de organización del 29 de octubre de 2026: mantener las comprobaciones esenciales en los notebooks, junto al método que explican, y retirar la suite separada de `tests/`. Se conservan las validaciones del código para detectar particiones incompatibles, cambios de protocolo y errores de reconstrucción. Esta simplificación responde a la preferencia de trabajo del proyecto; no modifica el protocolo experimental.

Se versionan código, configuraciones, notebooks y documentación. Corpus, checkpoints y artefactos masivos permanecen locales. Las condiciones de cada fuente se documentan en los notebooks; la licencia del código sigue pendiente de definir.
