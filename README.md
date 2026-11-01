# Tokenización guiada por información

Proyecto de investigación sobre cómo la selección de fusiones de BPE afecta la calidad predictiva y la eficiencia de modelos de lenguaje. La referencia vigente es el [survey en formato ACL](docs/propuesta/Survey_NLP_formato_ACL.pdf).

La etapa actual usa modelos chicos, inglés/español y dos dominios: libros y noticias. Los resultados documentados son mixtos y exploratorios; todavía no constituyen la evaluación confirmatoria del survey. Dolma, modelos de unos 100M de parámetros, BLiMP y reversión de cadenas siguen pendientes.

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

## Criterio de mantenimiento

Decisión de organización del 29 de octubre de 2026: mantener las comprobaciones esenciales en los notebooks, junto al método que explican, y retirar la suite separada de `tests/`. Se conservan las validaciones del código para detectar particiones incompatibles, cambios de protocolo y errores de reconstrucción. Esta simplificación responde a la preferencia de trabajo del proyecto; no modifica el protocolo experimental.

Se versionan código, configuraciones, notebooks y documentación. Corpus, checkpoints y artefactos masivos permanecen locales. Las condiciones de cada fuente se documentan en los notebooks; la licencia del código sigue pendiente de definir.
