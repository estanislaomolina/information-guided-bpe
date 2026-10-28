# Tokenización guiada por información

Proyecto de investigación sobre calidad predictiva y eficiencia computacional de modelos de lenguaje. La propuesta estudia si modificar la selección de fusiones de BPE para uniformar la información por token facilita el aprendizaje.

**Estado:** implementaciones de referencia de BPE, BPE-A e información, señal cruzada de n-gramas de bytes y pipeline de modelo chico. La comparación exploratoria cruza BPE/información, inglés/español y dos dominios (OPUS Books y GlobalVoices), con tres semillas del modelo. Los análisis se mantienen en notebooks; estas corridas en validación no son una evaluación confirmatoria del survey.

La referencia vigente es el [survey en formato ACL](docs/propuesta/Survey_NLP_formato_ACL.pdf). Las explicaciones de implementación y exploración se mantienen en el código y los notebooks.

## Pregunta de investigación

¿La regla de información mejora los bits por byte (BPB) respecto de BPE con igual exposición a bytes, sin aumentar los tokens por byte más allá del margen predefinido ni degradar la sintaxis o la manipulación de cadenas?

El método conserva la pretokenización y la codificación de BPE. Entre pares cuyo ahorro de tokens está cerca del máximo, selecciona el que minimiza el coeficiente de variación de la información por token. La señal proviene de la sorpresa estimada por un modelo de n-gramas de bytes.

## Orientación del profesor y próxima etapa

Orientación recordada por el equipo el 27 de octubre de 2026: usar distintos datasets y avanzar con BPE en un modelo simple y chico mientras se implementa el tokenizador nuevo. El experimento mínimo interesante compara BPE y el tokenizador nuevo entrenando un modelo chico con cada uno. La elección de un modelo pequeño busca reducir el tiempo de entrenamiento y acelerar la iteración, porque la contribución está en el tokenizador. El entrenamiento de modelos más grandes queda como trabajo futuro.

También se propone estudiar datasets similares en idiomas distintos: cruzar las dos reglas de tokenización con dos idiomas para observar cómo cambia su efecto. Para esta etapa se eligieron inglés/español y fragmentos paralelos de libros y noticias. Compartir contenido traducido aproxima la comparación, pero no elimina diferencias de traducción, autores, época o exposición entre idiomas.

Esta orientación guía el alcance operativo de la próxima etapa y se distingue del diseño amplio del survey, que plantea Dolma y modelos de unos 100M de parámetros. El PDF se conserva como propuesta vigente; ese escalamiento no es un requisito previo para realizar el experimento chico.

El baseline BPE permitió avanzar antes de implementar información. La comparación actual conserva los mismos documentos y particiones dentro de cada corpus/idioma, pretokenización y codificación comunes, arquitectura, pesos iniciales por semilla y exposición exacta a bytes. Se registran propiedades del tokenizador, BPB y cómputo. BPE-A sigue disponible como control adicional; la comparación central de esta etapa es BPE contra información.

## Organización

| Ruta | Contenido |
| --- | --- |
| `docs/propuesta/` | PDF de la propuesta vigente |
| `docs/bibliografia/` | Fichas de lectura anteriores al survey final |
| `docs/archivo/` | Borradores históricos; no definen el experimento vigente |
| `src/` | Algoritmos y funciones reutilizables |
| `notebooks/` | Ejemplos ejecutables, inspección de fusiones y análisis |
| `scripts/` | Comandos reproducibles de preparación y ejecución |
| `configs/` | Configuraciones de datos, tokenizadores y experimentos |
| `data/` | Datos locales y manifiestos; los corpus no se versionan |
| `outputs/` | Artefactos locales de ejecución; no se versionan |

## Por dónde empezar

Abrir [01_bpe_paso_a_paso.ipynb](notebooks/01_bpe_paso_a_paso.ipynb) en Jupyter o VS Code, seleccionar un kernel Python 3.10 o posterior y ejecutar las celdas en orden. El notebook importa las funciones de `src/`: contiene las llamadas, tablas y observaciones, sin duplicar el algoritmo.

Después, recorrer [02_bpe_a_paso_a_paso.ipynb](notebooks/02_bpe_a_paso_a_paso.ipynb) para entender la selección por ahorro efectivo. Finalmente, [03_comparacion_bpe_bpe_a.ipynb](notebooks/03_comparacion_bpe_bpe_a.ipynb) compara ambos métodos con los mismos textos y presupuestos de fusiones, e inspecciona sus decisiones y las longitudes de las secuencias.

[04_bpe_modelo_chico.ipynb](notebooks/04_bpe_modelo_chico.ipynb) entrena un Transformer de unos 4M de parámetros con BPE sobre TinyStories y mide BPB en validación, con presupuesto en bytes y registro de FLOPs. El modelo está en `src/information_guided_bpe/lm.py` y acepta cualquier variante de BPE, de modo que puede avanzar en paralelo con la regla de información. TinyStories es un corpus provisional para validar el pipeline, no el del survey.

[05_baseline_bilingue.ipynb](notebooks/05_baseline_bilingue.ipynb) explica y analiza la primera matriz BPE × inglés/español con un Transformer de dos capas y ancho 128. Usa fragmentos paralelos de OPUS Books v1, agrupa por autor y conecta grupos con fragmentos idénticos antes de dividir. Es una decisión operativa exploratoria para mantener juntos obras, volúmenes y traducciones. Las palabras del XML se unen por espacios; no se recupera la tipografía original. Los textos literarios traducidos permiten aproximar el contenido entre idiomas, pero traducción, época, autor y cantidad de bytes impiden atribuir diferencias de BPB únicamente al idioma. La [ficha de OPUS Books](https://huggingface.co/datasets/Helsinki-NLP/opus_books) describe el uso educativo y de investigación; los archivos descargados y derivados permanecen locales.

La configuración reproducible está en [baseline_books.json](configs/baseline_books.json). Para preparar los datos y ejecutar ambos baselines desde la raíz del repositorio:

```bash
python3 scripts/run_baseline.py --prepare-only
python3 scripts/run_baseline.py
python3 -m unittest discover -s tests -v
```

Usar el Python del entorno que tenga las dependencias instaladas. La descarga inicial ocupa unos 95 MB. Los datos preparados y sus hashes quedan en `data/opus_books/aligned_v1/`; las corridas en `outputs/baseline_books_v1/`. Cada corrida guarda configuración, manifiesto de datos, vocabulario y fusiones, checkpoint, versiones y hashes del código, historial de BPB, bytes y FLOPs aproximados de entrenamiento. Se rechaza sobrescribir corridas: para otra configuración, cambiar `experiment`; si cambia la preparación de datos, cambiar también `data.name`.

Esta configuración realiza dos épocas completas del mismo texto preparado y evalúa todos los bytes de validación, incluido el resto final. El presupuesto de cada idioma se obtiene de sus bytes reales; dentro de un idioma se conserva entre variantes. El modo aleatorio del notebook 04 sigue disponible, pero igualar sus bytes muestreados no garantiza visitar el mismo texto entre tokenizadores ni equivale a una época. La evaluación actual incluye el resto final, por lo que las salidas históricas guardadas en el notebook 04 corresponden a la implementación anterior y no son una reproducción de la versión actual.

El vocabulario de 512 piezas, la arquitectura chica, las dos épocas y la semilla única del baseline 05 son decisiones para una primera ejecución en CPU, no hiperparámetros seleccionados ni una configuración confirmatoria. Se conserva la pretokenización provisional común.

[06_comparacion_informacion_bilingue.ipynb](notebooks/06_comparacion_informacion_bilingue.ipynb) analiza BPE contra información con tres semillas por idioma y dominio: 24 modelos de 477 mil parámetros. Incluye BPB pareado, variación entre semillas, CV de información/pérdida, tokens por byte, FLOPs y auditoría de la aproximación por tipos. El código de información está en `information.py` y `bpe_information.py`; se comparte el motor de fusiones y la codificación de BPE.

Se fijó α=0,9 como decisión exploratoria antes de leer estas comparaciones. La señal usa orden 3, unigramas add-0.5 y masa de interpolación 16: una referencia normalizada, no KenLM/Kneser–Ney ni valores ajustados con validación. Cada mitad de grupos de train se puntúa con el n-grama de la otra; las medias por tipo se ponderan por ocurrencias. Para medir CV en validación se usa otro n-grama entrenado únicamente con todo train. La misma señal evalúa ambos tokenizadores. El notebook audita P en 16 documentos de train y las primeras 32 fusiones; esa muestra no interviene en la selección.

El segundo dominio es [GlobalVoices en OPUS](https://opus.nlpl.eu/datasets/GlobalVoices), versión `v2018q4`: se muestrean 600 artículos por hash antes de fragmentar, se mantienen sus traducciones y se agrupa por mes de publicación inglés y fragmentos exactos compartidos antes de dividir. Los pares con XML ilegible se excluyen con referencias y motivo en el manifiesto. Los eventos/autores pueden cruzar meses: no se afirma aislamiento temático ni deduplicación aproximada. Global Voices publica sus contenidos bajo CC BY salvo indicación contraria; se conservan procedencia y transformaciones y no se redistribuye corpus ([política de atribución](https://globalvoices.org/about/global-voices-attribution-policy/)). La descarga XML completa inglés/español ocupa unos 650 MB, aunque se entrena con alrededor de 250 KB por idioma.

Para repetir las comparaciones:

```bash
python3 scripts/run_baseline.py --config configs/comparison_books.json
python3 scripts/run_baseline.py --config configs/comparison_globalvoices.json
```

Cada configuración usa épocas completas, semillas 0/1/2 y una evaluación adicional al primer batch que alcanza 0,6 TFLOPs aproximados. Ese presupuesto se fijó por debajo del costo de los baselines anteriores, sin seleccionar por BPB. Se informa el exceso de un batch: es un control de cómputo cercano, no una igualdad exacta ni la comparación confirmatoria a FLOPs finales del survey. Ninguna corrida consulta test ni evalúa todavía BLiMP o reversión de cadenas. Los modelos grandes continúan como trabajo futuro.

El entorno del kernel debe tener `ipykernel`; para usar la interfaz de Jupyter se necesita además JupyterLab o Notebook. Los notebooks 01–03 y los tokenizadores usan solo la biblioteca estándar. El notebook 04 necesita PyTorch:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Luego seleccionar `.venv` como kernel. El notebook descarga el corpus (22 MB) en `data/tinystories/` y guarda la corrida en `outputs/04_modelo_chico/`; en una laptop con Apple Silicon tarda unos 6 minutos.

Para reproducir el notebook, reiniciar el kernel y ejecutar todas las celdas. Hacer lo mismo después de modificar los módulos `.py`.

Las comprobaciones básicas se ejecutan con `assert` dentro del notebook: reconstrucción exacta, conteo de solapamientos y respeto de las fronteras de pretokenización.

Estas implementaciones están pensadas para ejemplos pequeños. La pretokenización definitiva del experimento sigue pendiente. Los notebooks explican sus decisiones provisionales.


## Versionado

Se versionan código, configuraciones, documentación y reportes pequeños seleccionados. No se suben corpus, checkpoints, credenciales ni artefactos voluminosos. La licencia del código y las condiciones de redistribución de cada fuente de datos están pendientes de definir y verificar.
