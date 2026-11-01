# Tokenización guiada por información

Proyecto de investigación sobre calidad predictiva y eficiencia computacional de modelos de lenguaje. La propuesta estudia si modificar la selección de fusiones de BPE para uniformar la información por token facilita el aprendizaje.

**Estado:** implementaciones de referencia de BPE, BPE-A, información y control aleatorio, señal cruzada de n-gramas y pipeline de modelo chico. La primera comparación exploratoria se analiza en el notebook 06. La iteración del 28 de octubre incorpora selección en desarrollo, controles y evaluación posterior en grupos nuevos (notebook 07), con 36 modelos completados. Los resultados son mixtos y no constituyen la evaluación confirmatoria completa del survey.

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

La iteración del 28 de octubre de 2026 está definida en [iteration_v2.json](configs/iteration_v2.json) y se analiza en [07_desarrollo_y_reserva.ipynb](notebooks/07_desarrollo_y_reserva.ipynb). Aumenta el corpus a aproximadamente 1 MB por idioma y el presupuesto a tres épocas, conservando el Transformer de 476.544 parámetros. Batch 32 y el resto de parámetros se comparten entre reglas; los resultados no constituyen una ablación aislada respecto de v1, porque también cambian datos, particiones y exposición.

El protocolo se registra antes de calcular métricas. Primero se elige orden de n-grama entre 3/5/7 por BPB de bytes en `signal_dev`. Con ese orden se prueban α=0,8/0,9/1,0 y se preseleccionan hasta dos por CV de información bajo un margen de tokens/byte de 1,03. La elección final entre ellos usa BPB del Transformer en `model_dev`, semilla 0. Se entrenan también BPE-A y selección aleatoria dentro del filtro ganador, con semilla del tokenizador fija 17. Estos controles son diagnósticos de desarrollo de una semilla, no comparaciones confirmadas con tres repeticiones.

Antes de entrenar se separan grupos para `train`, `signal_dev`, `model_dev` y `confirmation`. La reserva admite solo componentes cuyos grupos originales no aparecieron en los datos realmente usados por los modelos/tokenizadores de v1. La relación entre grupos conectados por copias se conserva también después del submuestreo, para usarla en el cross-fit. En libros queda un único autor nuevo (Poe): esa reserva es pequeña y no permite una conclusión general sobre literatura. En noticias se reservan meses no expuestos, manteniendo la limitación de eventos/autores que pueden cruzar meses.

Todas las elecciones se guardan en `freeze.json` antes de abrir cualquier reserva. Solo BPE y la variante de información elegida se evalúan allí con semillas 0/1/2; no se seleccionan hiperparámetros ni checkpoints con esos resultados. Las corridas de desarrollo de semilla 0 se reutilizan sin reentrenar, y las semillas adicionales se entrenan después de congelar. Una evaluación ya completada se lee de caché, sin reabrir la reserva. Es una comprobación posterior del piloto, no la evaluación confirmatoria completa del survey.

```bash
python3 scripts/run_iteration.py --stage prepare
python3 scripts/run_iteration.py --workers 2
python3 scripts/analyze_iteration.py
```

También se puede ejecutar solo hasta congelar con `--stage development`. El runner verifica el protocolo al reanudar y reutiliza únicamente artefactos completos con firmas coincidentes. Datos y métricas quedan en `data/opus_*/iteration_v2/` y `outputs/iteration_v2/`. El cálculo de estadísticas de información conserva el orden de sumas de la referencia y usa una caché acotada de tipos que no cambiaron; las pruebas incluyen ahorro, oráculos directos, ponderación de frecuencias, bloqueo de reserva y reanudación integral.

En la reserva, el cambio medio de BPB de información respecto de BPE es +2,61% en libros/inglés, −0,21% en libros/español, −2,12% en noticias/inglés y +0,36% en noticias/español. La mejora de noticias/inglés aparece en las tres semillas. Sin embargo, el control aleatorio fue mejor que información en desarrollo de ese caso, con una sola semilla; no se atribuye la ganancia específicamente a uniformidad de información. En libros/español, una auditoría de train/desarrollo encontró iguales piezas y fronteras pero distinta numeración de IDs: igualar pesos por ID numérico no iguala el vector inicial de una misma pieza. Esa mejora pequeña no demuestra mejor segmentación. El notebook documenta estos resultados y las limitaciones sin cambiar la selección después de observar la reserva.

Las sumas de exposición/FLOPs/tiempo corresponden a corridas completas e incluyen candidatos descartados y controles. Se excluyen dos intentos incompletos repetidos al aumentar el paralelismo: sus pasos no se persistieron y el costo total real no se cuantifica exactamente. Las notas de ejecución registran esa limitación. Una comprobación adicional reprodujo bit a bit las ocho particiones al conservar la exposición de grupos eliminados por deduplicación; los datos de esta ejecución no cambiaron.

El entorno del kernel debe tener `ipykernel`; para usar la interfaz de Jupyter se necesita además JupyterLab o Notebook. Los notebooks 01–03 y los tokenizadores usan solo la biblioteca estándar. El notebook 04 necesita PyTorch:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Luego seleccionar `.venv` como kernel. El notebook descarga el corpus (22 MB) en `data/tinystories/` y guarda la corrida en `outputs/04_modelo_chico/`; en una laptop con Apple Silicon tarda unos 6 minutos.

Para reproducir el notebook, reiniciar el kernel y ejecutar todas las celdas. Hacer lo mismo después de modificar los módulos `.py`.

Las comprobaciones básicas se ejecutan con `assert` dentro del notebook: reconstrucción exacta, conteo de solapamientos y respeto de las fronteras de pretokenización.

Estas implementaciones están pensadas para ejemplos pequeños. La pretokenización definitiva del experimento sigue pendiente. Los notebooks explican sus decisiones provisionales.


El [notebook 08](notebooks/08_control_inicializacion_y_replicas.ipynb) documenta 72 modelos de desarrollo con inicialización por pieza y controles BPE-A/aleatorios repetidos. Reutiliza los parámetros elegidos y las particiones de v2, sin abrir la reserva. Los resultados son mixtos: información mejora BPB en noticias/inglés, pero los tres controles aleatorios tienen mejor promedio; las otras condiciones no muestran una mejora predictiva práctica frente a BPE. Las observaciones y limitaciones se mantienen junto a cada salida.

La configuración es `configs/replication_v3.json`. Ejecutar `python3 scripts/run_replication.py --stage prepare` prepara los controles y `--stage train` entrena o reanuda la matriz; `--corpus GlobalVoices --language en` limita la condición. Requiere los artefactos locales de `iteration_v2`. El notebook inicia con entrenamiento desactivado y permite analizar resultados ya guardados.

El [notebook 09](notebooks/09_diagnostico_fusiones_y_tipos.ipynb) ejecuta un diagnóstico de train en 48 estados de las trayectorias BPE/información, audita la aproximación por tipos en muestras fijas y conserva observaciones junto a cada salida. La configuración es `configs/merge_diagnostics_v1.json`; no entrena Transformers ni abre la reserva. Sus artefactos locales quedan en `outputs/merge_diagnostics_v1/`. La lectura histórica explícita de la réplica conserva sus firmas y enumera cambios de código; el entrenamiento sigue exigiendo coincidencia estricta.

El [notebook 10](notebooks/10_cohesion_predictiva_piloto.ipynb) prepara una ablación de cohesión predictiva dentro del mismo filtro y motor BPE, conservando la regla información/CV como referencia. La configuración es `configs/cohesion_v1.json`; la preparación y los 12 modelos nuevos están completos, con resultados mixtos comentados en el notebook. Por defecto no se inicia ninguna ejecución real. El runner `scripts/run_cohesion.py` separa `--stage prepare` y `--stage train`, verifica los controles existentes y bloquea entrenamiento si falla el margen de tokens/byte.

El [notebook 11](notebooks/11_estabilidad_semillas_y_grupos.ipynb) prepara una comprobación de estabilidad con tokenizadores fijos: reutiliza 84 modelos, añade semillas 3/4/5 (84 entrenamientos previstos) y evalúa hasta 168 modelos por grupo en model_dev y signal_dev. Este último es desarrollo ya usado para seleccionar la señal, no reserva independiente. `configs/stability_v1.json` y `scripts/run_stability.py` separan preparar, evaluar históricos, entrenar nuevos y evaluar disponibles. Las fases son explícitas; la ejecución documentada completó 84 entrenamientos nuevos y 168 evaluaciones, con observaciones en el notebook.

## Versionado

Se versionan código, configuraciones, documentación y reportes pequeños seleccionados. No se suben corpus, checkpoints, credenciales ni artefactos voluminosos. La licencia del código y las condiciones de redistribución de cada fuente de datos están pendientes de definir y verificar.
