# Tokenización guiada por información

Proyecto de investigación sobre calidad predictiva y eficiencia computacional de modelos de lenguaje. La propuesta estudia si modificar la selección de fusiones de BPE para uniformar la información por token facilita el aprendizaje.

**Estado:** propuesta definida, implementaciones educativas de BPE y BPE-A y un pipeline de modelo de lenguaje chico validado con BPE sobre un corpus provisional. El método de información, el piloto con Dolma y los experimentos siguen pendientes. No hay resultados experimentales todavía.

La referencia vigente es el [survey en formato ACL](docs/propuesta/Survey_NLP_formato_ACL.pdf). Las explicaciones de implementación y exploración se mantienen en el código y los notebooks.

## Pregunta de investigación

¿La regla de información mejora los bits por byte (BPB) respecto de BPE con igual exposición a bytes, sin aumentar los tokens por byte más allá del margen predefinido ni degradar la sintaxis o la manipulación de cadenas?

El método conserva la pretokenización y la codificación de BPE. Entre pares cuyo ahorro de tokens está cerca del máximo, selecciona el que minimiza el coeficiente de variación de la información por token. La señal proviene de la sorpresa estimada por un modelo de n-gramas de bytes.

## Organización

| Ruta | Contenido |
| --- | --- |
| `docs/propuesta/` | PDF de la propuesta vigente |
| `docs/bibliografia/` | Fichas de lectura anteriores al survey final |
| `docs/archivo/` | Borradores históricos; no definen el experimento vigente |
| `src/` | Algoritmos y funciones reutilizables |
| `notebooks/` | Ejemplos ejecutables, inspección de fusiones y análisis |
| `scripts/` | Comandos reproducibles de preparación y ejecución, pendientes |
| `configs/` | Configuraciones de datos, tokenizadores y experimentos |
| `data/` | Datos locales y manifiestos; los corpus no se versionan |
| `outputs/` | Artefactos locales de ejecución; no se versionan |

## Por dónde empezar

Abrir [01_bpe_paso_a_paso.ipynb](notebooks/01_bpe_paso_a_paso.ipynb) en Jupyter o VS Code, seleccionar un kernel Python 3.10 o posterior y ejecutar las celdas en orden. El notebook importa las funciones de `src/`: contiene las llamadas, tablas y observaciones, sin duplicar el algoritmo.

Después, recorrer [02_bpe_a_paso_a_paso.ipynb](notebooks/02_bpe_a_paso_a_paso.ipynb) para entender la selección por ahorro efectivo. Finalmente, [03_comparacion_bpe_bpe_a.ipynb](notebooks/03_comparacion_bpe_bpe_a.ipynb) compara ambos métodos con los mismos textos y presupuestos de fusiones, e inspecciona sus decisiones y las longitudes de las secuencias.

[04_bpe_modelo_chico.ipynb](notebooks/04_bpe_modelo_chico.ipynb) entrena un Transformer de unos 4M de parámetros con BPE sobre TinyStories y mide BPB en validación, con presupuesto en bytes y registro de FLOPs. El modelo está en `src/information_guided_bpe/lm.py` y acepta cualquier variante de BPE, de modo que puede avanzar en paralelo con la regla de información. TinyStories es un corpus provisional para validar el pipeline, no el del survey.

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
