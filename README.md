# Más allá de BPE

Proyecto de NLP sobre cómo la distribución de información y el acceso al historial afectan la tokenización y la calidad predictiva de los modelos de lenguaje.

**[Leer el informe final (PDF)](docs/informe/TP%20FINAL%20NLP%20%28Ramos%20-%20Sarachaga%20-%20Molina%20Abeniacar%29.pdf)** · [Fuentes LaTeX y bibliografía](docs/informe) · [Inventario de respaldos](docs/inventario-respaldos.md)

## Resultados

- **Comparación confirmatoria en Dolma.** Con modelos de 110,5 millones de parámetros y vocabularios de 32K, la regla guiada por información redujo el coeficiente de variación de la información por token un 0,195 %. Los cambios de BPB fueron −0,148 % a igual exposición y +0,042 % a igual cómputo estimado. Los dos intervalos incluyen cero. [BPB](docs/datos/final_evaluation_v1_bpb.json) · [Variación de la información](docs/datos/final_evaluation_v1_information_cv.json)
- **Uso del vocabulario.** En el piloto Dolma de 32K, las piezas que distinguían los vocabularios cubrieron cerca del 0,4 % de los tokens de desarrollo. Anular o intercambiar sus embeddings aumentó el BPB menos de un 0,07 %. [Diagnóstico del piloto](notebooks/05_piloto_dolma.ipynb)
- **Extensión exploratoria RC-BPE.** Las referencias de copia por recencia redujeron el BPB un 21,891 % con 2K a igual cómputo estimado y un 1,213 % con 32K a igual exposición en FineWeb. En el régimen de 2K, RC-BPE procesó un 8,56 % más de bytes bajo el mismo presupuesto estimado. Los dos resultados corresponden a cohortes y protocolos distintos. [Evaluación de 2K](research/rc_bpe/r28-xl-summary.json) · [Evaluación de 32K](research/rc_bpe/r28-32k-fineweb-summary.json)

## Recorrido experimental

| Notebooks | Contenido |
| --- | --- |
| [01 · Tokenizadores](notebooks/01_tokenizadores.ipynb) · [02 · OPUS](notebooks/02_experimentos_opus.ipynb) · [03 · Medición](notebooks/03_medicion_y_diagnostico.ipynb) | BPE y sus variantes, experimentos iniciales y medición de pérdida |
| [04 · Tokenizadores a escala](notebooks/04_tokenizadores_a_escala.ipynb) · [05 · Piloto Dolma](notebooks/05_piloto_dolma.ipynb) · [06 · Datos Dolma](notebooks/06_datos_dolma.ipynb) | Construcción de vocabularios, diagnóstico y preparación de datos |
| [07 · Régimen principal](notebooks/07_regimen_principal.ipynb) · [08 · Capacidades y H4](notebooks/08_capacidades_y_h4.ipynb) | Ocho corridas principales y evaluación independiente |
| [09 · Multilingüe](notebooks/09_extension_multilingue.ipynb) · [10 · Extensiones del vocabulario](notebooks/10_extensiones_vocabulario.ipynb) · [11 · Exploración de métodos](notebooks/11_exploracion_de_metodos.ipynb) · [12 · RC-BPE](notebooks/12_tokenizacion_dinamica.ipynb) | Experimentos secundarios, controles y validación de la copia por recencia |

## Reproducibilidad

Con Python 3.10 o posterior, instalá las [dependencias](requirements.txt) en un entorno virtual y seleccioná ese entorno como kernel en Jupyter. Los notebooks incluyen la configuración de cada sección y qué insumos requiere. Para reproducir las corridas principales, consultá el [protocolo de escala](docs/protocolo-escala-principal.md). Para RC-BPE, consultá el [registro de verificación](research/rc_bpe/r28-verificacion-runbook.md).

El repositorio contiene la [implementación](src/information_guided_bpe), los [scripts](scripts), las [configuraciones](configs) y los [resultados y manifiestos](docs/datos). El [inventario de respaldos](docs/inventario-respaldos.md) identifica los archivos externos, su contenido y sus huellas SHA-256.
