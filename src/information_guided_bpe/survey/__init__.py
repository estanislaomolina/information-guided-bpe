"""Módulos que cierran brechas entre el código del repo y la propuesta del survey.

Viven en un subpaquete a propósito: los protocolos de los experimentos 07-11
firman con SHA-256 cada `src/information_guided_bpe/*.py` (no recursivo) y
`cohesion_experiment` exige que `bpe.py`, `lm.py` e `iteration.py` sigan siendo
idénticos a los de entrenamiento. Agregar o editar archivos de primer nivel
invalidaría la lectura estricta de resultados ya completados. Nada de lo que
hay aquí modifica esos módulos ni cambia sus resultados.

- `pretokenization`: esquemas (`whitespace` actual, `gpt2`) y diagnósticos.
- `tokenizers`: `SurveyBPE` (recuerda esquema y regla), guardado y `encode_documents`.
- `information`, `cohesion`: señales y métricas parametrizadas por esquema.
- `engine`: motor incremental con las seis reglas (BPE, BPE-A, información,
  aleatoria, dispersión, cohesión) para llegar a 16K/32K.
- `reference`: referencias lentas para verificar el motor.
- `token_losses`, `categories`: pérdida por token con rango de bytes y BPB por categoría.
- `detectors`: detectores de entidades poco frecuentes e idioma para H4 completa (reconocedor y clasificador inyectados).
- `h2`: razón de CV de la pérdida por token (hipótesis 2) con bootstrap por documentos e IC t entre semillas.
- `noinferioridad`, `blimp`, `reversal`: capacidades del survey (BLiMP y reversión de cadenas) con decisión de no inferioridad; `reserve_overlap`: cruce de copias con reservas, sin pérdidas.
- `io`: lectura de documentos.
- `tidy`: archivo de resultados "una fila por modelo x split x grupo x metrica", con validacion.
- `ledger`: registro de particiones quemadas (que grupos ya se usaron y para que).
- `bootstrap`: IC de la razon de BPB (jerarquico, cruzado/anidado, por grupos), IC t entre
  semillas, intervalo conservador y efecto minimo detectable; calibrado en el notebook 17.
- `scale`, `scale_run`: dimensionamiento del barrido de escala y ejecucion de celdas (backends `torch` y `dry`).
- `pipeline`: etapas ingest/ledger/analyze/plan/train del runner unico `scripts/run_pipeline.py`.
- `dryrun`: proyecto sintetico con el formato de los resultados reales, para probar el pipeline.

Importar este paquete no importa PyTorch; solo `token_losses.evaluate_tokens` lo hace.
"""
