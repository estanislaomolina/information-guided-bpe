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
- `io`: lectura de documentos.

Importar este paquete no importa PyTorch; solo `token_losses.evaluate_tokens` lo hace.
"""
