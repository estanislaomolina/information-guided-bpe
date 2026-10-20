# Guía de trabajo

- La propuesta vigente es `docs/propuesta/Survey_NLP_formato_ACL.pdf`. `docs/propuesta/protocolo.md` la resume; ante discrepancias prevalece el PDF.
- `docs/archivo/` contiene borradores históricos. No tratar sus umbrales, configuraciones ni declaraciones de decisiones congeladas como requisitos actuales.
- `docs/bibliografia/` contiene material de lectura previo, no resultados del proyecto.
- Mantener documentación en español. Registrar decisiones operativas nuevas y su justificación; distinguirlas de lo que ya establece el survey.
- No inventar resultados ni marcar tareas pendientes como realizadas. Incorporar dependencias y comandos verificables cuando exista implementación.
- Conservar la pretokenización y codificación comunes al comparar las variantes de BPE. Controlar ahorro sin superposición, reversibilidad y determinismo.
- No usar test para seleccionar hiperparámetros. Mantener documentos relacionados agrupados antes de dividir y registrar exposición a bytes y cómputo.
- No versionar corpus, checkpoints, credenciales ni artefactos masivos. Usar `data/` y `outputs/` para contenido local.
- Agregar verificaciones que cubran propiedades del método y posibles fallos; evitar tests que solo repliquen la implementación.
