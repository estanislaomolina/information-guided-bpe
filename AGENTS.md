# Guía de trabajo

- La propuesta vigente es `docs/propuesta/Survey_NLP_formato_ACL.pdf`.
- `docs/archivo/` contiene borradores históricos. No tratar sus umbrales, configuraciones ni declaraciones de decisiones congeladas como requisitos actuales.
- `docs/bibliografia/` contiene material de lectura previo, no resultados del proyecto.
- Mantener documentación en español. Registrar decisiones operativas nuevas y su justificación; distinguirlas de lo que ya establece el survey.
- Mantener algoritmos reutilizables en `src/information_guided_bpe/` y llamadas, exploraciones y análisis en `notebooks/`. Explicar la implementación en comentarios, docstrings y celdas Markdown; no agregar guías Markdown paralelas en `docs/propuesta/`.
- Después de ejecutar o volver a ejecutar un notebook, leer y revisar los resultados de cada celda. Debajo de cada celda con resultados que requieran interpretación, agregar o actualizar una celda Markdown en español con comentarios y observaciones concretas sobre lo obtenido, su relación con lo esperado y las limitaciones o anomalías. Evitar comentarios de relleno en celdas sin resultados interpretables. Cerrar siempre el notebook con una observación general que sintetice los resultados efectivamente obtenidos, sus limitaciones y lo pendiente. Mantener estas observaciones coherentes con la ejecución más reciente; no anticipar resultados ni conservar conclusiones que las salidas ya no respalden.
- No inventar resultados ni marcar tareas pendientes como realizadas. Incorporar dependencias y comandos verificables cuando exista implementación.
- Conservar la pretokenización y codificación comunes al comparar las variantes de BPE. Controlar ahorro sin superposición, reversibilidad y determinismo.
- No usar test para seleccionar hiperparámetros. Mantener documentos relacionados agrupados antes de dividir y registrar exposición a bytes y cómputo.
- No versionar corpus, checkpoints, credenciales ni artefactos masivos. Usar `data/` y `outputs/` para contenido local.
- Compartir los corpus, checkpoints y demás artefactos necesarios que quedan fuera de Git en la [carpeta de Drive del equipo](https://drive.google.com/drive/folders/1JSQLIb0DiNxYFZGjCDSyI8a3SSpHXknx). Registrar en la issue pertinente el enlace al archivo, tamaño, SHA-256, contenido y reconstrucción; verificar integridad al subir y al recibir. Si faltan acceso o permisos de escritura, informar el bloqueo y conservar la entrega como pendiente, sin afirmar que se transfirió. No subir credenciales ni secretos. Esta carpeta es el destino acordado; un enlace temporal en otra carpeta no sustituye la entrega allí.
- Mantener las comprobaciones esenciales de propiedades y posibles fallos en celdas de los notebooks correspondientes, con ejemplos pequeños y explicados. Por preferencia del proyecto, no crear una carpeta ni una suite separada de tests. Conservar las validaciones necesarias dentro del código reutilizable.

## Colaboración y alcance

- Revisar `git status` y las diferencias antes de editar. Si hay trabajo de otra persona o agente, conservarlo y limitar los cambios a la tarea propia. No usar `git add .`, restauraciones, limpieza o stashes globales que mezclen o retiren trabajo ajeno.
- Mantener cambios pequeños y relacionados con la tarea. Evitar archivos de relleno, documentación duplicada y nuevas carpetas sin una necesidad concreta. `CLAUDE.md` importa este archivo; mantener aquí las reglas compartidas.
- Registrar qué se modificó, qué se verificó y qué queda pendiente. Ejecutar las comprobaciones pertinentes sin lanzar entrenamientos costosos ni modificar resultados históricos por una tarea de organización.

## Lectura inicial y continuidad de la investigación

- Antes de una tarea científica, leer la propuesta vigente `docs/propuesta/Survey_NLP_formato_ACL.pdf`, el plan operativo `docs/plan-trabajo-equipo.md` y la sección 8 del notebook 16. Si ya se leyeron y siguen disponibles en el contexto, reutilizar esa lectura; no repetirla sin necesidad. Ante un PDF ilegible o una fuente faltante, registrar la limitación y no inferir sus requisitos de borradores históricos.
- Leer la issue asignada, sus dependencias y las secciones relevantes de los notebooks que la sustentan. Al comenzar, resumir brevemente qué pregunta del survey se aborda, qué evidencia se reutiliza y qué entregable corresponde; no basta con mencionar rutas sin leerlas. No exigir la reejecución ni la lectura completa de los veinte notebooks para cada tarea.
- Mantener como prioridad la preparación y comparación BPE/información a mayor escala. Scaffold+SA es una extensión secundaria con presupuesto separado; no sustituye ni bloquea automáticamente el principal. Un cambio de alcance debe quedar justificado y distinguido del survey en plan, notebook e issue.
- Para trabajo de organización o infraestructura, leer estas reglas, el plan y la issue; consultar el survey y los notebooks pertinentes cuando la modificación afecte el protocolo científico.

## Issues y traspaso entre agentes

- El seguimiento del plan se mantiene en las issues de `estanislaomolina/information-guided-bpe`, empezando por la issue de coordinación enlazada en `docs/plan-trabajo-equipo.md`. Buscar antes de crear otra y reutilizar la existente; usar `.github/ISSUE_TEMPLATE/tarea_investigacion.md` para tareas nuevas. Las issues organizan el trabajo, no amplían el alcance autorizado de una sesión ni autorizan por sí solas entrenamientos costosos o apertura de test.
- Antes de trabajar, revisar estado y dependencias y dejar constancia del alcance tomado, rama y archivos previstos, sin asignar identidades humanas ficticias. Si otra persona/agente ya trabaja sobre ese alcance, coordinar y evitar modificaciones concurrentes del mismo archivo.
- Al finalizar o interrumpir una tarea, actualizar su seguimiento con: cambios y enlaces a archivos/commit/PR, comprobaciones ejecutadas y resultados, limitaciones o bloqueos, y próximo paso concreto con sus dependencias. Distinguir explícitamente planificado, implementado, ejecutado y verificado; marcar solo los criterios respaldados por evidencia.
- No reemplazar descripciones ni borrar comentarios ajenos para registrar un avance. Agregar una actualización breve y modificar únicamente el estado/checklist que corresponda; no cerrar una issue solo por haber escrito el código o el plan. Cerrar como completada cuando se cumplan sus criterios y exista evidencia accesible, indicando qué requiere artefactos locales y dónde se documenta su reconstrucción.
- Si aparece trabajo necesario fuera del alcance, crear o enlazar una issue de continuidad con pregunta, relación con el survey, prioridad, dependencias, entregable y criterios de cierre, sin ejecutarlo automáticamente. Mantener actualizados los enlaces/estados de la coordinación; no duplicar todos los cuerpos de issues en el plan.
- Si no hay acceso a GitHub, conservar un traspaso pendiente en la sección pertinente del notebook o del plan y comunicar qué no se sincronizó. No afirmar que se actualizó una issue remota ni crear un sistema paralelo de seguimiento.

## Commits

- Escribir mensajes profesionales y concretos en inglés con formato `type(scope): description`; el alcance es opcional. Tomar como referencia la estructura de los commits del 20 de octubre de 2026: asunto específico y cuerpo explicativo organizado en párrafos. La documentación del proyecto continúa en español. Usar `feat`, `fix`, `docs`, `refactor`, `perf`, `chore`, `build`, `ci` o `revert` según el cambio. Ejemplos: `feat(tokenization): add information-guided merge selection` y `docs: clarify the development protocol`.
- Usar `WIP(alcance): descripción` solo para avances incompletos que sea necesario compartir. Antes de integrar a `main`, completar el trabajo y reemplazar o agrupar esos commits con un mensaje definitivo.
- Redactar el asunto en modo imperativo (`add`, `implement`, `fix`, `document`). Dejar una línea en blanco antes del cuerpo y explicar el cambio y su propósito, las decisiones relevantes y las limitaciones. Describir la validación efectivamente realizada cuando corresponda; nunca inventarla. Ajustar el detalle al tamaño del cambio, siguiendo los ejemplos del 20 de octubre. Evitar mensajes como `cambios`, `update`, `notebook 04`, elogios, emojis o afirmaciones de resultados no comprobados.
- Preparar el staging con rutas explícitas; revisar `git diff --cached` y `git diff --cached --check`. Cada commit debe contener únicamente los cambios de su tarea y conservar la autoría humana real.
- Nunca agregar a Claude, Anthropic, Codex, OpenAI ni otro asistente como autor o coautor. No incluir trailers `Co-authored-by` ni firmas publicitarias atribuidas a herramientas de IA. No inventar identidades ni modificar la autoría humana de commits existentes.

## Ramas, push y pull requests

- Para cambios nuevos, usar una rama descriptiva como `feat/seleccion-informacion`, `fix/cobertura-bytes` o `docs/organizacion`. Antes de cambiar de rama o worktree, comprobar que no se arrastre trabajo ajeno ni se interrumpa a otro agente en el mismo checkout.
- Cuando la tarea incluya publicar cambios, pushear la rama de trabajo y abrir un PR hacia `main`. No pushear directamente a `main`, fusionar PRs ni reescribir historial publicado salvo instrucción explícita. Para una reescritura autorizada, guardar una referencia de respaldo y usar `--force-with-lease` si se autoriza también actualizar el remoto; nunca `--force`.
- Pushear código fuente, notebooks pertinentes, configuraciones reproducibles, dependencias y documentación. Revisar las salidas de notebooks antes de agregarlas: conservar resultados pequeños que sustentan el análisis y excluir textos de corpus, secretos, logs extensos y contenido masivo. Respetar `.gitignore`; no forzar la inclusión de datos, checkpoints, entornos ni cachés.
- Mantener los PRs acotados. Usar un título con el mismo formato profesional de los commits y describir el problema, el cambio, las comprobaciones realizadas y las limitaciones o tareas pendientes. Abrir un PR en borrador si el trabajo está incompleto; no presentar resultados previstos como ejecutados.
- Revisar el diff completo del PR y los controles disponibles antes de darlo por listo. Informar qué quedó solo local, qué se pusheó y el enlace del PR cuando exista.
