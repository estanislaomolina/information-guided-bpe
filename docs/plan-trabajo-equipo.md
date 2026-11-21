# Plan de trabajo del equipo

## Continuidad del proyecto y próxima etapa experimental

**Versión:** 12 de noviembre de 2026. **Estado:** plan operativo propuesto; preparación y experimentos nuevos pendientes. Responsables nominales, fechas y presupuesto aún por acordar.

Este es el plan operativo vigente para compartir. La justificación técnica y el registro bibliográfico se mantienen en la sección 8 del [notebook 16](../notebooks/16_pipeline_tidy_y_registro.ipynb). La [propuesta vigente](propuesta/Survey_NLP_formato_ACL.pdf) conserva su papel de referencia. Los resultados existentes y las tareas futuras se distinguen en todo el documento.

**Seguimiento compartido:** [coordinación #10](https://github.com/estanislaomolina/information-guided-bpe/issues/10), con tareas #11–#18 y sus dependencias. Cada agente debe seguir `AGENTS.md`: leer propuesta/plan/issue según el alcance, registrar lo que toma y dejar cambios, verificaciones, límites y siguiente paso. Las issues mantienen el estado; este documento mantiene el orden científico. Usar la plantilla de tarea del repositorio sin duplicar el seguimiento.

## 1. Un solo argumento de investigación

**Estudiamos cómo la selección de fusiones de BPE cambia el aprendizaje y la eficiencia.** Nuestra regla de información busca distribuir más uniformemente la información por token; hasta ahora sus resultados predictivos son heterogéneos. Ya investigamos varias explicaciones y ampliamos vocabulario y datos con modelos pequeños. Falta completar el salto de capacidad y datos previsto por el survey.

La continuación une dos preguntas, en este orden de prioridad:

1. **Pregunta principal — continuidad:** ¿la comparación información/BPE mantiene sus resultados mixtos en un régimen de mayor escala, con datos suficientes, costos registrados y evaluación independiente?
2. **Pregunta secundaria — extensión:** ¿controlar el uso residual de las piezas y su concentración entre fuentes aporta algo diferente de uniformar información? Para investigarlo proponemos combinar Scaffold-BPE y regularización por fuentes de SA-BPE, comparando también cada componente separado.

La primera pregunta sigue adelante aunque la combinación no funcione o se descarte. La segunda aprovecha el diagnóstico, el motor, los datos y la evaluación construidos; tiene un piloto acotado y una decisión propia antes de recibir cómputo grande. La escritura integra ambas como una investigación de mecanismos y límites. No se exige una mejora para cerrar el trabajo.

**Secuencia de trabajo:** evidencia actual → medición e incertidumbres delimitadas → preparación de datos/cómputo → comparación original a mayor escala + piloto acotado de la extensión → evaluación final fijada previamente → conclusiones desde T1–T5.

## 2. Qué aporta cada parte de los 20 notebooks

- **01–03: fundamentos y propiedades.** Sostienen BPE/BPE-A, ahorro sin superposición y ejemplos de verificación. Se reutilizan como referencias de implementación.
- **04–08: desarrollo del experimento.** Aportan el pipeline inicial, comparaciones bilingües, selección y control de inicialización por identidad de pieza. El 04 conserva resultados históricos con límites propios; no se mezcla silenciosamente con la evaluación actual.
- **09–11: investigación del resultado mixto.** Aportan margen real de elección, error de aproximación por tipos, cohesión, controles y estabilidad. Los 168 modelos históricos justifican examinar mecanismos y variación, sin demostrar superioridad general ni transferir numéricamente sus efectos a Dolma.
- **12–15: herramientas y ampliación de vocabulario.** Aportan motor incremental, decisión de pretokenización común `gpt2` para nuevos pilotos Dolma, pérdidas alineadas a bytes y 40 tokenizadores hasta 32K. La dispersión existente es cercana conceptualmente a SA-BPE, pero no implementa su mismo criterio.
- **16–17: reproducibilidad e incertidumbre.** Aportan tablas T1–T5, registro de exposición y calibración de intervalos. No se reconstruye otra infraestructura equivalente.
- **18–20: evidencia Dolma que conduce a esta etapa.** Aportan 42 modelos pequeños, barrido de vocabulario/datos y diagnóstico de categorías/documentos. Ninguno de los siete intervalos conservadores respalda una mejora global de información. Aumentar vocabulario/datos con `xs` no equivale a evaluar ~100M de parámetros. Los ejemplos del 20 tampoco identifican causas locales: 62/63 comparten piezas y 63/63 cambian posiciones de ventana.

Los veinte notebooks siguen formando el recorrido del proyecto. Algunos sostienen resultados centrales y otros decisiones, controles o limitaciones; no necesitan convertirse en veinte secciones del paper ni reejecutarse todos.

## 3. Primer hito: cerrar la preparación, sin entrenamientos grandes

**Entrega inmediata del equipo: un protocolo de escala ejecutable y un diagnóstico acotado que ubique la extensión.** Este hito tiene tres tareas que pueden avanzar en paralelo.

### Tarea A — Consolidar evidencia y fijar medición

Usar los artefactos y tablas de 16–20 para identificar condiciones, parámetros, hashes y particiones. Mantener OPUS y Dolma separados. Reconstruir solo los derivados necesarios; no rehacer los veinte notebooks.

Completar una sensibilidad a contexto con checkpoints existentes: definir rangos objetivo y contextos comparables en bytes, reglas de muestreo, exclusiones y límites por fronteras de token. Conservar la política histórica como referencia. El problema del contexto es una limitación de interpretación, no prueba de que el BPB original sea inválido ni de que un modelo mayor la resuelva.

**Alcance inicial de contexto:** una condición existente, 32K/×1 por su relación con el vocabulario del survey, BPE/información y las tres semillas: seis checkpoints. Fijar antes de la nueva medición una muestra por hash de hasta 64 documentos de desarrollo; reportar selección y límites, sin presentar esa muestra como evaluación confirmatoria. No ampliar por defecto a todos los vocabularios.

**Entregable A:** inventario de evidencia y faltantes; resultado del diagnóstico de contexto; política de evaluación definida antes de los nuevos modelos. Si no se puede igualar exactamente el contexto, declarar la aproximación y las dos políticas por separado.

### Tarea B — Dejar listo el salto de escala de BPE/información

Partir del notebook 18 y de `survey.scale`, `scale_run`, `scale_audit` y el pipeline existente. Elegir un único régimen principal, en lugar de lanzar toda la grilla diagonal: objetivo del survey, ~100M de parámetros y 32K de vocabulario.

Preparar un subconjunto Dolma mayor, con documentos relacionados agrupados y deduplicación antes del split. Separar train, desarrollo y fuentes/grupos de evaluación final. Las fuentes reservadas actuales son candidatas que necesitan auditoría cruzada; no son automáticamente un test independiente certificado. Registrar exposición del tokenizador y del Transformer por separado.

**Dimensionamiento verificable:** la implementación `xl` con 32K tiene 110.532.864 parámetros totales y 84.973.056 no embebidos. Con la heurística existente de 20 tokens únicos por parámetro no embebido y 4,574 bytes/token medidos para BPE en el piloto, se estiman 7.773.977.470 bytes únicos, unos 7,24 GiB. El train ampliado actual tiene 33.554.187 bytes. Esta cuenta dimensiona recursos; no es un umbral empírico obligatorio ni prueba de suficiencia estadística. Repetir épocas no agrega texto único. Si se adopta otro presupuesto, justificarlo explícitamente.

Fijar la muestra de entrenamiento de tokenizadores y los parámetros de señal/α solo con train y desarrollo; orden 3 y α=0,9 del piloto no son una selección final ya concluida. Hacer calibración corta con la arquitectura y vocabulario objetivo: memoria, batch, velocidad, checkpoints y margen de disco/tiempo. Los tiempos de `xs` y los supuestos de `scale_v1.json` no son una medición válida del modelo grande.

**Adecuaciones identificadas al formular el plan:** el runner de entonces materializaba los flujos completos, guardaba solo el estado final y no conectaba el presupuesto de comparación por FLOPs. La auditoría tenía supuestos del piloto. Estas brechas se siguen en [#13](https://github.com/estanislaomolina/information-guided-bpe/issues/13).

**Actualización de preparación al 20 de noviembre:** ya están implementados y comprobados los flujos por bloques, estados reanudables, evidencia opcional a igual cómputo y auditoría de la matriz con controles. Los tokenizadores finales de #30 se verificaron por hash; una fixture CPU de ocho celdas con los cuatro selectores reales de 32K conserva pesos/pérdidas al retomar entre procesos. El [notebook 21, secciones 13–14](../notebooks/21_runner_escala_memoria_y_reanudacion.ipynb), conserva comprobaciones, calibración corta BPE/información xl/32K con entradas finales, comandos y límites. Estanislao confirmó una GPU por persona y disponibilidad todo el día salvo mantenimiento; el reparto estable 3/3/2 sigue propuesto, sin inferir hardware idéntico entre personas.

**Decisiones posteriores de Estanislao:** aprobó una época completa por modelo sobre los mismos textos, conservar el modelo final y el primer checkpoint que alcance los FLOPs de BPE (declarar «no alcanzado» sin extrapolar cuando corresponda), y sesiones de hasta una hora con checkpoints cada 300 s y guardado cooperativo al detenerse. Decidió no imponer un máximo total obligatorio de horas-GPU: el equipo revisará el consumo real por sesión y decidirá la continuidad; se retira la propuesta de techo de 110 horas.

**Cierre de preparación del 21 de noviembre:** #13 verifica flujos completos y reanudación; diferencias finales de FLOPs información/BPE +0,0267724 %, BPE-A −0,0005325 %, dispersión −0,0070407 %. Bajo el encargo autónomo se adopta guarda de diseño del 1 %, distinta del margen de tokens del survey, y se informará el desvío real de cada corte. #31/#12 aceptan una cohorte de 60.762 documentos/111.662.507 bytes/30.939 grupos de tres fuentes, tras excluir Wikipedia y grupos contaminados frente a exposición histórica; no se ha abierto predictivamente. #33/#34/#35 completan preparación de capacidades y ByteSpan con evidencia CPU; no demuestran resultados finales. El protocolo y la matriz ejecutable son [protocolo-escala-principal.md](protocolo-escala-principal.md) y configs/scale_main_v1.json, con hashes congelados. Se adopta respaldo local fuera del scratch después de cada sesión, dos generaciones, sin asumir persistencia administrativa. Los comandos de #17 todavía no se ejecutaron; H4 #32 y evaluación final #18 siguen sus dependencias concretas.

**Entregable B:** manifiestos y auditoría de grupos, configuración nueva con rutas/valores reales, matriz de modelos, presupuesto y calibración. No crear una configuración aparentemente ejecutable con datos o tiempos inventados. Si ~100M no es viable, acordar un tamaño/presupuesto menor y documentar que cambia el alcance.

### Tarea C — Comprobar pertinencia de Scaffold+SA

Revisar antecedentes y especificar los componentes. En BPE/información existentes, medir frecuencia residual, uso del vocabulario, componentes intermedios y concentración entre grupos, usando train/desarrollo identificados. Contrastar intrínsecamente con la dispersión implementada cuando las entradas sean compatibles.

Scaffold apunta a intermediarios poco usados y SA a fusiones específicas de pocas fuentes. No sabemos todavía si explican nuestros resultados; son mecanismos candidatos. Una pieza rara no demuestra un embedding mal entrenado y una asociación con pérdida no identifica una causa. El diagnóstico debe mostrar qué intervención medible tendría la combinación, sin exigir encontrar un BPB favorable.

**Alcance inicial de vocabulario:** BPE, información y dispersión a 16K/32K ya construidos, sobre el mismo prefijo de train usado por sus tokenizadores y desarrollo identificado. Son seis tokenizadores existentes, sin otra búsqueda de parámetros ni modelos neuronales nuevos.

**Entregable C:** decisión de implementar o descartar la extensión, especificación y búsqueda de antecedentes. La novedad no está confirmada: SA ya propone regularización con eliminación de intermediarios, y Scaffold+BPE-Dropout ya fue publicado. Scaffold cambia la codificación; registrar explícitamente esa ampliación respecto del survey y de la comparación con codificación común antes de implementarla. Si se descarta, A y B continúan.

## 4. Segundo hito: ejecución principal y piloto secundario

### Prioridad 1 — Comparación original a mayor escala

Con A/B cerradas y recursos acordados, entrenar el régimen principal. El diseño del survey comprende **BPE e información con tres semillas cada uno, BPE-A y dispersión con una cada uno: ocho modelos grandes**. Las dos últimas reglas son controles exploratorios. ByteSpan se completa en el piloto de tokenizadores, como prevé el survey; no se convierte silenciosamente en otro brazo neuronal principal.

Mantener entre reglas los mismos textos y exposición a bytes, arquitectura, vocabulario, pretokenización y codificación comunes al método original, inicialización controlada y protocolo de evaluación. Usar el presupuesto final fijado, sin seleccionar retrospectivamente el mejor checkpoint. Preparar checkpoints que permitan también comparar al alcanzar los FLOPs de BPE y documentar la aproximación de cómputo.

El salto respecto del piloto puede cambiar capacidad y cantidad de datos. Por eso responde si el efecto persiste en un régimen mayor; sin controles adicionales no atribuye causalmente cualquier diferencia solo al tamaño del modelo. Evitar esa confusión en el paper.

**Cierre principal de desarrollo:** ocho corridas completas y auditadas, o una interrupción documentada; T1–T5 actualizadas; interpretación global, por categoría/documento y por costo. Un resultado nulo se reporta y no dispara otra grilla automática. La definición del test se cierra antes de abrirlo.

### Prioridad 2 — Piloto acotado de la extensión

Si C justifica continuar, implementar referencias pequeñas y después versión eficiente: BPE, Scaffold, SA adaptado y Scaffold+SA, conservando información/CV como comparador. Comprobar determinismo, reversibilidad, ahorro, cobertura UTF-8, recuperación de componentes y vocabulario activo/nodos internos. Código en `src/`; ejemplos y comprobaciones en notebooks, sin suite separada de tests.

Primero comparar tokenizadores a **16K piezas activas** sobre el mismo train, con presupuesto intrínseco fijado previamente. Si las propiedades y los recursos permiten pasar al piloto neuronal, analizar **cinco condiciones × tres semillas = quince modelos pequeños**: BPE, información, Scaffold, SA y combinación. Quince es la matriz de análisis; reutilizar modelos existentes solo tras verificar identidad completa del protocolo. Presupuestar las corridas realmente faltantes.

Este piloto puede avanzar durante la preparación/ejecución principal si hay capacidad disponible; no consume la GPU ni el presupuesto reservados a los ocho modelos grandes. Comparar la combinación con BPE, ambos componentes y nuestra regla original, con costos registrados. Un resultado desfavorable o redundante es un resultado de la extensión, no motivo para descartar la historia del proyecto.

**Cierre secundario:** una matriz acotada auditada y una decisión sobre si merece escala. No añadir otra búsqueda de α, órdenes o combinaciones hasta encontrar una ganadora.

## 5. Tercer hito: integración y evaluación final

Antes de abrir test, cerrar qué métodos, checkpoints, márgenes, capacidades e intervalos se reportarán. Mantener **información contra BPE como contraste confirmatorio principal único** mientras el survey siga vigente. Evaluar los requisitos pendientes de igual cómputo, BLiMP y reversión de cadenas, con sus controles y márgenes establecidos. Usar grupos nuevos, registrar la apertura y no ajustar nada con test.

La extensión solo pasa a modelos grandes si su aporte es interpretable, está implementada correctamente y tiene recursos adicionales aprobados en el equipo. No basta con que una media sea favorable. Si se quieren tres semillas de Scaffold, SA y combinación, agregarlas requiere **nueve modelos grandes**, además de los ocho principales; BPE e información se comparten únicamente bajo identidad de protocolo. Este costo es opcional y todavía no está presupuestado. Con menos semillas, declarar el alcance exploratorio y la mayor incertidumbre.

**Decisión cerrada antes del test:** incluir la extensión como análisis secundario fijado de antemano, o terminarla como estudio exploratorio de desarrollo. En el segundo caso su eventual validación futura necesitará otros grupos nuevos. No reabrir el test principal para elegir qué extensión conviene.

Si no hay recursos para escalar la combinación, el trabajo conserva la comparación original a mayor escala y el estudio acotado de complementariedad. Si tampoco es viable la escala original, acordar con los profesores una reducción explícita del alcance antes de presentar el piloto como evaluación final.

## 6. Un solo conjunto de tablas y una sola escritura

- **T1 — Segmentación:** compresión, CV de información, uso del vocabulario, cobertura por fuentes y costo. Identificar qué hipótesis mide cada indicador.
- **T2 — Desempeño:** comparación principal BPE/información y controles; extensión en un panel separado con condiciones compatibles. BPB menor significa mejor pérdida sobre los mismos bytes.
- **T3 — Dónde cambia:** categorías, soporte, contribuciones al ΔBPB global, distribución documental y ejemplos favorables/desfavorables/neutros. Tipos raros no equivale a entidades raras; completar detectores validados si se evalúa H4 completa.
- **T4 — Mecanismo:** relacionar información, segmentación, uso de piezas y fuentes con desempeño, separando asociación de causalidad y políticas de contexto.
- **T5 — Costo y capacidades:** exposición, FLOPs, tiempos y capacidades efectivamente evaluadas. Separar construcción, búsqueda, entrenamiento y evaluación.

Empezar ahora el borrador con método, evidencia existente y límites. Agregar resultados conforme se cierren hitos. OPUS, piloto Dolma, régimen mayor y extensión se identifican por separado; no se mezclan como réplicas equivalentes. Los intervalos que incluyen 1 no demuestran equivalencia.

## 7. Reparto del equipo y próximas decisiones

Asignar una responsable y una revisora a cada frente, con fecha y enlace a evidencia. No hay nombres ni fechas asignados todavía.

- **Frente A — Evidencia y evaluación:** entrega A (#11), reconstrucción de T1–T5, contexto, intervalos y escritura; participa en protocolo (#15) y evaluación final (#18).
- **Frente B — Datos y escala:** entrega B, corpus (#12), calibración/runner (#13) y ejecución principal (#17), con protocolo revisado en #15.
- **Frente C — Literatura y extensión:** pertinencia/especificación (#14) y piloto secundario si corresponde (#16); revisa con A propiedades y evaluación.

No son tres investigaciones independientes: trabajan sobre datos y medición acordados, entregan resultados al mismo pipeline y resuelven conjuntamente los cambios de alcance. Revisar semanalmente entregables y bloqueos; no usar cantidad de notebooks como indicador de avance.

### Primera reunión

- [ ] Asignar responsables, revisoras y fecha de las entregas A/B/C.
- [ ] Confirmar prioridad y recursos para la comparación original a mayor escala.
- [ ] Fijar el alcance finito del diagnóstico de contexto y del diagnóstico de vocabulario.
- [ ] Asignar auditoría del nuevo corpus, disponibilidad de GPU y calibración.
- [ ] Llevar al profesor el protocolo de escala y la extensión propuesta con sus diferencias de codificación.
- [ ] Acordar presupuesto principal y secundario antes de cualquier entrenamiento.
- [ ] Fijar un punto de decisión para continuar/descartar la extensión y otro antes de abrir test.

**Próxima entrega conjunta:** protocolo de escala BPE/información con datos y presupuesto verificables, medición definida y decisión justificada sobre el piloto de la combinación. Esto organiza el salto pendiente del notebook 18 y la continuación del 20, mientras permite desarrollar la nueva propuesta sin desplazar el objetivo original.

## 8. Qué se podrá concluir: escenarios y tablas (#27)

**Decisión operativa del 16 de noviembre de 2026.** Esta sección no agrega análisis al survey: fija, antes de entrenar los ocho modelos de #17 y de abrir test, qué se reporta en cada resultado posible. La propuesta fue revisada en #28 y se adopta definitivamente el 21/11/2026 con el protocolo congelado #15 y la política de contexto #11, antes de ejecutar #17. El encargo autónomo de Estanislao autoriza esta decisión; no se atribuye una aprobación humana adicional.

### 8.1. Escenarios y qué se reporta

| Resultado en test | Qué se afirma | Qué no se afirma |
|---|---|---|
| Límite superior del IC 95 % de la razón información/BPE menor que 1, la mejora se mantiene en el checkpoint a igual cómputo y se cumplen los tres márgenes | Mejora respaldada en este régimen (H3) | Que se deba al tamaño del modelo o que valga para otros corpus |
| IC menor que 1 con igual exposición a bytes, pero no a igual cómputo | No se reporta como mejora, según el survey; se informan ambos contrastes | Ventaja de la regla |
| Información no alcanza los FLOPs de BPE (`not_reached`) | El contraste a igual bytes ya le da a información, como mucho, el cómputo de BPE; se informa sin intervalo a igual cómputo | Un segundo contraste que no existe |
| El IC incluye 1 | Resultado no concluyente, con el efecto mínimo detectable de la tabla de diseño | Equivalencia entre reglas |
| Límite inferior del IC mayor que 1 | Información es peor que BPE en este régimen; H3 falsada aquí | Que la regla sea peor en general |
| Mejora en BPB pero falla un margen (tokens por byte ≥ 1,03, BLiMP ≤ −2 pp, reversión ≤ −3 pp) | Mejora predictiva con costo declarado; no cumple la pregunta completa del survey | Mejora sin degradación |
| Signos opuestos entre categorías o fuentes | Heterogeneidad descrita en T3, sin elegir la categoría favorable | H4 confirmada, salvo que estuviera fijada de antemano |
| Corridas interrumpidas o menos de tres semillas por regla | Alcance exploratorio, con las semillas disponibles y su incertidumbre | El contraste confirmatorio |
| Las fuentes reservadas no pasan la auditoría cruzada | Evaluación sobre grupos nuevos de las mismas fuentes, declarada como tal | Test de fuentes independientes |
| El régimen de ~100M no es viable en S004 | Reducción de alcance acordada con los profesores antes de entrenar | Que el piloto sea la evaluación final |

En todos los casos se reportan las tres semillas, el intervalo conservador y los controles BPE-A y dispersión como descriptivos (una semilla, sin intervalo).

### 8.2. Diseño de las tablas

Las columnas son las que ya produce `survey.pipeline.analyze`; lo nuevo es de qué corridas sale cada fila en el régimen principal.

| Tabla | Pregunta | Filas | Columnas principales | Origen | Hipótesis |
|---|---|---|---|---|---|
| T1 Segmentación | ¿Cómo segmenta cada regla? | Seis reglas × 16K/32K en el piloto de tokenizadores; cuatro reglas a 32K en el principal | tokens por byte, CV de información en desarrollo, piezas usadas, costo de construcción | Tokenizadores sobre el train nuevo (#12) | H1; margen de eficiencia |
| T2 Desempeño | ¿Información mejora el BPB frente a BPE? | Información, BPE-A y dispersión contra BPE; panel aparte para igual cómputo y para la extensión | BPB por regla, razón media, intervalos t, bootstrap y conservador, semillas, decisión | Ocho modelos de #17; test abierto una vez (#18) | H3 |
| T3 Dónde cambia | ¿En qué textos difieren? | Categorías numéricas, entidades poco frecuentes, otros idiomas, y fuentes | razón por categoría, soporte en bytes, contribución al ΔBPB global | Detectores de #18 sobre las pérdidas alineadas a bytes | H4 |
| T4 Mecanismo | ¿Por qué difieren? | Ver 8.3 | Ver 8.3 | Piloto, #11, #26 | H2 |
| T5 Costo y capacidades | ¿A qué costo? | Las cuatro reglas | bytes y FLOPs de entrenamiento, segundos, construcción del tokenizador, BLiMP, reversión | Recibos de #17 y evaluación de #18 | Márgenes de no inferioridad |

### 8.3. Qué falta para T4

Con cuatro reglas a un solo vocabulario, la correlación entre métricas del tokenizador y BPB que hoy calcula T4 tiene cuatro puntos: es descriptiva y no identifica un mecanismo. Para que la tabla diga algo se necesitan cuatro entradas, cada una con su tarea:

1. **H2:** CV de la pérdida por token de información contra BPE, con el mismo bootstrap que T2. Sale de las pérdidas por token de #17; falta implementarlo como fila de T4.
2. **Sensibilidad al contexto:** las dos políticas de evaluación de #11 lado a lado, para separar el efecto de la regla del efecto de las posiciones de ventana.
3. **Intervención en embeddings (#26):** cambio de BPB al perturbar piezas exclusivas de cada regla frente a piezas compartidas de igual frecuencia. Es la única entrada que interviene en vez de asociar.
4. **Uso de piezas y fuentes:** frecuencia residual y concentración por fuente (#14), solo si la extensión sigue.

Las entradas 1 y 2 son parte del principal; 3 y 4 son secundarias y se reportan aunque el resultado sea nulo.

## Fuentes, registro y temas secundarios

- [Scaffold-BPE: método y experimentos](https://arxiv.org/html/2404.17808v3), [repositorio consultado](https://github.com/Aaron-LHR/Scaffold-BPE).
- [SA-BPE: publicación](https://aclanthology.org/2026.acl-long.1812/), [método completo](https://arxiv.org/html/2604.14053v1), [código oficial](https://github.com/pchizhov/sa-bpe).
- Fuentes del proyecto: notebooks 01–20, configuraciones vigentes y artefactos identificados. La cuenta de escala usa `survey.scale.parameter_counts`, `MODEL_LADDER['xl']` y bytes/token de `configs/scale_dolma_gpu_v1.json`; es planificación, no un entrenamiento nuevo.

Aplicación queda como posibilidad posterior con pregunta y presupuesto propios. El análisis de embeddings pasó a ser un pedido de los profesores posterior a este plan: se sigue en #26 como tarea secundaria que no bloquea estos hitos. Ya existe control de inicialización por pieza y el modelo comparte pesos de entrada/salida.

**Decisión operativa #41 (21/11/2026): postergar la aplicación.** Usuario potencial: equipo investigador y personas que inspeccionen segmentaciones; una demostración podría mostrar piezas y costos, pero no demostraría utilidad predictiva. No hay todavía una tarea externa, evidencia de beneficio ni recursos propios que justifiquen construirla durante la preparación principal. Se cierra la decisión de alcance, no una aplicación implementada: no se crea código de producto, no se asigna costo de ejecución y no bloquea #13/#31/#15/#17. Reconsiderar después de #17/#18 únicamente con problema/usuario concretos y presupuesto separado; si se propone utilidad, fijar antes una métrica de la tarea real, sin confundir una visualización con evaluación científica. Esta postergación no cambia los entregables del survey.

Registrar configuración, hashes, versiones, semillas, exposición y costos. Corpus, checkpoints y ejemplos quedan locales. Revisar salidas e interpretaciones al ejecutar notebooks. Este registro de planificación no inicia entrenamientos; las ejecuciones posteriores se identifican por fecha en los notebooks y traspasos. El PDF anterior es histórico y no incorpora automáticamente este Markdown.

### Traspaso de insumos — 13 de noviembre de 2026

Se publican [hashes e inventario del piloto](datos/dolma_pilot_handoff.json) y una [copia estructurada de los 42 resultados GPU](datos/dolma_gpu_results.json), cuyas claves son las rutas originales de cada `result.json`. Los tres JSONL coinciden con el manifest original y con los hashes de train/desarrollo de las corridas. Los tokenizadores BPE/información/dispersión a 16K/32K, las pérdidas y los seis checkpoints 32K/×1 están disponibles en la máquina de Estanislao; los ZIP para compartir quedan en `outputs/traspaso_dolma_v1/`, fuera de Git. El inventario registra sus hashes, tamaños y miembros. No se reejecutaron modelos ni notebooks; estas comprobaciones verifican integridad, no sustituyen una auditoría científica. No se certificó una transferencia a otra máquina.

La adaptación del runner sigue tomada en #13, rama `feat/scale-runner-compute`; este traspaso no modifica sus archivos. Según aclaración del usuario, la GPU está disponible durante todo el día salvo los horarios de mantenimiento; el margen de las 07:00 del script existente quedó desactualizado y no es una restricción estricta de uso. Falta confirmar con el laboratorio recursos actuales, horarios concretos de mantenimiento y uso compartido. El entorno histórico del piloto registra RTX 4090 y PyTorch `2.5.1+cu124`; no certifica la situación actual de S004. Política de igual cómputo, presupuesto de datos de #12, responsables de #11/#12/#14 y revisión del PR de #13 siguen pendientes de acuerdo. Este agregado posterior al PDF del 12 de noviembre está disponible en el Markdown; el PDF aún no incorpora este traspaso.


### Traspaso de preparación — 21 de noviembre de 2026

Se cerró preparación/aceptación en #13→#31→#15, con evidencia de capacidades/ByteSpan y contratos de tablas. La implementación se publica en PRs apilados #59–#65 y el avance de escritura posterior; no se fusiona main ni se ejecutan las ocho corridas. La versión integrada revisable está en la rama docs/preparation-evidence-update; las dependencias y estados precisos se mantienen en #10. Los rótulos pendientes del traspaso del13/11 describen aquel momento, no reemplazan el protocolo actual.

Nuevo paquete **local** para subida manual a Drive: outputs/handoff_preparation_20261121/preparacion_y_reservas_20261121.zip (246.548.916 bytes, 53 miembros). [Recibo versionado](datos/handoff_preparation_20261121.json): SHA del ZIP y de todos los miembros, comprobados tras extraerlos lógicamente del archivo. Contiene prefijos reservados autorizados, cohorte aceptada, plantillas/predicciones H4 separadas, tokenizadores ByteSpan y recibos/tablas pequeñas de CPU. No contiene el corpus principal, checkpoints, índices SQLite, caché pickle ni entornos. No se afirma subida a Drive: uploaded_to_drive=false. Conservarlo junto al snapshot principal ya descargado y los artefactos anteriores; extraer conservando rutas en un checkout del proyecto y comprobar hashes antes de sobrescribir datos existentes.

Pendientes científicos concretos: #32 necesita anotaciones independientes de los64extractos de desarrollo, calidad real de NER/LID y frecuencia/política de entidades en train completo; #17 ejecuta los ocho modelos cuando se dé el encargo de GPU; #18 registra apertura predictiva y evalúa sin reajustar; #40 integra esos resultados en el manuscrito final. #14/#16/#39 Scaffold+SA están excluidas del encargo actual. No hay procesos de entrenamiento principal lanzados ni conexión SSH abierta por esta preparación.


**Continuación H4 del 21/11 (#67):** se midió gold humano externo de desarrollo, conservando el fallo de NER (precisión/recall por byte0,727368/0,506552) y el diagnóstico limitado de LID (0,998919/0,989285 en siete idiomas). No se validó Dolma mixto. Se detuvo cooperativamente el conteo CPU tras56.320documentos y se verificó checkpoint/lock; no queda corriendo ni corresponde reanudar antes de decidir NER con calidad in-domain. El evaluador de anotaciones exige plantilla original y procedencia/revisión; gold_reviewed.jsonl aún no existe. El avance no cierra #32 ni resultados principales.

Paquete local complementario para Drive manual: outputs/handoff_h4_validation_20261121/h4_validacion_y_checkpoint_parcial_20261121.zip (41.295.867bytes,21miembros), [recibo y SHA verificados](datos/handoff_h4_validation_20261121.json). Conservar también el paquete de246.548.916bytes anterior: este complemento contiene referencias públicas, métricas externas y el SQLite parcial detenido; no repite corpus/checkpoints de LMs. uploaded_to_drive=false en ambos. El archivo original FLORES incluye devtest comprimido, que no se extrajo ni evaluó.
