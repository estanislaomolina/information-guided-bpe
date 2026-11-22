# Borrador del paper: método, evidencia y límites

**Estado:** borrador de integración (#40), actualizado el 21 de noviembre de 2026. Incorpora método congelado, resultados históricos reconstruidos, comparación intrínseca ByteSpan y pilotos de capacidades CPU. No contiene resultados de los ocho modelos principales ni evaluación predictiva final, todavía no ejecutados. Las cifras nuevas remiten a recibos pequeños en docs/datos y a las secciones ejecutadas de notebooks 21/27/32/33. El [survey](propuesta/Survey_NLP_formato_ACL.pdf) continúa siendo la propuesta vigente.

**Argumento único (plan §1).** Estudiamos cómo la selección de fusiones de BPE cambia el aprendizaje y la eficiencia. La regla de información busca repartir más uniformemente la información por token; sus resultados predictivos son hasta ahora heterogéneos. El paper se escribe como una investigación de **mecanismos y límites**, no como la afirmación de una mejora.

---

## Resumen (borrador)

La segmentación de BPE no considera cuán predecible es el fragmento que fusiona. Proponemos modificar solo la selección de fusiones: entre los pares cuyo ahorro de tokens es cercano al máximo, elegir el que deja más uniforme la distribución de información entre tokens, conservando pretokenización y codificación. En modelos pequeños, la regla reduce a veces la variación de la información por token, pero esa reducción no se traduce de forma consistente en menor BPB: la ganancia más clara aparece en un dominio e idioma y se debilita al replicar con más semillas; en un piloto con Dolma, ninguno de siete contrastes respalda una mejora global, y la ventaja media de una condición se concentra en números y tipos raros a costa del resto. **[PENDIENTE: resultado de la comparación a ~100M con evaluación independiente, capacidades y costos.]**

## 1. Introducción

- Problema: una mayor compresión puede abaratar el cómputo pero no garantiza mejor desempeño (survey §1). BPE fusiona el par más frecuente sin medir la predictibilidad del resultado.
- Hipótesis de partida: densidad de información uniforme (UID). Para un modelo ideal, por la regla de la cadena, la segmentación no altera la probabilidad asignada; los modelos reales tienen capacidad, datos y cómputo limitados, y la segmentación determina qué fragmentos reciben representación propia. Si una distribución más uniforme aprovecha mejor esos recursos es una pregunta empírica.
- Cuatro hipótesis falsables (survey §1): **H1** menor CV de la información por token que BPE en textos no vistos; **H2** esa reducción se traslada a menor CV de la pérdida por token; **H3** con igual exposición a bytes, menor BPB que BPE; **H4** las diferencias se concentran en números, entidades poco frecuentes y fragmentos en otros idiomas.
- Advertencia que el paper debe mantener: una distribución más uniforme no implica necesariamente un mejor modelo (Cognetta et al., 2024), y una ventaja podría deberse a comprimir menos; el diseño incluye controles para separarlo.
- Contribuciones que **sí** pueden sostenerse con la evidencia actual: (i) un motor de selección de fusiones equivalente a la referencia que llega a 16K/32K; (ii) un protocolo con controles (BPE-A, dispersión, aleatorio) y evaluación a igual exposición de bytes; (iii) un diagnóstico de dónde cambia el comportamiento; (iv) evidencia de que reducir el CV de la información no basta para mejorar BPB en modelos pequeños. **[PENDIENTE: si hay contribución empírica a ~100M.]**

## 2. Método

**Filtro por ahorro.** Sea A(c) la cantidad de tokens que elimina fusionar el par c, contando ocurrencias sin superposición, y A_max el mayor ahorro disponible. Los candidatos admisibles son C_α = {c : A(c) ≥ α·A_max}, con 0 < α ≤ 1. Como BPE cuenta ocurrencias superpuestas (en `aaaa`, `a+a` aparece tres veces pero elimina dos posiciones), se usan dos referencias: BPE y **BPE-A**, que elige siempre el par de mayor A(c).

**Señal de información.** Un modelo de n-gramas de bytes asigna a cada byte su sorpresa en contexto. Para no subestimar la sorpresa de lo memorizado se entrena un modelo en cada mitad del corpus y se evalúa cada mitad con el de la otra. Para conservar el conteo por tipos que hace eficiente a BPE, a cada byte de un tipo se le asigna la media de su sorpresa sobre todas las ocurrencias del tipo. La información I(t) de un token es la suma de las sorpresas de sus bytes.

**Regla.** Con n tokens, S₁ = Σ I(t) y S₂ = Σ I(t)², el coeficiente de variación cumple CV² = n·S₂/S₁² − 1. Cada ocurrencia fusionada de a y b mantiene S₁, reduce n en uno y aumenta S₂ en 2·I(a)·I(b). Como S₁ es constante, elegir el candidato admisible que deja menor CV equivale a c* = argmin_{c∈C_α} (S₂ + 2P(c))·(n − A(c)), con P(c) = Σ I(a)·I(b) sobre las ocurrencias fusionables. Usar la sorpresa media por tipo hace de P(c) una aproximación cuyo error se mide en el piloto con sorpresas por ocurrencia (notebook 09, error por tipos). La optimización es local, de modo que su efecto se evalúa sobre textos no vistos.

**Baseline y controles.** *Dispersión* (el candidato admisible más repartido entre grupos de documentos; cercana a SA-BPE pero no equivalente) y una regla *aleatoria* dentro de C_α. Notebook 10: ablación de cohesión predictiva dentro de BPE.

**Propiedades verificadas (notebooks 01–03, 12, 15).** Ahorro sin superposición, reversibilidad y determinismo. El motor incremental produce las mismas fusiones que la referencia lenta (144 comparaciones sintéticas) y el piloto real alcanza 16K y 32K con seis reglas y tres controles aleatorios; la reversibilidad se verificó en los artefactos de 32K.

**Pretokenización y codificación.** Se conservan comunes entre variantes. La decisión para nuevos pilotos Dolma es `gpt2` (notebook 13, comparación real OPUS/Dolma). Con ella la regla no fusiona expresiones de varias palabras; queda como extensión.

## 3. Datos y protocolo experimental

- **Historia del desarrollo (OPUS / libros y noticias, inglés/español, modelos `xs`).** Notebooks 05–11: de la primera comparación de 24 modelos a 168 modelos evaluados, con desarrollo y reserva, control de inicialización por identidad de pieza (72 modelos) y réplica con seis semillas (84 modelos nuevos). Las reservas ya consultadas no recuperan independencia.
- **Piloto Dolma v1.7 (inglés).** Notebooks 13, 15, 18, 20: documentos relacionados agrupados antes de dividir, deduplicación, 40 tokenizadores hasta 32K y **42 modelos pequeños** entrenados en GPU (cinco vocabularios y una extensión de datos ×2/×4, tres semillas, Transformer `xs` de 2 capas y 128 de contexto). Auditoría de firmas, hashes de entradas/código/checkpoints y cobertura de bytes antes de analizar.
- **Corpus principal (preparado, notebook 25).** 144 prefijos elegidos por hash; train de 7.773.977.386 bytes en 2.675.983 documentos y 1.182.504 grupos; dos desarrollos de 64 MiB; sin copias exactas, hosts ni grupos compartidos entre particiones. La cohorte externa ya fue auditada contra el principal y seis particiones Dolma históricas (#31): 60.762 documentos, 111.662.507 bytes y 30.939 grupos de pes2o/StackExchange/MegaWika; Wikipedia fue excluida por host histórico compartido. El cruce posterior detectó cero coincidencias exactas/aproximadas/host, sin certificar ausencia de paráfrasis ni representatividad. El texto se abrió para integridad, no para pérdidas predictivas (docs/datos/dolma_final_accepted_v1_manifest.json).
- **Régimen principal congelado, sin ejecutar.** `xl` con vocabulario 32K: 110.532.864 parámetros totales (84.973.056 no embebidos). La estimación de ~7,24 GiB de texto único usa una heurística de 20 tokens por parámetro no embebido y 4,574 bytes/token del piloto; es planificación, no un umbral empírico. Una época completa, contexto512, batch8, FP32, misma inicialización por piezas y seeds0/1/2 para BPE/información; BPE-A/dispersión seed0, ocho modelos. Final e igual cómputo se reportan por separado, sin extender controles que no alcancen el presupuesto. Detalle y configuración ejecutable en el [protocolo](protocolo-escala-principal.md).
- **Evaluación.** BPB (menor es mejor, mismos bytes); razón de totales; bootstrap cruzado e IC t entre semillas con intervalo conservador (notebook 17). Ventanas consecutivas de 512 tokens como principal xl, distintas de 128del piloto; sensibilidad predeclarada 128/256 bytes, muestreo por hash hasta 64 documentos de desarrollo y límites explícitos (notebook22 y protocolo).
- **Criterios de decisión (survey §3, sin cambios).**
  - La comparación confirmatoria es única: información contra BPE en BPB sobre test con igual exposición a bytes (H3). La mejora se considera respaldada si el límite superior del IC 95 % de la razón información/BPE es menor que 1.
  - La comparación se repite en el checkpoint en que información alcanza los FLOPs de BPE; si ahí la mejora desaparece, no se reporta como mejora.
  - No inferioridad exigida: razón de tokens por byte información/BPE menor que 1,03, diferencia de exactitud en BLiMP mayor que −2 pp y diferencia en reversión de cadenas mayor que −3 pp, tras un ajuste breve idéntico.
  - H2 (CV de la pérdida por token) y H4 (BPB desagregado en números, entidades poco frecuentes y otros idiomas sobre test) son análisis secundarios.
  - El survey pide bootstrap jerárquico sobre semillas y documentos. El intervalo conservador que combina bootstrap cruzado e IC t entre semillas es una **decisión operativa** del protocolo (notebook 17), no un cambio del criterio.
- Reglas de higiene: no usar test para seleccionar hiperparámetros; α y orden de señal solo con train y desarrollo; selección final de #30: orden 5 y α=0,8 sobre  33.553.352 bytes train/4.193.602signal_dev, sin test. Esa T1 es descriptiva de selección, no confirmación independiente H1 (docs/datos/tokenizers_main_v1_results.json).

## 4. Resultados disponibles

### 4.1 Modelos pequeños en libros y noticias (notebooks 08–11) — desarrollo, exploratorio

- La mejora de información frente a BPE se reproduce en noticias/inglés con inicialización por pieza, **pero los controles aleatorios tienen mejor promedio** (nb 08, 72 modelos).
- En noticias/español y libros/inglés, reducir el CV no mejora BPB; en libros/español el empate es compatible con las mismas fronteras (nb 08). El filtro por ahorro casi anula la libertad de elección en libros/español (nb 09).
- La ablación de cohesión muestra un indicio favorable solo en libros/inglés (mejora media frente a BPE de 0,367 %, sensible a la semilla), que **se debilita en la réplica**: las tres semillas nuevas son desfavorables (nb 10 → nb 11).
- Con seis semillas y 168 modelos, la mejora de información queda **localizada e inestable**: persiste en promedio en noticias/inglés pero su diferencia frente a BPE-A es pequeña y hay controles aleatorios con mejores promedios; en noticias/español la degradación es consistente (nb 11). No se observa una ventaja general ni se identifica causalmente un beneficio de uniformar información.

### 4.2 Piloto Dolma (notebooks 18, 20, 22, 26)

- Más datos reducen BPB en ambas reglas. **Ninguno de los siete contrastes exploratorios respalda una mejora de información con el intervalo conservador** (nb 18). Esto no prueba equivalencia ni descarta efectos menores. Razones de BPB información/BPE (media de tres semillas, calculadas de `docs/datos/dolma_gpu_results.json`): 0,9996 (512; combina la semilla 0 de la corrida smoke con las semillas 1-2 del barrido, como el notebook 18), 0,9987 (2K), 1,0013 (8K), 1,0007 (8K/×2), 0,9991 (8K/×4), 1,0053 (16K) y 1,0009 (32K).
- **H2.** Las razones de CV de la pérdida por token información/BPE están entre 0,996 y 1,005; ningún IC t entre semillas queda por debajo de 1, y en 8K/×2 queda por encima (nb 26). El CV bajo con BPB peor (16K) repite la desconexión de los notebooks 08–11.
- **Dónde cambia (H4 parcial, nb 20).** En 8K/×4 la pequeña ventaja media se concentra en números y tipos raros y compensa un deterioro del resto, con intervalos amplios; en 32K, tipos raros explica buena parte del deterioro medio; en 16K predomina el resto. Se reconstruyen 28 contrastes y se eligen 63 fragmentos por hash en 21 casos (nueve documentos).
- **Límite de atribución.** En 62 de los 63 fragmentos las piezas locales coinciden y en los 63 cambian las posiciones de ventana: los ejemplos **no aíslan una ventaja causal de fusiones locales** y no son una frecuencia estimada para todo el corpus.
- **Contexto (nb 22, 32K/×1, seis checkpoints, 64 documentos).** La razón global casi no cambia entre políticas (1,0010 / 1,0009 / 1,0011) y los intervalos conservadores incluyen 1; por documento, igualar el contexto reduce cerca de un tercio la magnitud típica de las diferencias.
- **Tokenizadores (nb 15).** A 16K/32K información tiene muchos candidatos para elegir, pero su diferencia de CV y compresión frente a BPE es pequeña; no se infiere mejora neuronal de esas métricas.

### 4.3 Preparación actual e intrínseca (21/11/2026)

ByteSpan se construyó a 16K/32K sobre los mismos textos/señal que los tokenizadores finales de #30. En los 1.421 documentos signal_dev produce 1.253.844/1.219.673 tokens, razones frente a BPE 1,271606/1,313921 y CV de información 0,613813/0,621022. Reversibilidad y construcción determinista verificadas (notebook 32 §8, docs/datos/bytespan_main_v1_results.json). Cambia la codificación y usa un adaptador aproximado declarado: no se atribuye causalidad a la regla ni se presenta como reproducción del Transformer de bytes original. No se entrenaron modelos ByteSpan.

BLiMP oficial está fijado por commit/hash/licencia (67.000 pares/67 paradigmas); siete pares idénticos se preservan con empate 0,5. Se verificó puntuación con probabilidades conocidas y seis checkpoints xs sobre ejemplos sintéticos, y cobertura de tokenización oficial (máximo 32 tokens, cero exclusiones). No se puntuó predictivamente BLiMP oficial. El azar aleatorio por pares es 0,5; el control por cantidad de tokens es un prior de longitud separado.

Reversión V1 no aprendió la tarea (BPE 0/2/0% de exactitud dev). Una única revisión predeclarada separó caracteres con espacios, manteniendo familias, semillas y 300 actualizaciones: V2 BPE 100/92/100%, controles permutados 0 %, información 84/100/96%. Cada semilla BPE supera claramente su control en desarrollo; la diferencia media información−BPE es −4 pp y el IC conservador [−33,812;25,812] pp, por lo que **no demuestra no inferioridad**. Es una tarea restringida de 4 símbolos y longitudes 3–6; test de 200 familias no puntuado, generalización de longitud/Unicode exploratoria pendiente. Resultados de preparación en notebook 27 §10 y docs/datos/reversal_preparation_v{1,2}_results.json, distintos de capacidades finales xl.

La reconstrucción de contratos/tablas produjo 113.376 filas históricas y 16 filas intrínsecas actuales, sin reentrenar (notebook 33 §3; docs/datos/results_contract_v1_summary.json). T4 ahora separa experimento, idioma, arquitectura, presupuesto de datos y política. La asociación entre CV de pérdida y BPB en el régimen xs/8 MiB es débil (Spearman 0,1030 en 10 puntos descriptivos); variar vocabulario altera parámetros embebidos, y no identifica un mecanismo causal. H2 agregada tiene incertidumbre entre semillas; sin momentos por grupos no incluye ese nivel de variación.

**Validación externa de detectores H4 (continuación del 21/11).** Con gold humano de desarrollo WNUT-17 (1.009 ejemplos), NER obtiene precisión/recall por byte 0,727368/0,506552 y F1 0,597202: no supera el piso operativo predeclarado de 0,8/0,8. En FLORES-200 dev (6.979 oraciones, siete idiomas), el detector de rangos de idioma obtiene 0,998919/0,989285 y F1 0,994079; hay 77 abstenciones cortas en chino. Estos resultados externos no validan todas las etiquetas ni los fragmentos mixtos de Dolma. No se ajustaron umbrales para aprobar. Se detuvo el conteo NER full-train en 56.320 documentos/164.229.138 bytes al observar la calidad insuficiente, conservando DB y reanudación; no es frecuencia completa ni anotación gold. Fuentes: notebook 26; docs/datos/h4_reference_validation_v1_results.json y h4_entity_frequency_partial_v1.json.

**Calidad de desarrollo en Dolma (22/11, #32).** La muestra de 64 documentos tiene gold (788 menciones, 8.929 bytes de entidad; SHA `cad2b626…`). La anotación es manual; la revisión fue asistida por un modelo de lenguaje y supervisada por una revisora (`review_method=llm_assisted_supervised_by_reviewer`). No es revisión manual independiente, y el cambio de método está pendiente de aceptación del equipo. Puntuado en Linux x86_64 con el scorer sin cambios: NER por byte P/R/F1 0,777931/0,818793/0,797839, sin pasar la precisión mínima de 0,8. LID sin positivos gold en la muestra: recall/F1 indefinidos y 1.490 bytes falsos positivos. Es un diagnóstico de desarrollo: no se aceptan detectores por estos resultados ni se bajó el piso.

**Procedimiento T3 de H4 (preparado, sin datos reales).**
- `categories.h4_detector_set` aplica la prioridad congelada `numbers` > `rare_entities` > `foreign_language` > `other` y rechaza detectores sin validación aceptada.
- `categories.delta_bpb_by_category` descompone ΔBPB en contribuciones (B_c/B)·ΔBPB_c que lo reconstruyen exactamente. Exige los mismos bytes por categoría entre reglas, verificados por identidad de documento y posición y no solo por conteo; `t3_seed_summary` exige además las mismas categorías y bytes en todas las semillas.
- Verificado solo con fixtures sintéticos (notebook 26, sección «Procedimiento T3 para H4»). No hay resultados H4 de modelos principales.

### 4.4 Resultados que faltan **[PENDIENTE]**

- Ocho modelos principales y sus comparaciones a igual exposición/cómputo: #17, con configuración ya congelada en #15.
- Evaluación predictiva de la cohorte independiente y capacidades oficiales/finales, una única apertura registrada: #18 después de #17.
- H4 completa: #32 ya tiene preparación CPU con NER/LID reales, versiones/SHA y 64 extractos de desarrollo ciegos (notebook 26; docs/datos/h4_real_model_preparation_v1_manifest.json). Ya tiene calidad externa medida: NER no pasa el piso en WNUT17; LID alta en FLORES200. Tiene gold de Dolma puntuado: NER no pasa la precisión mínima y LID no es evaluable sin positivos. También tiene el procedimiento T3 verificado con fixtures. Faltan aceptar el método de revisión, decidir sobre NER y la categoría de idioma, y la frecuencia de entidades en train completo. Las categorías históricas son parciales.
- T1–T5 principales finales: consumidores y tablas disponibles completados en #36; filas principales dependen de #17/#18. Un faltante es no ejecutado/null, nunca cero.
- El manuscrito final #40 y sus conclusiones requieren esos resultados; este borrador permanece abierto.

## 5. Costo y capacidades (T5)

Medidos hasta ahora: exposición a bytes y FLOPs/tiempos de los 42 modelos pequeños (nb 18); infraestructura de codificación por bloques, reanudación exacta y comparación a igual cómputo, ejecutada en CPU (nb 21 y 23). Se separan construcción, búsqueda, entrenamiento y evaluación. **[PENDIENTE: costos del régimen principal y capacidades efectivamente evaluadas.]** La calibración corta xl/32K con tokenizadores finales sí se ejecutó previamente en RTX4090: 600 pasos por regla (100 calentamiento/500  medidos), aproximadamente 44.711/44.364 posiciones/s y pico asignado 5,542 GiB (notebook 21 §14). No es velocidad sostenida ni costo del experimento principal. Los flujos completos se prepararon en CPU y verificaron (~13,85 GB compartibles); el máximo desvío final de FLOPs es +0,0267724%, por debajo de la guarda de diseño del 1 % adoptada. Las ~89,54 h-GPU eran una proyección histórica, no presupuesto ni gasto observado. Sesiones de 1 h/checkpoint cada 300 s y respaldo externo, sin techo total obligatorio de horas. Reversión V1/V2 consumió 162,831/274,650 s de CPU; ByteSpan incluye costos e intentos fallidos del harness en su recibo. No se mezclan preparación, entrenamiento, evaluación y respaldo.

## 6. Extensión secundaria: Scaffold-BPE + SA-BPE (no ejecutada)

Pregunta: ¿controlar el uso residual de las piezas y su concentración entre fuentes aporta algo distinto de uniformar información? Es un piloto acotado con decisión propia, **no** una condición de la comparación principal. Antecedentes: Scaffold-BPE (AAAI 2025) y SA-BPE (ACL 2026); Scaffold+BPE-Dropout ya fue publicado y SA propone eliminación de intermediarios, así que la novedad **no está confirmada** (plan, registro de búsqueda del 12 de noviembre). Scaffold cambia la codificación, algo que `SurveyBPE` no soporta con solo otra función de selección: ese cambio de alcance debe declararse. Si C justifica continuar, la matriz es cinco condiciones × tres semillas = quince modelos pequeños. **Diagnóstico de #14 (PR #68, ejecutado; pendiente de revisión e integración).**
- Muestra: 32 MiB del corpus de ensayo, BPE a 32K.
- Andamios: 8,74 % del vocabulario aprendido y 0,34 % de los tokens de desarrollo. Superan el criterio fijado antes de medir solo por el lado del vocabulario.
- Piezas de un solo grupo (SA adaptado): 1,66 % / 0,009 %. No superan los umbrales.
- Con la regla de información, los andamios son el 20,5 % del vocabulario, y el 78 % de sus piezas exclusivas son andamios. Esto es una asociación y no anticipa BPB.
- La recomendación del PR es pilotear solo Scaffold (o Scaffold+información) y descartar SA en este corpus. **[PENDIENTE: decisión del equipo en #16.]**

No debe afectar el relato principal si se descarta.

## 6b. Trabajo relacionado (según el survey; ampliar solo con fuentes primarias)

- **Subpalabras.** La tokenización por subpalabras se consolidó con BPE y SentencePiece (Sennrich et al., 2016; Kudo y Richardson, 2018). El algoritmo y el tamaño del vocabulario afectan costo y desempeño (Ali et al., 2024; Tao et al., 2024), y comprimir más no garantiza mejor desempeño (Schmidt et al., 2024).
- **Variantes del criterio de BPE.**
  - Eliminar tokens intermedios: Chizhov et al., 2024; Scaffold-BPE, Lian et al., 2025.
  - Fusionar entre palabras: SuperBPE, Liu et al., 2025.
  - Equilibrar la compresión entre idiomas: Foroutan et al., 2025.
  - SA-BPE (Chizhov et al., 2026), antecedente de nuestra señal de dispersión junto con Gries (2008), prioriza piezas de más repositorios de código. No evalúa lenguaje natural ni calidad de modelado.
- **Información.**
  - UID: Levy y Jaeger, 2007; Meister et al., 2021.
  - Zouhar et al. (2023) usan la uniformidad de frecuencias como predictor. Cognetta et al. (2024) muestran que esa medida puede mejorar mientras el modelo empeora.
  - ByteSpan (Goriely et al., 2025), el antecedente más cercano, construye el vocabulario a partir de la sorpresa de un modelo de bytes. Aquí se conserva la construcción incremental de BPE y la sorpresa solo decide qué par fusionar.
- **Revisión de referencias (21/11/2026).**
  - Verificada contra la fuente primaria: Chizhov et al. 2026, ACL 2026 long 1812, páginas 39053–39073.
  - A corregir al componer el manuscrito: Tao et al. aparece como «NeurIPS 38»; 38 es el número de la edición del congreso, y el volumen de *Advances in NeurIPS* 2024 debe confirmarse (por convención, 37).
  - Las demás citas se transcriben del survey sin una nueva verificación primaria.
  - **Discrepancia con el survey.** El survey cita KenLM (Heafield, 2011) para la señal, pero `src/information_guided_bpe/information.py` implementa un modelo de n-gramas de bytes propio (add-0.5 con interpolación recursiva) y declara que no es KenLM ni Kneser–Ney. El manuscrito debe describir el modelo implementado y no atribuirlo a KenLM.

## 7. Discusión y límites (obligatorios en el paper)

1. **Todo lo observado es exploratorio y de desarrollo.** Sin ajuste por multiplicidad; los modelos son pequeños (`xs`, 2 capas) y el aumento de vocabulario o datos con `xs` no equivale a estudiar ~100M de parámetros.
2. **Resultado mixto.** No se observa una ventaja general; la ganancia aislada se debilita al replicar; los controles aleatorios compiten con la regla. No se afirma que uniformar información cause ni explique mejoras.
3. **Intervalos que incluyen 1 no demuestran equivalencia.** Con tres semillas el IC t es ancho y el bootstrap subestima la variabilidad entre semillas (nb 17).
4. **Independencia.** Las reservas históricas abiertas no son test; la cohorte externa actual sí tiene cruce limitado documentado, pero MinHash es aproximado y los prefijos acotados no garantizan ausencia global de copias/paráfrasis. El registro distingue lectura de integridad de uso predictivo; no se vuelve a sellar exposición histórica.
5. **Atribución local.** Las diferencias por documento mezclan efecto de la regla y de la ventana de contexto (nb 20, 22).
6. **CV de la pérdida y categorías dependen de la segmentación.** «Tipos raros» no equivale a entidades raras; H4 completa necesita detectores validados.
7. **El salto de escala cambia varias cosas a la vez** (capacidad y cantidad de datos). Sin controles adicionales, una diferencia en ~100M no se atribuye causalmente solo al tamaño del modelo.
8. **El código y los corpus.** Los datos y checkpoints no se distribuyen en Git; la licencia del código está pendiente. El corpus Dolma se rige por ODC-BY 1.0 y los términos de las fuentes originales.

## 8. Mapa de evidencia → secciones

| Sección del paper | Notebooks | Tablas |
| --- | --- | --- |
| Método y propiedades | 01–03, 09, 12, 15 | T1 |
| Datos y protocolo | 07, 13, 16, 21–25, 27 | — |
| Resultados libros/noticias | 05–11, 17 | T2, T4 |
| Resultados Dolma, H2 | 18, 22, 26 | T2 |
| Dónde cambia (H4) | 14, 19, 20, 26 | T3 |
| Costo y capacidades de preparación | 18, 21, 23, 27 | T5 |
| ByteSpan y reconstrucción de tablas | 32, 33 | T1–T5 disponibles |

## 9. Siguiente paso de redacción

1. Mantener este borrador y el índice docs/datos/current_evidence_v1.json como fuentes de escritura; no crear guías paralelas ni modificar la propuesta para simular un manuscrito final.
2. Reemplazar cada **[PENDIENTE]** únicamente con salidas auditadas; mientras no existan, el texto debe seguir diciendo que están pendientes.
3. **Revisión cruzada del 21/11.** Se recalcularon contra los recibos de docs/datos:
   - las siete razones de BPB del piloto Dolma;
   - las cifras de ByteSpan, reversión V1/V2, validación H4 y conteo parcial;
   - los tamaños del corpus principal y de la cohorte externa;
   - parámetros xl, desvío de FLOPs, BLiMP y el número de filas reconstruidas.

   Coinciden. Se agregaron criterios y márgenes del survey, trabajo relacionado y el estado de #14. Antes de circulación externa: volver a revisar las cifras contra sus recibos/notebooks. La actualización 21/11 reconstruye tablas históricas y registra preparación, sin reejecutar los notebooks 06–25 ni alterar checkpoints. Integrar resultados de #17/#18 solo tras auditoría; #40 no se cierra con esta preparación.
