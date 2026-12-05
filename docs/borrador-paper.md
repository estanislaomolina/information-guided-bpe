# Borrador del paper: método, evidencia y límites

**Estado.** Borrador de integración (#40), actualizado el 1 de diciembre de 2026. Incluye la evaluación independiente de los ocho modelos principales, los resultados de desarrollo y los pilotos separados. El [survey](propuesta/Survey_NLP_formato_ACL.pdf) conserva el protocolo de referencia.

**Argumento único (plan §1).** Estudiamos cómo la selección de fusiones de BPE cambia el aprendizaje y la eficiencia. La regla de información busca repartir más uniformemente la información por token; sus resultados predictivos son hasta ahora heterogéneos. El paper se escribe como una investigación de **mecanismos y límites**, no como la afirmación de una mejora.

---

## Resumen (borrador)

La segmentación de BPE no considera cuán predecible es el fragmento que fusiona. Proponemos modificar solo la selección de fusiones: entre los pares cuyo ahorro de tokens es cercano al máximo, elegir el que deja más uniforme la distribución de información entre tokens, conservando pretokenización y codificación. En modelos pequeños, la regla reduce a veces la variación de la información por token, pero esa reducción no se traduce de forma consistente en menor BPB: la ganancia más clara aparece en un dominio e idioma y se debilita al replicar con más semillas; en un piloto con Dolma, ninguno de siete contrastes respalda una mejora global, y la ventaja media de una condición se concentra en números y tipos raros a costa del resto. En desarrollo, con ocho modelos de 110,5 millones de parámetros, el cambio de BPB de información frente a BPE fue +0,026 % al final de la época y −0,020 % a igual cómputo. Ambos intervalos conservadores incluyen cero. En la cohorte independiente, el cambio fue −0,15 % al final de la época y +0,04 % a igual cómputo. Los dos intervalos conservadores incluyeron cero.

## 1. Introducción

- Problema: una mayor compresión puede abaratar el cómputo pero no garantiza mejor desempeño (survey §1). BPE fusiona el par más frecuente sin medir la predictibilidad del resultado.
- Hipótesis de partida: densidad de información uniforme (UID). Para un modelo ideal, por la regla de la cadena, la segmentación no altera la probabilidad asignada; los modelos reales tienen capacidad, datos y cómputo limitados, y la segmentación determina qué fragmentos reciben representación propia. Si una distribución más uniforme aprovecha mejor esos recursos es una pregunta empírica.
- Cuatro hipótesis falsables (survey §1): **H1** menor CV de la información por token que BPE en textos no vistos; **H2** esa reducción se traslada a menor CV de la pérdida por token; **H3** con igual exposición a bytes, menor BPB que BPE; **H4** las diferencias se concentran en números, entidades poco frecuentes y fragmentos en otros idiomas.
- Advertencia que el paper debe mantener: una distribución más uniforme no implica necesariamente un mejor modelo y el diseño incluye controles para separar el efecto predictivo del ahorro de tokens. [Cognetta et al., 2024](https://aclanthology.org/2024.lrec-main.1469/)
- Contribuciones que **sí** pueden sostenerse con la evidencia actual: (i) un motor de selección de fusiones equivalente a la referencia que llega a 16K/32K; (ii) un protocolo con controles (BPE-A, dispersión, aleatorio) y evaluación a igual exposición de bytes; (iii) un diagnóstico de dónde cambia el comportamiento; (iv) evidencia de que reducir el CV de la información no basta para mejorar BPB en modelos pequeños. La comparación a mayor escala cuantifica el cambio y su incertidumbre en desarrollo.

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
- **Régimen principal ejecutado.** `xl` con vocabulario 32K: 110.532.864 parámetros totales (84.973.056 no embebidos). La estimación de ~7,24 GiB de texto único usa una heurística de 20 tokens por parámetro no embebido y 4,574 bytes/token del piloto; es planificación, no un umbral empírico. Una época completa, contexto512, batch8, FP32, misma inicialización por piezas y seeds0/1/2 para BPE/información; BPE-A/dispersión seed0, ocho modelos. Final e igual cómputo se reportan por separado, sin extender controles que no alcancen el presupuesto. Detalle y configuración ejecutable en el [protocolo](protocolo-escala-principal.md).
- **Evaluación.** BPB (menor es mejor, mismos bytes); razón de totales; bootstrap cruzado e IC t entre semillas con intervalo conservador (notebook 17). Ventanas consecutivas de 512 tokens como principal xl, distintas de 128del piloto; sensibilidad predeclarada 128/256 bytes, muestreo por hash hasta 64 documentos de desarrollo y límites explícitos (notebook22 y protocolo).
- Reglas de higiene: no usar test para seleccionar hiperparámetros; α y orden de señal solo con train y desarrollo; selección final de #30: orden 5 y α=0,8 sobre  33.553.352 bytes train/4.193.602signal_dev, sin test. Esa T1 es descriptiva de selección, no confirmación independiente H1 (docs/datos/tokenizers_main_v1_results.json).

## 4. Resultados

### 4.1 Modelos pequeños en libros y noticias (notebooks 08–11) — desarrollo, exploratorio

- La mejora de información frente a BPE se reproduce en noticias/inglés con inicialización por pieza, **pero los controles aleatorios tienen mejor promedio** (nb 08, 72 modelos).
- En noticias/español y libros/inglés, reducir el CV no mejora BPB; en libros/español el empate es compatible con las mismas fronteras (nb 08). El filtro por ahorro casi anula la libertad de elección en libros/español (nb 09).
- La ablación de cohesión muestra un indicio favorable solo en libros/inglés (mejora media frente a BPE de 0,367 %, sensible a la semilla), que **se debilita en la réplica**: las tres semillas nuevas son desfavorables (nb 10 → nb 11).
- Con seis semillas y 168 modelos, la mejora de información queda **localizada e inestable**: persiste en promedio en noticias/inglés pero su diferencia frente a BPE-A es pequeña y hay controles aleatorios con mejores promedios; en noticias/español la degradación es consistente (nb 11). No se observa una ventaja general ni se identifica causalmente un beneficio de uniformar información.

### 4.2 Piloto Dolma (notebooks 18, 20, 22, 26)

- Más datos reducen BPB en ambas reglas. **Ninguno de los siete contrastes exploratorios respalda una mejora de información con el intervalo conservador** (nb 18). Esto no prueba equivalencia ni descarta efectos menores. Razones de BPB información/BPE (media de tres semillas, calculadas de `docs/datos/dolma_gpu_results.json`): 0,9996 (512), 0,9987 (2K), 1,0013 (8K), 1,0007 (8K/×2), 0,9991 (8K/×4), 1,0053 (16K) y 1,0009 (32K).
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

**Validación externa de detectores H4 (continuación del 21/11).** Con gold humano de desarrollo WNUT-17 (1.009 ejemplos), NER obtiene precisión/recall por byte 0,727368/0,506552 y F1 0,597202: no supera el piso operativo predeclarado de 0,8/0,8. En FLORES-200 dev (6.979 oraciones, siete idiomas), el detector de rangos de idioma obtiene 0,998919/0,989285 y F1 0,994079; hay 77 abstenciones cortas en chino. Estos resultados externos no validan todas las etiquetas ni los fragmentos mixtos de Dolma. No se ajustaron umbrales para aprobar. Se detuvo el conteo NER full-train en 56.320 documentos/164.229.138 bytes al observar la calidad insuficiente, conservando DB y reanudación; no es frecuencia completa ni anotación gold. La muestra Dolma de 64 documentos sigue pendiente de anotación/revisión independiente (notebook 26; docs/datos/h4_reference_validation_v1_results.json y h4_entity_frequency_partial_v1.json).

### 4.4 Régimen principal en Dolma (desarrollo)

La auditoría de los ocho modelos xl/32K reconstruyó el BPB sobre los mismos 23.038 documentos de desarrollo, agrupados en 12.590 unidades. Al final de la época, el BPB medio fue 1,301392 para BPE y 1,301732 para información. La razón de bits totales información/BPE, con tres semillas emparejadas, corresponde a un cambio de +0,026 % (IC conservador del 95 % de −0,258 % a +0,310 %). En el primer corte a igual cómputo, el cambio fue −0,020 % (IC de −0,366 % a +0,326 %). En ambas políticas, una de las tres semillas favoreció a información. Los intervalos dejan abierta la dirección de un efecto pequeño. BPE-A y dispersión son controles de una semilla y se interpretan de forma descriptiva. [Registro de la auditoría](https://github.com/estanislaomolina/information-guided-bpe/blob/3be30195b4157c09c35f00194f487814ddb17abc/docs/datos/main_development_v1_results.json).

### 4.5 Evaluación confirmatoria en la cohorte independiente

La cohorte de pes2o, StackExchange y MegaWika reúne 60.762 documentos, 30.939 grupos y 111.662.507 bytes. Registramos un único consumo predictivo después de fijar el alcance y verificar ocho checkpoints finales y seis cortes a igual cómputo.

| Comparación | Razón información/BPE | Cambio relativo de BPB | IC conservador del 95 % |
| --- | ---: | ---: | ---: |
| Final de época | 0,998517 | −0,148 % | −1,507 % a +1,215 % |
| Igual cómputo | 1,000424 | +0,042 % | −1,219 % a +1,308 % |

![Razones de BPB e intervalos conservadores para final de época e igual cómputo](figura-bpb-final.svg)

La línea punteada marca la igualdad de BPB. Los intervalos de ambas políticas cruzan esa referencia. Los puntos y extremos se tomaron del [recibo de BPB de la evaluación final](datos/final_evaluation_v1_bpb.json).

Los dos intervalos incluyen la razón 1. La evaluación no respalda una mejora global de BPB y la magnitud del efecto sigue siendo incierta. La semilla 1 favorece a información en ambas comparaciones. Las semillas 0 y 2 favorecen a BPE. BPE-A y dispersión se describen con una semilla cada uno. [Resultados de BPB](https://github.com/estanislaomolina/information-guided-bpe/blob/4552b7fc27789523e2a0555f65a241340905401a/docs/datos/final_evaluation_v1_bpb.json)

La razón de tokens de información respecto de BPE es 1,000168, por debajo del margen de 1,03. El CV de información baja aproximadamente 0,2 % (razón 0,998047, IC por grupos de 0,997370 a 0,998113). H1 se interpreta de forma descriptiva. Los intervalos de H2, sobre el CV de la pérdida, incluyen 1 en ambas políticas. [Resultados de H1](https://github.com/estanislaomolina/information-guided-bpe/blob/4552b7fc27789523e2a0555f65a241340905401a/docs/datos/final_evaluation_v1_information_cv.json) · [Resultados de tokens y H2](https://github.com/estanislaomolina/information-guided-bpe/blob/4552b7fc27789523e2a0555f65a241340905401a/docs/datos/final_evaluation_v1_bpb.json)

Los números cubren el 1,42 % de los bytes. A igual cómputo, las tres semillas favorecen a información en esa categoría, pero el intervalo conservador de la razón (0,934381 a 1,015062) incluye 1. La contribución puntual al BPB global fue de −0,001132. El análisis confirmatorio de H4 se limitó a números. El detector de entidades no alcanzó la precisión de 0,8 y el gold de Dolma no tuvo positivos para idioma. La revisión del gold asistida por LLM quedó documentada como limitación. [Resultados de números](https://github.com/estanislaomolina/information-guided-bpe/blob/4552b7fc27789523e2a0555f65a241340905401a/docs/datos/final_evaluation_v1_bpb.json) · [Alcance de H4](https://github.com/estanislaomolina/information-guided-bpe/pull/79)

### 4.6 Extensión multilingüe y análisis de embeddings

En la extensión multilingüe de desarrollo, información redujo el CV de información frente al control de fusiones al azar en los ocho idiomas. En siete idiomas, los intervalos conservadores de BPB frente a BPE incluyeron 1. En ruso, el control al azar mostró una ventaja similar en los regímenes de pocos datos. Por eso el piloto no permite atribuir la ventaja del ruso al criterio de información. Los controles adicionales del ruso se incorporaron después de inspeccionar la primera comparación. [Experimentos multilingües](https://github.com/estanislaomolina/information-guided-bpe/pull/46) · [Síntesis de Sofía](https://github.com/estanislaomolina/information-guided-bpe/pull/71)

En Dolma `xs` a 32K, las piezas exclusivas de una regla cubrieron alrededor del 0,4 % de los tokens de desarrollo. Anular o intercambiar sus embeddings elevó el BPB menos de 0,07 %, un cambio comparable al de perturbar piezas compartidas de frecuencia similar. El resultado delimita el aporte de estas piezas en los seis checkpoints estudiados. Queda abierta la contribución de los cambios de segmentación en el resto del texto. [Intervención en embeddings](https://github.com/estanislaomolina/information-guided-bpe/pull/42) · [Síntesis de Sofía](https://github.com/estanislaomolina/information-guided-bpe/pull/71)

## 5. Costo y capacidades (T5)

Medidos hasta ahora: exposición a bytes y FLOPs/tiempos de los 42 modelos pequeños (nb 18); infraestructura de codificación por bloques, reanudación exacta y comparación a igual cómputo, ejecutada en CPU (nb 21 y 23). Se separan construcción, búsqueda, entrenamiento y evaluación. En el régimen principal, el contador del entrenador suma 89,12 h para las ocho corridas, incluidas las reanudaciones que registra. Los FLOPs finales por modelo se sitúan entre 1,19265 y 1,19305 × 10¹⁸. Los seis modelos de BPE e información alcanzaron el corte a igual cómputo. Los controles finalizaron la época por debajo del umbral. La evaluación final de BPB sobre 14 checkpoints sumó 7.175 s de GPU, con un pico de memoria asignada de 1,53 GB. BLiMP y reversión sumaron 267 s de GPU. H1 llevó 721 s de CPU y el análisis 188 s de CPU. La calibración corta xl/32K con tokenizadores finales sí se ejecutó previamente en RTX4090: 600 pasos por regla (100 calentamiento/500  medidos), aproximadamente 44.711/44.364 posiciones/s y pico asignado 5,542 GiB (notebook 21 §14). No es velocidad sostenida ni costo del experimento principal. Los flujos completos se prepararon en CPU y verificaron (~13,85 GB compartibles); el máximo desvío final de FLOPs es +0,0267724%, por debajo de la guarda de diseño del 1 % adoptada. Las ~89,54 h-GPU eran una proyección histórica, no presupuesto ni gasto observado. Sesiones de 1 h/checkpoint cada 300 s y respaldo externo, sin techo total obligatorio de horas. Reversión V1/V2 consumió 162,831/274,650 s de CPU; ByteSpan incluye costos e intentos fallidos del harness en su recibo. No se mezclan preparación, entrenamiento, evaluación y respaldo.

En BLiMP, información obtuvo 76,33 % de exactitud y BPE 76,67 %. La diferencia fue de −0,336 pp (IC conservador de −3,688 a +3,015 pp). El límite inferior queda por debajo de −2 pp, por lo que no se pudo establecer no inferioridad. En reversión, ambas reglas acertaron el 100 % de las 200 familias. El resultado cumple el margen de −3 pp en esa tarea con efecto techo. En longitudes de 7 a 12 el acierto fue 0 % para ambas reglas. El resultado Unicode quedó condicionado por un límite de decodificación que puede truncar respuestas. [Resultados de capacidades](https://github.com/estanislaomolina/information-guided-bpe/blob/4552b7fc27789523e2a0555f65a241340905401a/docs/datos/final_evaluation_v1_capabilities.json)

## 6. Extensión exploratoria con Scaffold

El diagnóstico de uso residual justificó pilotear Scaffold y descartar SA en este corpus. El piloto comparó BPE, información, Scaffold y Scaffold+información con 12 modelos pequeños en desarrollo. Scaffold redujo las piezas sin uso y mejoró la compresión en aproximadamente 0,35 % frente a BPE. Las diferencias puntuales de BPB quedaron por debajo de 0,1 % y los intervalos conservadores incluyeron 1. La extensión quedó como evidencia exploratoria y se excluyó de la evaluación confirmatoria. [Diagnóstico](https://github.com/estanislaomolina/information-guided-bpe/pull/68) · [Piloto](https://github.com/estanislaomolina/information-guided-bpe/pull/69) · [Decisión](https://github.com/estanislaomolina/information-guided-bpe/issues/39)

### 6.1. Continuación exploratoria con copia por recencia

RC-BPE reserva 128 IDs para referencias al prefijo del documento. En 2K y 101M, redujo 21,891 % el BPB canónico a igual cómputo estimado frente a BPE. El códec aritmético reconstruyó los bytes de 16 documentos y redujo 18,069 % los bits con encabezado. La ablación en `xs` encontró una ventaja menor al limitar la copia a la ventana. Con historial equiparado, la cabeza de copia obtuvo el menor BPB y RC-BPE tardó menos en entrenar en ese piloto.

En 32K, RC-BPE redujo 1,213 % el BPB a igual exposición sobre 256 hosts externos de FineWeb, con IC 95 % conservador de 0,847 % a 1,580 %. Las tres semillas emparejadas favorecieron a RC-BPE. El contraste entre escalas también cambia el entrenamiento y la cohorte. La prueba de 32K forma parte de una extensión separada de la comparación confirmatoria información/BPE. [Protocolo, controles y fuentes](../research/rc_bpe/r28-verificacion-runbook.md)

## 7. Discusión y límites


La regla y la evaluación miden propiedades distintas. La construcción elige fusiones locales a partir de una señal de sorpresa aproximada por tipo y de un margen de ahorro. El BPB mide la pérdida del Transformer entrenado sobre los mismos bytes. Una distribución más uniforme de la señal de construcción puede cambiar qué piezas predice el modelo sin reducir su pérdida total. La aproximación por tipo y el tamaño efectivo del conjunto de candidatos delimitan cuánto puede cambiar la segmentación (nb 09 y 15).

En el régimen xl/32K, el tokenizador de información produjo apenas un 0,025 % más de tokens que BPE en desarrollo. Los CV medios de pérdida por token fueron 0,828140 y 0,828330, respectivamente. Estas cifras son descriptivas y muestran cambios agregados pequeños en este régimen. En el contraste H2, ambos intervalos conservadores para el cambio relativo del CV admitieron cero: de −0,369 % a +0,323 % al final de la época y de −0,168 % a +0,993 % a igual cómputo. El diagnóstico previo en Dolma xs encontró que algunas mejoras por categoría podían compensarse con aumentos de pérdida en otras. Los ejemplos y el control de contexto muestran que las fronteras de ventana también pueden influir en el contraste (nb 20 y 22). Son explicaciones compatibles con el resultado agregado. Atribuirles el efecto de xl/32K requiere evidencia específica de ese régimen.

1. **Alcance de desarrollo.** Los pilotos con modelos pequeños son exploratorios. La matriz xl/32K usa el protocolo fijado y tres semillas emparejadas. La evaluación confirmatoria usó una cohorte independiente sin texto web y los intervalos admiten efectos pequeños en ambas direcciones.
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
| Régimen principal xl/32K en desarrollo | Auditoría #73 y análisis #77 | T2, T3, T5 |
| Evaluación confirmatoria xl/32K | Notebook 07, sección 06 y PR #76 | T1, T2, T3, T5 |

## 9. Conclusión

La selección de fusiones guiada por información redujo ligeramente la variabilidad de la información por token en la cohorte independiente y mantuvo el número de tokens dentro del margen predefinido. En los modelos xl/32K, los intervalos de BPB incluyeron cero en escala de diferencia relativa tanto en desarrollo como en test, a igual exposición y a igual cómputo. En este régimen no se confirmó una mejora predictiva global.

El análisis por categorías encontró una dirección favorable para los números a igual cómputo, con incertidumbre y una participación pequeña en el total de bytes. Junto con los pilotos de contexto, vocabulario y embeddings, el resultado delimita qué mecanismos conviene estudiar por separado. Las capacidades aportan evidencia de alcance distinto: BLiMP quedó inconcluso para el margen de no inferioridad y la tarea de reversión alcanzó un techo en ambas reglas.

Las referencias históricas a notebooks usan la numeración anterior al refactor. La tabla de correspondencia del [README](../README.md) indica la ubicación actual. El [índice de evidencia](datos/current_evidence_v1.json) conserva las fuentes, los hashes y los límites de cada resultado.

Para reconstruir las tablas de evaluación, verificar el SHA-256 del respaldo y el manifiesto interno. El modo `--analyze` de `scripts/evaluate_final_bpb.py` usa las pérdidas guardadas y los checkpoints verificados. [Recibo de artefactos y reconstrucción](https://github.com/estanislaomolina/information-guided-bpe/issues/18#issuecomment-7299836524)
