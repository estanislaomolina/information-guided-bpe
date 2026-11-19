# Borrador del paper: método, evidencia y límites

**Estado:** borrador de integración (#40), 18 de noviembre de 2026. Escribe el método y la evidencia **ya obtenida** y deja marcados con **[PENDIENTE]** los resultados que dependen de corridas todavía no hechas. No incorpora ningún resultado del régimen principal (~100M), de ByteSpan, de BLiMP, de reversión de cadenas ni de la evaluación final, porque no existen. Las cifras citadas provienen de los notebooks 06–26 y de `docs/datos/`; cada una indica su origen. Este archivo es una guía de redacción en español; la propuesta vigente sigue siendo el [survey](propuesta/Survey_NLP_formato_ACL.pdf).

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
- **Corpus principal (preparado, notebook 25).** 144 prefijos elegidos por hash; train de 7.773.977.386 bytes en 2.675.983 documentos y 1.182.504 grupos; dos desarrollos de 64 MiB; sin copias exactas, hosts ni grupos compartidos entre particiones. Las fuentes reservadas siguen sin auditar (#31).
- **Régimen principal propuesto.** `xl` con vocabulario 32K: 110.532.864 parámetros totales (84.973.056 no embebidos). La estimación de ~7,24 GiB de texto único usa una heurística de 20 tokens por parámetro no embebido y 4,574 bytes/token del piloto; es planificación, no un umbral empírico. Detalle en el [protocolo](protocolo-escala-principal.md).
- **Evaluación.** BPB (menor es mejor, mismos bytes); razón de totales; bootstrap cruzado e IC t entre semillas con intervalo conservador (notebook 17). Contexto histórico como medida principal y sensibilidad con contexto comparable en bytes (notebook 22).
- Reglas de higiene: no usar test para seleccionar hiperparámetros; α y orden de señal solo con train y desarrollo; los valores del piloto (orden 3, α = 0,9) no son una selección final.

## 4. Resultados disponibles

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

### 4.3 Resultados que faltan **[PENDIENTE]**

| Elemento | Depende de | Issue |
| --- | --- | --- |
| Comparación BPE/información a ~100M, 8 modelos, igual bytes e igual FLOPs | datos, calibración, GPU, protocolo | #12, #13, #15, #17 |
| BLiMP y reversión de cadenas con márgenes del survey | checkpoints y BLiMP completo; los evaluadores existen (`survey/blimp.py`, `survey/reversal.py`) pero solo se probaron con juguetes | #33, #34 |
| H4 completa (entidades, idioma) | detectores validados | #32 |
| ByteSpan en el piloto de tokenizadores | implementación | — |
| Evaluación final en grupos nuevos y test | auditoría de reservas | #31, #18 |
| Tablas T1–T5 del protocolo principal | corridas principales | #36 |

## 5. Costo y capacidades (T5)

Medidos hasta ahora: exposición a bytes y FLOPs/tiempos de los 42 modelos pequeños (nb 18); infraestructura de codificación por bloques, reanudación exacta y comparación a igual cómputo, ejecutada en CPU (nb 21 y 23). Se separan construcción, búsqueda, entrenamiento y evaluación. **[PENDIENTE: costos del régimen principal y capacidades efectivamente evaluadas.]** La calibración `xl` en CUDA no está ejecutada.

## 6. Extensión secundaria: Scaffold-BPE + SA-BPE (no ejecutada)

Pregunta: ¿controlar el uso residual de las piezas y su concentración entre fuentes aporta algo distinto de uniformar información? Es un piloto acotado con decisión propia, **no** una condición de la comparación principal. Antecedentes: Scaffold-BPE (AAAI 2025) y SA-BPE (ACL 2026); Scaffold+BPE-Dropout ya fue publicado y SA propone eliminación de intermediarios, así que la novedad **no está confirmada** (plan, registro de búsqueda del 12 de noviembre). Scaffold cambia la codificación, algo que `SurveyBPE` no soporta con solo otra función de selección: ese cambio de alcance debe declararse. Si C justifica continuar, la matriz es cinco condiciones × tres semillas = quince modelos pequeños. **[PENDIENTE: decisión de implementar o descartar (#14).]** No debe afectar el relato principal si se descarta.

## 7. Discusión y límites (obligatorios en el paper)

1. **Todo lo observado es exploratorio y de desarrollo.** Sin ajuste por multiplicidad; los modelos son pequeños (`xs`, 2 capas) y el aumento de vocabulario o datos con `xs` no equivale a estudiar ~100M de parámetros.
2. **Resultado mixto.** No se observa una ventaja general; la ganancia aislada se debilita al replicar; los controles aleatorios compiten con la regla. No se afirma que uniformar información cause ni explique mejoras.
3. **Intervalos que incluyen 1 no demuestran equivalencia.** Con tres semillas el IC t es ancho y el bootstrap subestima la variabilidad entre semillas (nb 17).
4. **Independencia.** Las reservas históricas abiertas no son test; las fuentes del nuevo corpus aún necesitan auditoría cruzada. La deduplicación es MinHash aproximado y agrupa por host completo.
5. **Atribución local.** Las diferencias por documento mezclan efecto de la regla y de la ventana de contexto (nb 20, 22).
6. **CV de la pérdida y categorías dependen de la segmentación.** «Tipos raros» no equivale a entidades raras; H4 completa necesita detectores validados.
7. **El salto de escala cambia varias cosas a la vez** (capacidad y cantidad de datos). Sin controles adicionales, una diferencia en ~100M no se atribuye causalmente solo al tamaño del modelo.
8. **El código y los corpus.** Los datos y checkpoints no se distribuyen en Git; la licencia del código está pendiente. El corpus Dolma se rige por ODC-BY 1.0 y los términos de las fuentes originales.

## 8. Mapa de evidencia → secciones

| Sección del paper | Notebooks | Tablas |
| --- | --- | --- |
| Método y propiedades | 01–03, 09, 12, 15 | T1 |
| Datos y protocolo | 07, 13, 16, 21–25 | — |
| Resultados libros/noticias | 05–11, 17 | T2, T4 |
| Resultados Dolma, H2 | 18, 22, 26 | T2 |
| Dónde cambia (H4) | 14, 19, 20, 26 | T3 |
| Costo | 18, 21, 23 | T5 |

## 9. Siguiente paso de redacción

1. Pasar las secciones 1–3 y 7 al formato ACL de `docs/propuesta/` solo cuando el equipo acepte la estructura; este borrador no duplica la propuesta.
2. Reemplazar cada **[PENDIENTE]** únicamente con salidas auditadas; mientras no existan, el texto debe seguir diciendo que están pendientes.
3. Revisar las cifras de este borrador contra los notebooks citados antes de cualquier circulación externa: se tomaron de sus observaciones generales y de `docs/datos/dolma_gpu_results.json`, sin reejecutar los notebooks 06–25.
