# Protocolo de la comparación principal a mayor escala

**Estado:** propuesta para revisión del equipo y de los profesores (#15). Nada de lo que aparece como «propuesta» está aprobado, ejecutado ni presupuestado. **Versión:** 18 de noviembre de 2026.

Este documento fija, antes de entrenar, la matriz principal, la inferencia y las capacidades del contraste información/BPE. Distingue tres cosas: lo que **ya establece el survey**, lo que **ya está medido o preparado** en el repositorio y lo que es una **decisión nueva** que alguien debe tomar. El orden científico sigue siendo el del [plan del equipo](plan-trabajo-equipo.md); no reemplaza al [survey](propuesta/Survey_NLP_formato_ACL.pdf).

## 1. Qué establece el survey (no se reabre)

- Pregunta: ¿la regla de información mejora el BPB respecto de BPE con igual exposición a bytes, sin aumentar tokens por byte más allá de un margen ni degradar sintaxis o manipulación de cadenas?
- Modelos: Transformers de unos 100M de parámetros, vocabulario 32K, mismos textos y exposición a bytes.
- **Ocho modelos:** BPE y información con tres semillas cada uno; BPE-A y dispersión con una cada uno, como análisis exploratorio. ByteSpan queda en el piloto de tokenizadores.
- Contraste confirmatorio **único**: información contra BPE en BPB sobre test. Respaldada si el límite superior del IC del 95 % de la razón información/BPE es menor que 1.
- Igual cómputo: repetir la comparación en el checkpoint donde información alcanza los FLOPs de BPE; si la mejora desaparece ahí, no se reporta como tal.
- No inferioridad: tokens por byte información/BPE < 1,03; BLiMP > −2 puntos porcentuales; reversión de cadenas > −3 puntos, tras un ajuste breve idéntico para ambos modelos (y en el piloto, BPE debe superar claramente el azar).
- Intervalos por bootstrap jerárquico sobre semillas y documentos; el test se consulta una sola vez.
- Secundarios: H2 (CV de la pérdida por token) y H4 (BPB por números, entidades poco frecuentes y fragmentos en otros idiomas).

## 2. Régimen principal y datos (preparado, con pendientes)

| Elemento | Valor | Fuente / estado |
| --- | --- | --- |
| Arquitectura | `xl`, vocabulario 32K: 110.532.864 parámetros totales, 84.973.056 no embebidos | `survey.scale.parameter_counts`; plan §3 |
| Bytes únicos dimensionados | 7.773.977.470 (~7,24 GiB), con 20 tokens por parámetro no embebido y 4,574 bytes/token | heurística, no umbral empírico |
| Corpus principal preparado | train 7.773.977.386 bytes, 2.675.983 documentos, 1.182.504 grupos; dos desarrollos de 64 MiB | notebook 25; ejecutado en la máquina de Estanislao |
| Independencia train/desarrollo | sin copias exactas, hosts ni grupos compartidos | notebook 25 (MinHash aproximado, host completo) |
| Fuentes reservadas | **sin auditar** (no abiertas) | #31 |
| Muestra de entrenamiento del tokenizador | 256 MiB, fijada con dos mediciones de memoria | notebook 25 |
| α, orden de la señal | **pendiente**: elegir solo con train y desarrollo; orden 3 y α=0,9 del piloto no son una selección final | #30 |

Las 84 bytes de diferencia entre el dimensionamiento y el train preparado no son relevantes; lo que cuenta es que **repetir épocas no agrega texto único**. Se registran por separado los bytes con que se construyen el tokenizador y la señal y los que ve el Transformer.

## 3. Matriz propuesta de ocho modelos

| Regla | Semillas del modelo | Papel |
| --- | --- | --- |
| BPE | 0, 1, 2 | referencia del contraste confirmatorio |
| Información (orden y α fijados en #30) | 0, 1, 2 | contraste confirmatorio |
| BPE-A | 0 | control exploratorio (ahorro sin superposición) |
| Dispersión | 0 | control exploratorio |

Constantes entre reglas: textos, exposición a bytes, arquitectura, vocabulario 32K, pretokenización `gpt2`, codificación, inicialización controlada por identidad de pieza y protocolo de evaluación. **No se elige retrospectivamente el mejor checkpoint**: se guardan los del presupuesto fijo y el de igual cómputo, definidos antes de entrenar. Un resultado nulo se informa y no dispara otra grilla.

## 4. Inferencia: lo que hay que decidir

El código existente permite tres lecturas del contraste principal (`survey.bootstrap`). La elección debe quedar escrita **antes de abrir test**.

| Decisión | Opciones | Propuesta | Por qué |
| --- | --- | --- | --- |
| Intervalo que respalda la mejora | (a) bootstrap percentil del survey; (b) conservador = unión del bootstrap y el IC t entre semillas | **(b)**, esquema `crossed`, 10.000 réplicas, 95 % | El notebook 17 muestra que con 3 semillas el bootstrap cubre menos que su nivel nominal (~76 % en el régimen dominado por semillas) y el conservador cubrió 93–95 % en los tres regímenes simulados. (b) es más exigente que la letra del survey: hay que declararlo como una precisión del criterio y acordarlo con el profesor. |
| Unidad remuestreada | documentos o grupos agregados | **grupos** (host/copias), con documentos dentro si el tamaño lo permite | En el nuevo corpus la dependencia entre documentos es por host; un IC solo por documentos subestimaría la variación entre grupos. |
| Qué se reporta ante un IC que incluye 1 | «sin evidencia de mejora» | no leerlo como equivalencia | Un intervalo que incluye 1 no demuestra equivalencia (plan §6). |

**Sensibilidad esperada (orientativa, solo del piloto `xs`).** La desviación entre semillas de la razón información/BPE en los siete contrastes del notebook 18 va de 0,0005 a 0,006 (mediana 0,003). Con tres semillas, la razón media tendría que ser ≈0,992 (mediana) o ≈0,985 (peor caso) para que el límite superior del IC t quedara por debajo de 1 (`minimum_detectable_ratio`). No se sabe si esa dispersión se transfiere a `xl`; no es un cálculo de poder ni descarta efectos menores si el resultado es nulo. Con seis semillas esos umbrales pasan a ≈0,997 y ≈0,994, lo que cuantifica qué compra agregar semillas.

## 5. Igual cómputo

`survey.scale_run` implementa la comparación opcional `bpe_checkpoint_v1` (notebook 23): el presupuesto se calcula antes de entrenar a partir de BPE sobre los mismos documentos y épocas, y el corte cae en el primer batch que alcanza los FLOPs de BPE. Falta decidir:

1. **Adoptar o no esa política.** Propuesta: adoptarla como medida de igual cómputo del survey y reportar ambas comparaciones (igual bytes, igual FLOPs) sin promediarlas.
2. **`max_relative_gap`.** Es obligatorio declararlo antes de ejecutar (el código lo exige) y no puede inferirse del 3 % de tokens por byte. Propuesta: fijarlo tras la calibración `xl` de #13, cuando se conozca la resolución de batch real; el notebook 23 muestra un caso donde el corte excede el objetivo en 10 %.
3. Verificar la ruta en CUDA con tokenizadores reales (incluido BPE-A): hoy solo está ejecutada en CPU.

## 6. Capacidades y no inferioridad

| Medida | Margen (survey) | Falta definir |
| --- | --- | --- |
| Tokens por byte información/BPE | < 1,03 | Medida determinista del tokenizador sobre desarrollo y evaluación final; una sola fila en el bootstrap. |
| BLiMP (inglés) | diferencia > −2 pp | Evaluador en `survey/blimp.py` (#33; probado con juguetes y con el formato de 5 paradigmas reales, notebook 27). Falta el conjunto completo y los checkpoints. Propuesta de inferencia: límite inferior del intervalo conservador de la diferencia de exactitud > −2 pp (`survey/noinferioridad.py`). **Informar el piso por tokenizador** (`token_count_control`): el azar de BLiMP no es 50 %. |
| Reversión de cadenas | diferencia > −3 pp | Tarea, ajuste breve idéntico con recibo y control de azar en `survey/reversal.py` (#34; probado solo con juguetes). Falta fijar la tarea final (alfabeto, largos, número de ejemplos), el ajuste (pasos, tasa) y declarar que **no es igual cómputo** (distinta cantidad de tokens por respuesta). Mismo criterio, límite inferior > −3 pp. |
| BPE por encima del azar (piloto) | «claramente» | **Umbral numérico a acordar.** Propuesta: límite inferior del IC de BPE por encima del azar (50 % en BLiMP por pares; ≈0 % en reversión exacta) por un margen fijado antes. |

Ninguna de estas evaluaciones se ejecutó sobre modelos reales: BLiMP requiere el conjunto de datos (CC-BY 4.0, `alexwarstadt/blimp`, no está en el repositorio) y los checkpoints, y la reversión requiere los checkpoints.

**Semillas y no inferioridad (hallazgo del notebook 27).** Con el intervalo conservador de §4, tres semillas por regla no alcanzan para certificar un margen de −2 pp: en una simulación sintética (exactitud ≈0,8, 1.500 ítems) tres semillas no lo declaran ni con diferencia verdadera cero, y diez o veinte sí. En el juguete de reversión el ruido entre semillas (0,73–1,00 de acierto) supera el margen de −3 pp. La variación real entre semillas del ajuste breve a escala `xl` hay que medirla antes de comprometer un diseño; las opciones son más semillas para las capacidades (el ajuste breve es mucho más barato que el preentrenamiento) o un criterio solo con bootstrap, con menor cobertura (notebook 17). Decisión nueva #9.

## 7. Contexto de evaluación

Medida principal: la política histórica, para comparar con el piloto. Sensibilidad: contexto comparable en bytes con presupuesto fijado antes de entrenar y muestra por hash (notebook 22). En el piloto 32K/×1 la razón global casi no cambió entre políticas (1,0010 / 1,0009 / 1,0011), pero por documento igualar el contexto reduce cerca de un tercio la magnitud típica de las diferencias. Con `xl` (512 posiciones) el efecto puede cambiar; no se transfiere numéricamente. Para ejemplos locales por documento, usar la política en bytes.

## 8. Análisis secundarios y tablas

- **H2:** `survey.h2` y la tabla `t2_h2_loss_cv` del pipeline (#36). Se lee junto con BPB y tokens por byte; un CV menor sin mejora de BPB es descriptivo.
- **H4 completa:** números, entidades poco frecuentes e idioma con `survey.detectors` (#32). **Antes de medir** hay que fijar el reconocedor y el clasificador (nombre y versión), el umbral de frecuencia, la confianza mínima y los umbrales de precisión/recall, y validarlos sobre una muestra anotada de desarrollo.
- **Tablas T1–T5:** el pipeline ya las genera; hay que declarar qué hipótesis mide cada indicador y adaptar la auditoría (`scale_audit`) a la matriz nueva (el actual asume BPE/información con tres semillas del piloto).

## 9. Test y evaluación final

- Las reservas históricas abiertas **no** recuperan independencia. Las fuentes reservadas del manifiesto actual necesitan cruce de copias (#31), propuesto como apertura limitada **sin calcular pérdidas**: `scripts/audit_reserve_overlap.py` (módulo `survey/reserve_overlap.py`) exige declarar quién autorizó la apertura, escribe solo conteos, identificadores y hashes, y es reanudable. Detecta copias exactas (completo) y casi-copias con Jaccard ≥ 0,85 (≈95 % de probabilidad de ser candidata; **no es exhaustivo**: no marca parafraseos ni ediciones moderadas). No modifica el ledger: la apertura limitada se registra a mano. Si el cruce obliga a excluir datos, se publica una versión nueva del corpus.
- Antes de abrir test se cierran métodos, checkpoints, semillas, estadístico, intervalos, categorías, capacidades y márgenes. Se registra la apertura en `configs/partition_ledger.json`. No se ajusta nada con test (#18).

## 10. Decisiones para la reunión

| # | Decisión | Propuesta | Responsable | Fecha |
| --- | --- | --- | --- | --- |
| 1 | Intervalo confirmatorio (§4) | conservador cruzado por grupos | por asignar | por asignar |
| 2 | Política de igual cómputo y margen (§5) | adoptar `bpe_checkpoint_v1`, margen tras calibrar `xl` | por asignar | por asignar |
| 3 | α, orden de señal (#30) | solo train/desarrollo | por asignar | por asignar |
| 4 | Apertura limitada del cruce de reservas (#31) | cruce de copias sin pérdidas | por asignar | por asignar |
| 5 | Umbral «BPE supera el azar» (§6) | acordar número antes del piloto | por asignar | por asignar |
| 6 | Detectores y umbrales de H4 (§8) | fijar antes de medir | por asignar | por asignar |
| 7 | Presupuesto y disponibilidad de GPU; horarios de mantenimiento | confirmar con el laboratorio | por asignar | por asignar |
| 8 | Si ~100M no es viable | acordar reducción explícita de alcance, sin presentar modelos pequeños como cumplimiento | profesores | por asignar |
| 9 | Semillas e intervalo para la no inferioridad de capacidades (§6) | medir primero la variación entre semillas del ajuste breve; más semillas para capacidades | por asignar | por asignar |
| 10 | Quién autoriza la apertura limitada de reservas (§9) y qué se hace con los aciertos | autorizar el cruce sin pérdidas; excluir los documentos con copia y versionar el corpus | por asignar | por asignar |

**Dependencias de implementación.** El runner de #13 (rama `feat/scale-runner-compute`) todavía no conecta `comparison_flops` ni verifica la comparación en la auditoría; la calibración `xl` en CUDA sigue pendiente. La matriz de ocho modelos no tiene configuración real hasta que #12, #30 y #13 cierren: no se crea una configuración aparentemente ejecutable con valores inventados.
