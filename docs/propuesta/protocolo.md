# Protocolo de trabajo vigente

Fuente: [Survey_NLP_formato_ACL.pdf](Survey_NLP_formato_ACL.pdf), secciones 1–3. Este documento resume la propuesta; ante discrepancias, prevalece el PDF. Los detalles no especificados se mantienen pendientes, sin heredar decisiones de los borradores históricos.

## Método

- Conservar pretokenización y codificación de BPE; modificar solo la selección de fusiones.
- Definir `A(c)` como el ahorro de tokens de fusionar el par `c`, contando ocurrencias sin superposición.
- Admitir candidatos con `A(c) >= α Amax`, con `0 < α <= 1`.
- Estimar sorpresa por byte con dos modelos de n-gramas: entrenar cada uno en una mitad del corpus y puntuar la otra mitad.
- Para mantener el conteo por tipos de palabra, promediar la sorpresa de cada posición de byte sobre las ocurrencias del tipo, ponderando ambas mitades. La información de un token es la suma de las sorpresas de sus bytes.
- Elegir el candidato admisible que minimiza `(S2 + 2 P(c)) (n - A(c))`, donde `S2` es la suma de cuadrados de información de los tokens actuales y `P(c)` suma los productos de información de los tokens de cada ocurrencia fusionable.
- Medir en el piloto el error introducido por usar sorpresas medias por tipo frente a sorpresas por ocurrencia.
- Seleccionar y fijar α usando únicamente entrenamiento y desarrollo, antes de entrenar los modelos principales.

## Hipótesis

1. La regla de información reduce el coeficiente de variación de información por token en textos no vistos.
2. Esa reducción se traslada a un menor coeficiente de variación de la pérdida por token del modelo.
3. Con igual exposición a bytes, la regla de información obtiene menor BPB que BPE.
4. Las diferencias se concentran en números, entidades poco frecuentes y fragmentos en otros idiomas.

## Datos y piloto

- Subconjunto en inglés de Dolma, deduplicado y con documentos relacionados agrupados antes de dividir las particiones.
- Reservar fuentes excluidas de todo entrenamiento y selección.
- Construir BPE, BPE-A, dispersión, información, selección aleatoria y ByteSpan con vocabularios de 16K y 32K, sin entrenar Transformers en este piloto.
- Medir bytes por token, coeficiente de variación de información por token y costo del tokenizador.
- BPE-A selecciona el par de mayor ahorro efectivo. Dispersión selecciona, entre los admisibles, el par más repartido entre grupos de documentos. El control aleatorio elige dentro del mismo conjunto admisible.

## Entrenamiento principal

| Método | Vocabulario | Semillas | Rol |
| --- | --- | --- | --- |
| BPE | 32K | 3 | Baseline confirmatorio |
| Información | 32K | 3 | Método confirmatorio |
| BPE-A | 32K | 1 | Análisis exploratorio |
| Dispersión | 32K | 1 | Análisis exploratorio |

Transformers de unos 100M de parámetros en una RTX 4090, con los mismos textos y exposición a bytes. ByteSpan queda en el piloto porque su codificación difiere de BPE. El PDF no incluye un entrenamiento principal del control aleatorio.

## Resultado principal y restricciones

La comparación confirmatoria única es información contra BPE en BPB sobre test con igual exposición a bytes. La mejora se considera respaldada si el límite superior del IC del 95% de la razón `BPB información / BPB BPE` es menor que 1.

Repetir la comparación en el checkpoint donde información alcanza los FLOPs de BPE. Si la mejora desaparece, no reportarla como tal.

| Restricción | Condición del PDF |
| --- | --- |
| Eficiencia | Razón de tokens por byte información/BPE menor que 1,03 |
| Sintaxis | Diferencia de exactitud en BLiMP mayor que −2 puntos porcentuales |
| Reversión de cadenas | Diferencia de exactitud mayor que −3 puntos porcentuales, tras un ajuste breve idéntico |

En el piloto se verifica que BPE supere claramente el azar en reversión. Se reportan FLOPs; no se usa latencia con batch 1 como criterio, ya que a esta escala la dominan costos fijos.

Los intervalos se calculan con bootstrap jerárquico sobre semillas y documentos. El test se consulta una sola vez. El procedimiento concreto para cada tarea debe documentarse antes de esa consulta.

## Análisis secundarios y límites

- Coeficiente de variación de la pérdida por token.
- BPB desagregado por secuencias numéricas detectadas con expresiones regulares, entidades poco frecuentes detectadas con un reconocedor y frecuencia en entrenamiento, y fragmentos en otros idiomas detectados con un clasificador.
- El método conserva la pretokenización: no permite fusionar expresiones de varias palabras.
- Una distribución más uniforme de información no garantiza por sí sola mejor calidad; la regla aleatoria y el control de compresión ayudan a separar efectos.

Los tamaños del corpus, la versión de Dolma, la arquitectura exacta, el orden del modelo de n-gramas y otros detalles operativos siguen pendientes; véase [próximos pasos](proximos-pasos.md).
