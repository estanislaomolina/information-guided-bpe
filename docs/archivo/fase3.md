# Fase 3: Preparación del corpus

## Objetivo de la fase

Construir una secuencia fija de bytes que represente el alcance del estudio y permanezca idéntica para todos los tokenizadores candidatos, con splits deterministas y estratificados, deduplicación anterior a la división, y un límite de tamaño derivado del presupuesto \(B_{\max}\) fijado en la Fase 2. Este documento es autosuficiente: no remite a versiones anteriores, incorpora directamente todas las definiciones necesarias para reproducir el pipeline.

## 1. Alcance del corpus

Corpus de preentrenamiento en **inglés**, compuesto por registros formales, expositivos, narrativos y conversacionales. Incluye documentos de distintas longitudes, expresiones numéricas, nombres propios y fenómenos ortográficos infrecuentes presentes naturalmente. **Se excluyen**: código, otros idiomas, y datos sintéticos de perturbación del entrenamiento principal.

## 2. Fuente del corpus

**Fuente confirmada: Dolma.** No se reabre la mezcla con FineWeb-Edu salvo que una limitación técnica documentada impida obtener los estratos necesarios directamente desde Dolma. Dolma reúne web, publicaciones académicas, libros, contenido enciclopédico y social bajo una sola procedencia documental (licencia ODC-By).

**Requisito previo a descargar volumen importante**: debe existir una tabla que registre la **versión exacta de Dolma** utilizada y las **rutas o identificadores reales** correspondientes a cada estrato de la mezcla (sección 3) y a cada colección retenida para transferencia (sección 5). Esta tabla se completa antes de iniciar la descarga de volumen significativo, verificando en los metadatos reales de esa versión que las rutas propuestas existen y contienen lo esperado.

**Acceso**: se seleccionan primero los shards cuyas rutas o manifiestos correspondan a las fuentes/estratos elegidos. Dentro de cada shard ya transmitido, el campo `source` y los metadatos se usan para filtrar documentos. No se asume acceso aleatorio a registros internos de un `.jsonl.gz` sin transmitirlo primero — esto implica que los bytes transmitidos durante la selección pueden ser sensiblemente superiores a los bytes finalmente conservados en el corpus.

## 3. Mezcla estratificada: proporciones congeladas

| Estrato de entrenamiento | Proporción por bytes UTF-8 |
| --- | ---: |
| Web general | 55% |
| Enciclopédico | 15% |
| Libros/narrativa | 15% |
| Académico | 10% |
| Conversacional/social | 5% |

Si Dolma no permite identificar con fiabilidad alguna de estas categorías (según la tabla de rutas/identificadores de la sección 2), se fusiona con "web general" y se registra la desviación en la ficha de procedencia (entregable 1, sección 13).

**Cuotas adicionales dentro de la mezcla**:
- al menos 10% de los bytes proceden de documentos mayores de 8 KiB;
- al menos 1% de los bytes proceden de documentos con caracteres no ASCII;
- números y nombres propios se conservan naturalmente, sin sobremuestreo artificial.

## 4. Relación con \(B_{\max}\)

$$
B_{\text{train}} \times E \le B_{\max}
$$

\(B_{\max}\) se calcula en la Fase 2 (comprobación de throughput de la semana 1). Se registran tres cantidades separadas: bytes descargados/transmitidos, bytes después del filtrado y deduplicación, y bytes efectivamente incorporados a la función de pérdida.

## 5. Divisiones (splits)

| División | Contenido | Tamaño fijado |
| --- | --- | --- |
| Entrenamiento | Mezcla estratificada (sección 3) | Determinado por \(B_{\max}\) |
| Validación | Mismos estratos y proporciones que train | 50 MiB |
| Test in-domain | Mismos estratos y proporciones, documentos independientes | 100 MiB |
| Test de transferencia 1 | Colección biomédica retenida (provisional, ver más abajo) | 50 MiB |
| Test de transferencia 2 | Colección legal retenida (provisional, ver más abajo) | 50 MiB |
| Test perturbado | Copia transformada de una muestra de test in-domain | 2.000 documentos originales |

### Naturaleza de los conjuntos "OOD": transferencia a fuentes retenidas, no exclusión temática

Excluir del entrenamiento una colección biomédica identificada por procedencia **no garantiza** que el resto de la mezcla (por ejemplo, "web general" o "académico") esté libre de contenido biomédico. Por eso estos conjuntos se describen y reportan como:

> **Evaluación de transferencia a fuentes retenidas.** Se mide el desempeño del tokenizador y del modelo sobre una colección o fuente completa que fue excluida del entrenamiento por procedencia. No se afirma ni se puede garantizar ausencia completa de ese tema en el resto del corpus de entrenamiento.

Esta distinción (procedencia retenida vs. tema genuinamente ausente) se mantiene explícita en cualquier reporte o discusión de resultados: el pipeline garantiza lo primero, no lo segundo.

**Colecciones candidatas (provisionales hasta verificar metadatos reales de la versión de Dolma en uso, sección 2)**:
- Test de transferencia 1: una colección o subconjunto de publicaciones biomédicas identificable por procedencia.
- Test de transferencia 2: una colección o subconjunto de textos legales identificable por procedencia.

Si la versión de Dolma efectivamente en uso no permite identificar estas dos colecciones con confiabilidad mediante metadatos verificables, se sustituyen por la alternativa: una colección completa de publicaciones científicas retenida, y una colección completa de libros retenida (ambas excluidas de train por procedencia). Cualquiera sea la elección final, se actualiza la tabla de la sección 2 y el resumen de la sección 14 con la decisión efectivamente verificada.

### Algoritmo de asignación de splits (por cuotas de bytes dentro de cada estrato)

1. Agrupar duplicados y documentos relacionados (regla de agrupación en la sección 8).
2. Separar los grupos por estrato (mezcla de la sección 3, o por colección retenida para los tests de transferencia).
3. Calcular un hash determinista por grupo: \(\operatorname{SHA256}(\text{doc\_id representante} \,\Vert\, \text{split\_seed})\).
4. Ordenar los grupos por ese hash dentro de cada estrato.
5. Asignar grupos, en ese orden, hasta alcanzar la cuota de bytes de validación para ese estrato.
6. Continuar asignando hasta alcanzar la cuota de bytes de test in-domain.
7. Reservar el resto de los grupos de ese estrato para train, hasta llegar a la porción de \(B_{\text{train}}\) correspondiente a ese estrato.

Como la asignación es por grupos completos, el último grupo de cada cuota puede hacerla superar ligeramente el tamaño objetivo; el exceso se registra en el informe de estadísticas (sección 11).

## 6. Test perturbado

- **2.000 documentos originales** de test in-domain.
- **Cuatro perturbaciones**: intercambio de caracteres adyacentes, eliminación de un carácter interno, espaciado (agregar/eliminar espacios), sustitución por variante Unicode definida. Se descartan inserción (parcialmente redundante con eliminación e intercambio), capitalización y puntuación, que quedan como extensiones opcionales si sobra tiempo.
- **Intensidad primaria única: 3%** de posiciones elegibles, aplicada a los 2.000 documentos.
- **1% y 5%** se aplican únicamente sobre una **muestra diagnóstica de 500 documentos** (subconjunto de los 2.000), no sobre el conjunto completo.

Se conservan por separado: texto limpio original, tipo de perturbación, intensidad, semilla, posiciones modificadas, texto perturbado. Métrica: \(\Delta_{\text{robustez}} = (\mathrm{BPB}_{\text{perturbado}} - \mathrm{BPB}_{\text{limpio}}) / \mathrm{BPB}_{\text{limpio}}\). Esta evaluación es secundaria: no integra la hipótesis confirmatoria de la Fase 2 (BPB, BLiMP, reversión de strings).

## 7. Normalización

**Se conserva**: mayúsculas/minúsculas, puntuación, saltos de línea, espacios internos, caracteres Unicode válidos, errores ortográficos naturales, números, nombres propios.

**Se elimina o corrige únicamente**: documentos vacíos, bytes UTF-8 inválidos, contenido binario, HTML/boilerplate excesivo, repeticiones mecánicas extremas, documentos dominados por navegación/publicidad, PII evidente cuando sea detectable mediante patrones simples, secuencias corruptas.

No se aplica normalización Unicode destructiva sin conservar el original. Se registra explícitamente si se usa NFC, NFKC, o ninguna normalización (se prefiere conservar el texto original y medir sobre sus bytes UTF-8 originales).

## 8. Deduplicación y regla de agrupación documental

**Regla de agrupación** (aplicada antes de asignar splits): documentos derivados de la misma URL/publicación permanecen en el mismo grupo; capítulos del mismo libro pertenecen al mismo grupo; hilos conversacionales no se separan por mensaje; documentos largos fragmentados conservan un identificador de origen común (`document_group_id`). La asignación a splits se hace sobre el grupo completo, nunca sobre fragmentos individuales de un mismo grupo.

**Duplicados exactos**: hash del texto normalizado mínimamente.

**Duplicados aproximados — MinHash, parámetros congelados**:
- unidad: 5-gramas de palabras;
- 128 permutaciones;
- umbral de similitud de Jaccard: 0.8;
- **documentos con menos de 20 palabras** (parámetro explícito, no "a definir después") se deduplican solo por hash exacto, ya que un MinHash sobre tan pocos 5-gramas no es confiable;
- se conserva un solo representante por grupo de casi-duplicados, salvo que sea necesario preservar fragmentos para no perder un documento largo cuya continuación fue detectada como casi-duplicado de otro fragmento.

Estos parámetros se validan manualmente sobre una pequeña muestra de pares detectados (revisión humana de que efectivamente son casi-duplicados), pero **no se ajustan usando resultados del modelo entrenado**.

## 9. Corpus de entrenamiento del tokenizador

$$
T_{\text{tok}} = \min(B_{\text{train}}, T_{\max}), \quad T_{\max} = 1\ \text{GiB (límite superior, no garantía de viabilidad)}
$$

\(T_{\max} = 1\) GiB es un **límite superior**, no una afirmación de que ese tamaño sea operativamente viable en la laptop sin medirlo. Antes de fijar el tamaño definitivo:

> Se realiza primero una prueba con una muestra menor (por ejemplo, 50–100 MiB) para medir tiempo de entrenamiento del tokenizador y consumo de RAM en la laptop. Con esa medición se decide si 1 GiB es alcanzable en tiempo razonable o si el tamaño definitivo debe ser menor. El tamaño definitivo se fija **antes de comparar resultados entre tokenizadores** y es **idéntico para todos** (BPE, Unigram si se incluye, y método propuesto).

**Nunca se entrena el tokenizador sobre**: validación, test in-domain, tests de transferencia, BLiMP, reversión, SST-2, ni documentos perturbados. La política de caracteres especiales, BOS/EOS, padding, unknown token, byte fallback y normalización previa debe ser idéntica entre BPE y el método propuesto, salvo que alguna sea parte constitutiva del método propuesto — en ese caso se registra explícitamente como componente del método, no como artefacto no controlado.

## 10. Control de contaminación

Antes de congelar los splits, se buscan coincidencias exactas y aproximadas entre el corpus de entrenamiento y: BLiMP, SST-2 (si se usa), plantillas/ejemplos de reversión de strings, y los propios conjuntos de validación/test/transferencia.

**Definición operacional de reversión dentro y fuera de rango** (necesaria para que el control de contaminación sea verificable):
- **Dentro de rango**: cadenas de longitud entre el mínimo y el máximo usados durante el entrenamiento supervisado de la tarea (por ejemplo, 3–12 caracteres, a fijar exactamente al implementar la tarea), generadas con una semilla distinta a la de entrenamiento y nunca vistas durante ese entrenamiento.
- **Fuera de rango**: cadenas de longitud estrictamente mayor al máximo usado en entrenamiento (por ejemplo, 13–24 caracteres), para medir generalización a longitudes no vistas.

En ambos casos, no basta con que las respuestas (la cadena invertida) difieran de las de entrenamiento: las cadenas de entrada mismas deben ser distintas, generadas con distribución y semilla propias del conjunto de test, para evitar que el modelo haya memorizado el patrón de una cadena de entrenamiento con una respuesta ligeramente distinta.

## 11. Controles de calidad antes de congelar

Informe por split con: cantidad de documentos, bytes UTF-8, distribución por fuente y estrato, media/mediana/p95/p99 de longitud en bytes, porcentaje de caracteres ASCII y no ASCII, proporción de dígitos, cantidad de líneas, tasa de duplicados removidos, idiomas detectados, documentos eliminados y motivo, checksums de cada archivo final, y el exceso registrado por el algoritmo de asignación de splits (sección 5). No se reportan tokens por split en esta fase: dependen del tokenizador y se calculan después, por separado para cada método candidato.

## 12. Manifiesto documental

Cada documento recibe un identificador estable:

$$
\mathrm{doc\_id} = \operatorname{SHA256}(\text{fuente} \,\Vert\, \text{identificador original})
$$

**Campos del manifiesto** (un registro por documento):

| Campo | Propósito |
| --- | --- |
| `doc_id` | Identidad estable |
| `source` | Procedencia (shard/colección de Dolma) |
| `domain` | Estrato o colección retenida asignada |
| `split` | División asignada (train/val/test in-domain/transferencia 1/transferencia 2/perturbado) |
| `byte_length` | Longitud original en bytes |
| `document_group_id` | Control de duplicados y documentos relacionados |
| `source_snapshot` | Versión de Dolma (de la tabla de la sección 2) |
| `license` | Trazabilidad |
| `checksum` | Verificación de integridad |
| `filter_flags` | Razones de inclusión o exclusión |

Todos los tokenizadores candidatos reciben los archivos identificados por este mismo manifiesto congelado.

## 13. Prompts de latencia: derivados del corpus, con frontera UTF-8 correcta

Los prompts para benchmarking de prefill (Fase 2: 512 B, 2 KiB, 8 KiB) se seleccionan mediante hash a partir de test in-domain, antes de medir los modelos.

**Regla corregida de construcción del segmento** (una longitud exacta en bytes y una frontera UTF-8 válida pueden ser incompatibles si el byte objetivo cae en medio de un carácter multibyte):

> Se toma el **prefijo más largo que no supere la longitud objetivo y termine en una frontera UTF-8 válida** (nunca se corta un carácter multibyte a la mitad). Se registra la **longitud real** de ese prefijo (puede quedar hasta 3 bytes por debajo del objetivo) y se usa esa cantidad real, no la nominal, para normalizar la latencia medida (ms/KiB se calcula sobre la longitud real del segmento). No se agregan espacios de relleno ni se excluyen documentos con caracteres Unicode para forzar una longitud exacta.

**La misma lista de segmentos** (con sus longitudes reales registradas) se utiliza para ambos finalistas, de modo que la medición de latencia queda cubierta por el manifiesto congelado y es reproducible.

## 14. Entregables de la Fase 3

1. Ficha de procedencia y licencias, incluyendo la tabla de versión de Dolma y rutas/identificadores reales por estrato y por colección de transferencia (sección 2), y cualquier desviación de la mezcla registrada (sección 3).
2. Configuración de fuentes y proporciones (congelada, sección 3).
3. Pipeline reproducible de filtrado (normalización, deduplicación, MinHash con parámetros congelados).
4. Manifiesto documental congelado (campos de la sección 12).
5. Los seis splits: train, validación, test in-domain, test de transferencia 1 (biomédico o alternativa), test de transferencia 2 (legal o alternativa), test perturbado.
6. Conjunto pareado de perturbaciones (2.000 documentos, sección 6).
7. Informe de estadísticas por bytes (sección 11).
8. Auditoría de contaminación, con las definiciones de reversión dentro/fuera de rango (sección 10).
9. Checksums y semillas (asignación de splits, MinHash, perturbaciones).
10. Decisión final sobre \(B_{\max}\), tamaño de corpus y número de épocas (de la Fase 2).
11. Resultado de la prueba de tamaño de \(T_{\text{tok}}\) (tiempo y memoria medidos en la laptop, sección 9) y el valor definitivo elegido.
12. Lista congelada de segmentos para benchmarking de latencia, con sus longitudes reales (sección 13).