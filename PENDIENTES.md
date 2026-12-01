# Pendientes del proyecto

Estado al 30 de noviembre de 2026.

Los notebooks describen lo que se hizo. Los pendientes que tenían sus textos, escritos en distintas etapas entre octubre y noviembre de 2026, se sacaron de los notebooks y se reúnen acá con su estado actual. El seguimiento de cada tarea sigue en las issues del repositorio, empezando por la de coordinación, [#10](https://github.com/estanislaomolina/information-guided-bpe/issues/10). Cuando cambia el estado de un pendiente, se actualiza primero su issue y después este archivo.

Las referencias a notebooks usan la numeración actual: «`07_regimen_principal`, sección 04, apartado 15» es el subtítulo `### 15.` de la sección `## 04 ·` de ese notebook.

## 1. Lo que sigue abierto

| Pendiente | Issue | Estado |
| --- | --- | --- |
| Evaluación final sobre la cohorte independiente: BPB (H3), CV de información (H1) y de la pérdida (H2) con intervalo, y tablas T1–T5 con los modelos principales | [#18](https://github.com/estanislaomolina/information-guided-bpe/issues/18), [#36](https://github.com/estanislaomolina/information-guided-bpe/issues/36) | Depende de #17. Los contratos de las tablas están en `07_regimen_principal`, sección 05. |
| BLiMP y reversión de cadenas con los modelos principales, con los márgenes de no inferioridad de −2 y −3 pp | #18 | Depende de #17. Los procedimientos están congelados en `08_capacidades_y_h4`, sección 02, apartado 5. |
| Abrir el test: combinar el registro de reservas con el histórico y registrar el consumo (`consume()`) antes de la lectura predictiva | #18 | Pendiente de la evaluación final. La cohorte aceptada está en `08_capacidades_y_h4`, sección 02, apartado 4. |
| Decidir cómo se informan las capacidades con tres semillas: el criterio conservador puede no certificar no inferioridad aunque la diferencia real sea cero | [#15](https://github.com/estanislaomolina/information-guided-bpe/issues/15), #18 | Planteado en la revisión del PR #63. Sin decisión registrada. |
| Paper con los resultados principales | [#40](https://github.com/estanislaomolina/information-guided-bpe/issues/40) | Desarrollo y discusión en el [PR #74](https://github.com/estanislaomolina/information-guided-bpe/pull/74). Resultados confirmatorios pendientes en #18. |
| Piloto de Scaffold: revisar y fusionar el PR #69, y agregarlo como sección de `10_extensiones_vocabulario` | [#16](https://github.com/estanislaomolina/information-guided-bpe/issues/16) | El PR #69 espera revisión. |
| Registrar en el plan del equipo el cambio de alcance de la extensión a varios idiomas | [#37](https://github.com/estanislaomolina/information-guided-bpe/issues/37), [#38](https://github.com/estanislaomolina/information-guided-bpe/issues/38) | No figura en `docs/plan-trabajo-equipo.md`. |

## 2. Posibilidades que no se hicieron

No bloquean nada y no tienen presupuesto asignado. Quedan como ideas, no como compromisos.

| Idea | Dónde surgió |
| --- | --- |
| Medir la variación entre corridas repetidas con la misma semilla en la GPU. La variación entre semillas sí se informa en `02_experimentos_opus` y `05_piloto_dolma`. | `02_experimentos_opus`, sección 01 |
| Una prueba de desarrollo nueva, con más soporte, sobre el indicio de menor pérdida en los números de noticias/inglés | `03_medicion_y_diagnostico`, sección 04 |
| Migrar los experimentos con OPUS al motor incremental. Siguen usando la referencia lenta. | `04_tokenizadores_a_escala`, sección 01 |
| Repetir la intervención en embeddings con los modelos `xl`, separar el efecto de entrada del de salida y llevar una fila resumida a T4 | `05_piloto_dolma`, sección 04 |
| Repetir la auditoría del corpus principal desde archivos en el laboratorio. En cambio, los insumos se copiaron y verificaron por SHA-256 allí antes de lanzar #17. | `06_datos_dolma`, sección 02 |
| Probar la miopía de BPE en otra escritura de dos bytes, repetir el control al azar con modelos en más idiomas y ver si el efecto del ruso se mantiene con 32K | `09_extension_multilingue`, sección 02 |
| Validar un NER más preciso y anotar una muestra de Dolma con texto en otros idiomas, para llevar entidades e idioma a H4 confirmatoria con grupos nuevos | `08_capacidades_y_h4`, sección 03 |
| ByteSpan con el método «seeding», que acercaría su compresión a la de BPE | `10_extensiones_vocabulario`, sección 01 |

## 3. Pendientes ya resueltos

| Tarea | Issue | Resultado |
| --- | --- | --- |
| H4 completa y alcance de sus categorías | [#32](https://github.com/estanislaomolina/information-guided-bpe/issues/32) | Detectores reales medidos en WNUT17, FLORES-200 y 64 documentos de Dolma. El NER no llega a la precisión de 0,8 y el gold de Dolma no tiene texto en otro idioma. Antes del test, H4 confirmatoria quedó limitada a números y entidades e idioma son exploratorios (`configs/h4_scope_decision_v1.json`, `08_capacidades_y_h4`, sección 03). |
| Comparación principal en desarrollo | [#17](https://github.com/estanislaomolina/information-guided-bpe/issues/17) | Ocho corridas auditadas. BPB, H2 y costos en #73. Números y sesiones en #77. La evaluación confirmatoria pertenece a #18. |
| Comparación a igual cómputo en desarrollo | #17 | Seis modelos principales alcanzaron el corte y los dos controles terminaron por debajo. El contraste de desarrollo fue inconcluso. |
| Decisión de escala de Scaffold+SA | [#39](https://github.com/estanislaomolina/information-guided-bpe/issues/39) | La extensión queda como piloto exploratorio, sin escala ni test. El código del piloto continúa en revisión en #69. |

Lo que los textos daban como pendiente y se hizo después, con dónde está.

### `02_experimentos_opus`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 01 | Implementación incremental de los conteos para llegar a 32K | `04_tokenizadores_a_escala`, sección 01 |
| 02 | Controles BPE-A y aleatorio, más muestras, sensibilidad de parámetros en train/desarrollo y evaluación independiente | Secciones 04 (desarrollo, controles y reserva) y 05 (inicialización y réplicas) |
| 03 | Profundizar controles y sensibilidad de α y orden; bootstrap jerárquico | Secciones 04 y 05; intervalo conservador en `03_medicion_y_diagnostico`, sección 03 |
| 05 | Completar la matriz de 72 modelos | Completada en la misma sección |
| 05, 06, 08 | BLiMP, reversión de cadenas, intervalos e igual cómputo | Preparados en `08_capacidades_y_h4` (sección 02), `03_medicion_y_diagnostico` (sección 03) y `07_regimen_principal` (sección 02). Su aplicación a los modelos principales sigue abierta (§1). |
| 06 | Formular una hipótesis sobre qué fusiones ayudan al aprendizaje | Sección 07 (cohesión predictiva) |
| 07 | Evaluar si los efectos sobreviven a más semillas y otros grupos de desarrollo | Sección 08 (seis semillas) |

### `03_medicion_y_diagnostico`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 01 | Extender la descomposición a más semillas y controles, y elegir ejemplos cualitativos | Sección 04; `05_piloto_dolma`, sección 02 |
| 01 | Separar el efecto de la ventana de contexto | `05_piloto_dolma`, sección 03 |
| 01, 04 | Entidades y detección de idioma | Abierto (§1, #32) |
| 02 | Intervalo por grupos con pérdidas por documento | `05_piloto_dolma`, sección 01 (bootstrap cruzado por semillas y grupos) |
| 02 (plan) | Codificación por bloques, presupuesto de cómputo y estado para auditar | `07_regimen_principal`, secciones 01, 02 y 04 |
| 02 (plan) | Adaptar SA a grupos de host en lugar de repositorios | `10_extensiones_vocabulario`, sección 02 |
| 02 (plan) | Datos y calibración del principal, selección final, ByteSpan, contexto e igual cómputo | `06_datos_dolma`; `07_regimen_principal`, secciones 01–04; `10_extensiones_vocabulario`, sección 01; `05_piloto_dolma`, sección 03 |
| 03 | Acordar intervalo confirmatorio, cantidad de semillas y grupos | Protocolo congelado, `07_regimen_principal`, sección 04: intervalo conservador, semillas 0–2 y grupos por host |
| 03 | Calibrar el diseño concreto | Parcial: tabla de diseño en la sección 03; no hay una calibración específica del régimen principal |
| 04 | Definir corpus y pretokenización y hacer el piloto a mayor vocabulario | `04_tokenizadores_a_escala` y `05_piloto_dolma`, sección 01 |

### `04_tokenizadores_a_escala`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 01 | Protocolo de datos de Dolma | `06_datos_dolma` |
| 01 | Dispersión en el motor incremental | Sección 03 |
| 01, 03 | ByteSpan | `10_extensiones_vocabulario`, sección 01 |
| 01 | Fijar α con train y desarrollo | `07_regimen_principal`, sección 03 |
| 02 | Escala del corpus para modelos grandes | `06_datos_dolma`, sección 02. El test final sigue abierto (§1). |
| 03 | Comparación neuronal de las otras reglas | BPE-A y dispersión entran al régimen principal con una semilla (#17, en curso) |

### `05_piloto_dolma`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 01 | Diferencias por categorías y documentos, y análisis cualitativos | Sección 02 |
| 01 | Corpus y diseño de los modelos grandes | `06_datos_dolma`; `07_regimen_principal` |
| 02 | Sensibilidad al contexto comparable en bytes | Sección 03 |
| 03 | Propuesta de evaluación con contexto comparable para los modelos nuevos | Adoptada en el protocolo congelado (`docs/protocolo-escala-principal.md`): sensibilidad predeclarada |

### `06_datos_dolma`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 01 | Acordar fuentes, cuotas y exposición | Sección 02 |
| 01 | Leer la muestra del tokenizador en streaming | Sección 02 (lectura por prefijo) |
| 01, 02 | Elegir orden de la señal y α con train y desarrollo | `07_regimen_principal`, sección 03 |
| 02 | Cruce con las fuentes reservadas | `08_capacidades_y_h4`, sección 02, apartado 4. Se excluyeron grupos de la cohorte de evaluación; train no se modificó y no hizo falta una versión nueva del corpus. |

### `07_regimen_principal`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 01 | Política de igual cómputo | Sección 02; política y margen en la sección 04, apartado 15 |
| 01 | Verificar en S004 la reanudación con CUDA, la memoria y la velocidad | Sección 01, apartado 11 |
| 01 | Configuración real del régimen principal | Sección 04 |
| 01 | Horarios de mantenimiento | Sección 01, apartado 10: se retiró el corte implícito de las 07:00 |
| 01 | Snapshot del corpus y tokenizadores finales | Sección 03 |
| 01 | Presupuesto de horas de GPU | Decidido en la sección 04, apartado 14: no hay techo total obligatorio |
| 02 | Verificar la ruta de igual cómputo con tokenizadores reales e integrarla en T2/T5 | Tokenizadores reales en la sección 04; tablas en la sección 05. La ejecución en CUDA va con #17 (§1). |
| 03 | Ejecutar la selección y construir los tokenizadores | Sección 03, apartados 11 y 13 |
| 03 | Corregir el worker huérfano tras SIGTERM | Sección 03, apartado 14 |
| 03 | Auditoría externa de reservas (#31) | `08_capacidades_y_h4`, sección 02, apartado 4 |
| 04 | Persistencia de `/scratch` y respaldo de checkpoints | Sección 04, apartado 15: respaldo local verificado de dos generaciones después de cada sesión |
| 04 | Inventario y asignación de otros hosts, y despliegue | Hecho en #17: reparto entre el equipo en `labo-s004-05` y `labo-s004-14` |

### `08_capacidades_y_h4`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 02 | Obtener el BLiMP oficial | Apartado 10 |
| 02 | Definir la tarea final de reversión y el umbral de «claramente por encima del azar» | Apartado 10: versión 2, límite inferior de Wilson más 1 pp |
| 02 | Cruce sobre las reservas reales | Apartado 9 |
| 02 | Semillas e intervalo de no inferioridad | Protocolo congelado, `07_regimen_principal`, sección 04 (ver la decisión abierta en §1) |

### `09_extension_multilingue`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 01 | Revisión del protocolo, idiomas y matriz | Aprobados en #37 y #38 |
| 01 | Entrenar los modelos y decidir el eje de poco texto | Sección 02: 84 modelos en CPU, con 2, 8 y 32 MiB en inglés, finés y ruso |
| 02 | Revisión de María | PR #46, fusionado el 28/11/2026 |

### `10_extensiones_vocabulario`

| Sección | Pendiente | Dónde se resolvió |
| --- | --- | --- |
| 01 | Repetir la comparación con la muestra y la señal finales | Sección 01, apartado 5 |
| 01 | Medir el vocabulario efectivo de las reglas de fusión | Sección 02 (piezas sin uso en desarrollo) |
| 01 | Llevar las filas de ByteSpan a T1 | `07_regimen_principal`, sección 05 |
| 02 | Decisión del equipo sobre #16 | SA descartado en este corpus; piloto de Scaffold y Scaffold+información en el PR #69 (§1) |
