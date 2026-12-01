# Resultados auditados de desarrollo en Dolma xl/32K

La matriz de ocho corridas de [#17](https://github.com/estanislaomolina/information-guided-bpe/issues/17) se verificó sobre `model_dev`, con 23.038 documentos, 12.590 grupos y 67.108.823 bytes. Cada modelo procesó una época de 7.773.977.386 bytes. BPE e información usan las semillas 0, 1 y 2. BPE-A y dispersión son controles descriptivos con la semilla 0.

## T2 · Calidad predictiva, tokens y variación de la pérdida

| Método | Semilla | BPB final | BPB a igual cómputo | Tokens en desarrollo | CV de la pérdida final |
| --- | ---: | ---: | ---: | ---: | ---: |
| BPE | 0 | 1,300537 | 1,300537 | 14980388 | 0,827572 |
| BPE | 1 | 1,301945 | 1,301945 | 14980388 | 0,828918 |
| BPE | 2 | 1,301694 | 1,301694 | 14980388 | 0,828499 |
| Información | 0 | 1,302056 | 1,301565 | 14984171 | 0,828166 |
| Información | 1 | 1,302778 | 1,302472 | 14984171 | 0,827402 |
| Información | 2 | 1,300361 | 1,299363 | 14984171 | 0,828852 |
| BPE-A | 0 | 1,300703 | No alcanzado | 14980486 | 0,827903 |
| Dispersión | 0 | 1,299721 | No alcanzado | 14979463 | 0,829865 |

| Política | Razón de bits información/BPE | Cambio relativo de BPB | IC conservador del 95 % para el cambio |
| --- | ---: | ---: | ---: |
| Final de ?poca | 1,000261 | 0,026 % | -0,258 % a 0,310 % |
| Igual cómputo | 0,999801 | -0,020 % | -0,366 % a 0,326 % |

El estimando agrupa los bits sobre los mismos bytes y empareja las semillas. El intervalo conservador combina el bootstrap cruzado de semillas y grupos con 10.000 réplicas y el intervalo t entre semillas. Ambos intervalos incluyen una diferencia de cero. En cada política, la semilla 2 favorece a información y las semillas 0 y 1 favorecen a BPE. El resultado de desarrollo es inconcluso respecto de una mejora y de la equivalencia. El CV de pérdida describe cada modelo.

### T2 · H2, variación de la pérdida por token

| Política | Cambio del CV frente a BPE | IC conservador del 95 % |
| --- | ---: | ---: |
| Final de época | −0,023 % | −0,369 % a +0,323 % |
| Igual cómputo | +0,413 % | −0,168 % a +0,993 % |

Para reproducir, verificar los archivos de pérdidas con los recibos de la auditoría. Para cada semilla y política, agregar los momentos de `h2.document_moments` por grupo de host/copias usando los grupos en el `doc_bits.npz` final auditado. Verificar que los bits por documento, la cobertura de bytes y el CV coincidan con los recibos de cada política. Pasar las matrices de tres semillas por 12.590 grupos a `h2.assess_cv_ratio` con 10.000 réplicas y semilla 20261121. El estimando es la media de las razones de CV entre semillas emparejadas. Ambos intervalos incluyen cero en escala de cambio. El análisis de desarrollo queda inconcluso para H2.

## T3 · Números en desarrollo

| Política | Categoría | Bytes | ΔBPB información − BPE | IC conservador 95 % de la razón | Contribución al ΔBPB global |
| --- | --- | ---: | ---: | ---: | ---: |
| Final de época | Números | 565.080 | −0,009450 | 0,980367 a 1,012711 | −0,000080 |
| Final de época | Resto | 66.543.743 | +0,000423 | 0,997708 a 1,002949 | +0,000420 |
| Igual cómputo | Números | 565.080 | −0,037826 | 0,968743 a 1,003449 | −0,000319 |
| Igual cómputo | Resto | 66.543.743 | +0,000061 | 0,996836 a 1,003258 | +0,000060 |

Los números cubren 565.080 bytes (0,84 %). La diferencia puntual favorece a información en esos bytes bajo ambas políticas. Los intervalos incluyen la razón 1. En el corte a igual cómputo, el aporte numérico compensa el aumento puntual del resto del texto. El diagnóstico mide una asociación con la categoría. Las fronteras de token y la posición en la ventana pueden contribuir a ese patrón.

Para reconstruir, etiquetar `model_dev` con `categories.numbers` y agregar por documento con `scale_categories.aggregate_documents`, dejando vacía la tercera categoría. Repartir la pérdida de cada token proporcionalmente a los bytes que cruza. Verificar los hashes de resultados, pérdidas y recibos, conservar el orden de grupos del desarrollo auditado y comprobar que los bits reconstruidos coincidan por documento y que las contribuciones sumen el contraste global. Aplicar `scale_categories.contrast` con las tres semillas, 10.000 réplicas por grupos de host/copias, semilla 20261109 y tolerancia descriptiva por documento de 0,001 BPB. Las cifras y los intervalos completos están en el [registro T3](datos/main_development_numbers_v1.json). Las etiquetas de entidades e idioma requieren la validación de #32.

## T5 · Cómputo de entrenamiento

| Método | Semilla | FLOPs finales (×10¹⁸) | Horas registradas por el entrenador | Pico asignado de memoria (GiB) |
| --- | ---: | ---: | ---: | ---: |
| BPE | 0 | 1,192735 | 11,05 | 5,58 |
| BPE | 1 | 1,192735 | 11,06 | 5,62 |
| BPE | 2 | 1,192735 | 11,09 | 5,54 |
| Información | 0 | 1,193054 | 11,20 | 5,58 |
| Información | 1 | 1,193054 | 11,20 | 5,59 |
| Información | 2 | 1,193054 | 11,28 | 5,64 |
| BPE-A | 0 | 1,192728 | 11,05 | 5,64 |
| Dispersión | 0 | 1,192651 | 11,19 | 5,64 |

El contador del entrenador suma 89,12 h en las ocho corridas y acumula el tiempo registrado a través de reanudaciones. Puede incluir evaluaciones dentro del bucle y su alcance se limita al tiempo registrado por el entrenador. Los seis modelos del contraste principal alcanzaron su corte. Los dos controles terminaron la época por debajo del umbral. El registro conserva el estado y el exceso de FLOPs del primer corte, cuando aplica.

Los [registros de ejecución](datos/main_development_sessions_v1.json) documentan la finalización de las ocho corridas. Se verificaron los hashes de los tres paquetes de evidencia y se cotejaron siete logs del lanzador BPE y cinco recibos del lanzador del equipo. Los resultados finales registran reanudación en BPE s0–s2 e información s0–s1. Los logs BPE registran tres interrupciones con guardado. Hay dos sesiones de información sin hora de cierre ni intentos registrados en su recibo. Los recibos finales posteriores documentan la finalización de ambas corridas. Las 89,12 h son las que registra el entrenador y el trabajo perdido en sesiones incompletas queda sin cuantificar.

## Reconstrucción y alcance

El [registro de resultados](datos/main_development_v1_results.json) conserva los hashes, los contrastes y el costo observado por corrida. Se usó `scale_audit.audit` con `configs/scale_main_v1.json`, 10.000 réplicas y el código del commit `68a8cce`. Para reproducir, reunir las ocho salidas en `outputs/main_streams_v1/` y restaurar el train, el desarrollo, los cuatro tokenizadores y los flujos codificados de la entrega de insumos. Los archivos grandes permanecen en [Drive](https://drive.google.com/drive/folders/1JSQLIb0DiNxYFZGjCDSyI8a3SSpHXknx).

Estas filas complementan el [contrato de resultados](datos/results_contract_v1_summary.json). La desagregación por categorías y las capacidades finales siguen sus evaluaciones específicas. La evaluación confirmatoria en la reserva corresponde a [#18](https://github.com/estanislaomolina/information-guided-bpe/issues/18).
