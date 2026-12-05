# Aclaraciones para el equipo

## Cierre experimental

La evaluación independiente del TP se completó en #76. El piloto Scaffold y las rondas exploratorias iniciales quedaron integrados en #69 y #80. La continuación RC-BPE, identificada como `R28` en los recibos históricos, sus resultados a 2K y 32K y su auditoría están en el [runbook](research/rc_bpe/r28-verificacion-runbook.md). Los comandos y estados que siguen corresponden a sus fechas de registro. El estado actual y los respaldos se consultan en [PENDIENTES.md](PENDIENTES.md) y el [inventario](docs/inventario-respaldos.md).

## Piloto separado de combinaciones en CPU

Ronda 1 en `research/piloto-tokenizacion-cpu`. Probamos si la cohesión predictiva en subwords complementa reservar 96 de 768 piezas para fusiones tardías de pretokens completos. La hipótesis y las cuatro ablaciones figuran en el notebook 11.

### Búsqueda del 30 de noviembre de 2026

Consultas realizadas:

- `tokenization language model bits per byte equal bytes SuperBPE Scaffold-BPE PathPiece primary paper`
- `BPE predictive cohesion information gain Scaffold BPE dispersion tokenizer pruning minimum description length combination`
- `"SuperBPE" "Scaffold-BPE" combination pruning superword github`
- `"SuperBPE" "predictive cohesion" information gain contextual surprisal merge selection`
- `"superword" BPE cross word boundary merges predictability conditional surprisal weighted paired minimum description length`
- `"BoundlessBPE" "predictive cohesion" conditional probability phrase merge PMI tokenizer`
- `"BoundlessBPE" "pointwise mutual information" supermerges predictability`
- `"BoundlessBPE" "Scaffold-BPE" pruning supermerge github official`
- `tokenization multiword expressions adjacent full word merge asymmetric prediction conditional surprisal discount BPE vocabulary language model`
- `"BoundlessBPE" GitHub official Bostrom tokenizer`
- `"BoundlessBPE" "cohesion" "predictive" merge selection byte n gram`
- `"SuperBPE" "cohesion" "information-guided" n-gram subword merge cross word`

BoundlessBPE es lo más cercano. Discute PMI como caracterización y selecciona fusiones normales y supermerges por frecuencia en la misma etapa. Su repositorio incluye supermerges con borrado. SuperBPE permite cruces parciales en su segunda etapa. Kumar y Thawani reemplazan piezas infrecuentes por expresiones multiword para traducción. PathPiece minimiza el número de piezas durante la codificación. En los resultados consultados no apareció el equivalente operativo de congelar una base aprendida con cohesión cruzada de bytes y ordenar una segunda etapa de pretokens completos por ahorro sin superposición. La novedad es potencial y se limita a la búsqueda indexada y las fuentes primarias encontradas. [BoundlessBPE](https://openreview.net/pdf/e812cb86f37b3a79329043b3b6b9ab1bc1033cfd.pdf) · [Repositorio oficial](https://github.com/kensho-technologies/boundlessbpe) · [SuperBPE](https://arxiv.org/abs/2503.13423) · [Kumar y Thawani](https://aclanthology.org/2022.insights-1/) · [PathPiece](https://aclanthology.org/2024.emnlp-main.40/)

### Ejecución y continuidad

El piloto toma documentos completos de hasta 16 KiB, un prefijo de al menos 512 KiB de train y prefijos de al menos 128 KiB en dos mitades disjuntas por hash de grupos de model_dev. El desarrollo histórico del proyecto utilizó model_dev. La segunda mitad se interpreta como verificación interna con grupos nuevos para la selección de este piloto.

El Transformer de CPU tiene dos capas, ancho 96, cuatro cabezas, contexto 64, batch 16, tasa 0,001 e inicialización por pieza. El presupuesto primario es de dos épocas, 1.049.588 bytes por brazo y semilla en la muestra medida. Igual cómputo usa el primer cruce de los FLOPs finales de BPE dentro del presupuesto de exposición y registra si el exceso queda dentro del 1 %. El filtro de desarrollo exige razón de bits ≤ 0,98 para la combinación con semilla 0. La verificación usa las semillas emparejadas 0, 1 y 2 y el bootstrap cruzado de 10.000 réplicas por grupos y semillas con intervalo conservador.

Desde la raíz del repositorio:

```powershell
$pythonPiloto = '../.tools/audit-venv/Scripts/python.exe'
$datosPiloto = '../entregas/auditoria_main_v1/data/dolma_scale_main_v1'
$salidaPiloto = 'outputs/tokenization_cpu_pilot'
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r1-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r1-intrinsic-repeat.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --data $datosPiloto --stage development --output "$salidaPiloto/r1-development.json"
```

Los filtros intrínsecos tardaron 16,69 y 16,62 s y coincidieron en muestras, huellas y conteos. En la réplica, la señal costó 1,83 s y BPE, cohesión, fusiones tardías y combinación costaron 0,56, 0,80, 5,58 y 5,78 s. El intento de desarrollo se detuvo antes del entrenamiento con `No module named 'torch'`. Python 3.14.3 carece de PyTorch, el caché de ruedas está vacío y el índice oficial CPU devolvió `WinError 10013` al intentar conectarse.

Para continuar, apuntar `$pythonPiloto` a un entorno local con NumPy y PyTorch CPU y repetir el comando de desarrollo. Si la combinación supera el filtro, ejecutar:

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --data $datosPiloto --stage verification --development-result "$salidaPiloto/r1-development.json" --output "$salidaPiloto/r1-verification.json"
```

Si falla el filtro, separar el cambio en tokens/byte de bits/token y revisar números y resto. El ahorro neto pequeño pese al uso de la segunda etapa motiva estudiar reasignación de piezas de uso residual. Para esa hipótesis se requiere una búsqueda específica de equivalentes frente a BoundlessBPE con borrado, Scaffold y PickyBPE antes de decidir la siguiente ronda.

### Ronda 2 · Dispersión y camino mínimo

La ronda 1 quedó archivada tras el filtro intrínseco. PyTorch 2.12.1+cpu quedó instalado en Python 3.14.3 y verificamos un paso de AdamW en CPU.

Consultamos `MinGram minimalist unigram tokenizer arxiv github BPE bits byte goldfish`, `MinGram "BPE" "cohesion" predictive merge seed unigram contextual segmentation tokenizer`, `"MinGram" "dispersion" tokenizer seed group frequency "SA-BPE"`, `"MinGram" "source-attributed" tokenizer seed BPE "dispersion" OR "group-balanced"` y `"PathPiece" source diverse BPE initial vocabulary document dispersion SA-BPE Unigram tokenization seed`.

MinGram usa una semilla BPE, dos actualizaciones de conteos sobre caminos mínimos y poda en un paso. En ClimbMix reporta 0,7123 BPB frente a 0,7138 de BPE, una ventaja de alrededor de 0,21 %. La escala, la codificación SCRIPT y el régimen de exposición de ese trabajo difieren del piloto. Nuestra hipótesis es que la semilla de dispersión aporta un conjunto de candidatos distintos antes de podar por uso, y la codificación de camino mínimo puede recuperar piezas que la trayectoria de fusiones no emite. Buscamos la combinación con dispersión por grupos del proyecto dentro de un filtro de ahorro de 0,9. En los resultados indexados y el preprint revisado no encontramos ese antecedente específico. PathPiece estudia semillas BPE, Unigram y n-grama. El código oficial de MinGram documenta la variante con SCRIPT. La novedad es potencial y se limita a las fuentes consultadas. [MinGram](https://arxiv.org/html/2606.27019v1) · [Repositorio oficial](https://github.com/sanderland/script_tok) · [PathPiece](https://aclanthology.org/2024.emnlp-main.40/)

Los cuatro brazos conservan GPT-2, bytes y tamaño de vocabulario. En los dos brazos de camino mínimo usamos 589 fusiones en la semilla y conservamos 512 piezas aprendidas después de la poda. Conservamos los 256 bytes y aplicamos piso de conteo 1 al desempate por frecuencia. La comparación con dispersión y BPE permite medir por separado el cambio de semilla. El cambio de codificación actúa dentro de cada pretoken mediante camino mínimo en lugar de aplicar el orden de fusiones. Se conserva el presupuesto de modelo y se ejecuta con `--round 2` y las salidas `r2-intrinsic.json`, `r2-development.json` y, si corresponde, `r2-verification.json`.

El filtro intrínseco terminó en 8,10 s. Los cuatro brazos reconstruyeron el texto y pasaron cobertura y determinismo. En el orden BPE, dispersión, camino mínimo y combinación observamos 59.240, 59.366, 58.260 y 58.374 tokens en los mismos 138.115 bytes. Las duraciones de construcción fueron 0,56, 0,99, 1,40 y 1,83 s.

El filtro predictivo de semilla 0 se ejecutó en 68,60 s de punta a punta. El BPB final fue 3,110385 para BPE, 3,113701 para dispersión, 3,079794 para camino mínimo y 3,085830 para la combinación. La combinación redujo el BPB 0,789 % frente a BPE y lo aumentó 0,196 % frente a camino mínimo. Con camino mínimo, los bits por token subieron pese al ahorro de tokens. La mejora vino del resto del texto y el BPB en los 973 bytes numéricos subió de 5,412 a 5,513 con la combinación. Los brazos de camino mínimo terminaron su exposición antes de cruzar el cómputo de BPE. Dispersión cruzó con exceso de 0,201 % y obtuvo un BPB 0,117 % mayor que BPE en ese corte. Cada modelo tardó entre 12,67 y 14,44 s. La combinación queda fuera de la verificación por el filtro del 2 %. La siguiente búsqueda debe ensayar otro mecanismo en lugar de aumentar semillas o ajustar dispersión alrededor de este resultado.

### Rondas 3 y 4 · Filtros intrínsecos

Ronda 3. Agrupamos pretokens GPT-2 contiguos hasta 48 bytes por bloque, sin cruzar saltos de línea, tabulaciones u otros separadores Unicode distintos del espacio ASCII. Un pretoken mayor de 48 bytes queda entero. El intercambio interno espacio/NUL permite reutilizar el motor del proyecto y se invierte al construir el vocabulario entregado al modelo. Comparamos BPE, bloques con BPE, camino mínimo con GPT-2 y bloques con camino mínimo. Hipótesis: el nuevo espacio de candidatas permite agrupar fragmentos a través de fronteras, y el camino mínimo aprovecha candidatas que omite la codificación por orden de fusiones.

Consultas: `"MinGram" "SuperBPE" combined minimum path cross word tokenizer pretokenization curriculum`, `"MinGram" "BoundlessBPE" tokenization cross word minimum path pruning` y `"PathPiece" cross word "SuperBPE" relaxed pretokenization minimum tokens unigram segmentation bounded window`. Las fuentes consultadas describen el currículo de SuperBPE, los supermerges selectivos de BoundlessBPE y la referencia de camino mínimo de MinGram con SCRIPT. Tampoco encontramos en esos resultados indexados la configuración de bloques GPT-2 acotados desde la primera fusión y refinamiento por camino mínimo posterior. [SuperBPE](https://arxiv.org/abs/2503.13423) · [BoundlessBPE](https://github.com/kensho-technologies/boundlessbpe) · [MinGram](https://arxiv.org/html/2606.27019v1)

Los cuatro brazos pasaron reversibilidad, cobertura y determinismo. El orden anterior dio 59.240, 61.987, 58.260 y 59.758 tokens sobre los mismos 138.115 bytes. Tardó 34,94 s. La combinación usa 0,87 % más tokens que BPE y 2,57 % más que camino mínimo solo. Cerramos esa configuración sin entrenar.

Ronda 4. Aumentamos el conjunto de candidatas a 1.024 fusiones de semilla y conservamos 512 piezas aprendidas. Hipótesis: la frecuencia por sí sola no mide cuánto pierde una segmentación al quitar una pieza. Ponderamos el aumento de pérdida unigram al sustituir una pieza por su camino mínimo alternativo por su uso observado. Comparamos BPE, dos actualizaciones duras con poda por frecuencia, poda por costo local con conteos iniciales y actualizaciones duras más poda por costo local. Los tres brazos de poda codifican por camino mínimo.

Consultas: `MinGram PathPiece pruning token count combined predictive log likelihood unigram loss resegmentation minimum path hard EM tokenization MinGram-PP` y `"MinGram" tokenization "loss" pruning group held-out predictive compression PathPiece flat score pruning`. MinGram-PP es el antecedente más cercano. Estima aumento de conteo de corpus y poda iterativamente por lotes. SentencePiece Unigram motiva el costo de resegmentar la pieza pero estima frecuencias con EM marginal. No encontramos en los pasajes y resultados indexados consultados el equivalente de dos asignaciones duras por el camino más corto y poda única por costo unigram local del camino alternativo más corto. [MinGram y MinGram-PP](https://arxiv.org/html/2606.27019v1#S3.SS3) · [PathPiece](https://aclanthology.org/2024.emnlp-main.40/) · [SentencePiece](https://aclanthology.org/D18-2012/)

El filtro tardó 11,35 s y todos los brazos pasaron las tres comprobaciones. Observamos 59.240, 58.399, 58.387 y 58.418 tokens. La combinación quedó 1,39 % debajo de BPE en tokens y por detrás de ambos componentes. No pasó al filtro predictivo. El siguiente mecanismo a priorizar es la representación de fronteras o de variantes ortográficas. Marcadores explícitos más MinGram ya se publicaron y deben tratarse como control. En inglés informaron mejoras por debajo de 2 %. [Marcadores explícitos, tabla 4](https://arxiv.org/html/2608.08847#S5)

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 3 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r3-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 4 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r4-intrinsic.json"
```

### Rondas 5 y 6 · Espacio final y segmentación condicional

Ronda 5. Desplazamos el espacio ASCII opcional al final de cada pretoken. Probamos si separar la primera pieza de la presencia de espacio ayuda a reutilizar subwords, con controles de BPE y camino mínimo sobre GPT-2. Consultamos `"trailing space" BPE tokenization pretokenizer "leading space" language model tokenizer suffix whitespace MinGram PathPiece` y `"trailing whitespace" tokenization BPE pretokenization leading trailing space comparison language model GPT tokenization suffix space`. Oh y Schuler reasignan probabilidad de espacios al evaluar un modelo ya entrenado. Land y Meister combinan MinGram con marcadores explícitos, usando SCRIPT y un código de fronteras distinto. En estas fuentes no encontramos un piloto con el regex de espacio final y dos asignaciones duras por camino mínimo sobre bytes. [Oh y Schuler](https://aclanthology.org/2024.emnlp-main.202/) · [Land y Meister](https://arxiv.org/html/2608.08847)

Los cuatro brazos pasaron el filtro en 7,92 s. BPE, espacio final, camino mínimo y la combinación usaron 59.240, 60.163, 58.260 y 59.179 tokens sobre 138.115 bytes. La combinación solo ahorró 0,10 % de tokens frente a BPE y usó 1,58 % más que camino mínimo. Cerramos esa configuración sin entrenar.

Ronda 6. Probamos si escoger segmentaciones con transiciones de tokens más predecibles reduce los bits por token sin perder el ahorro de la poda. El camino minimiza el costo bigrama suavizado dentro de cada pretoken con una penalización fija de un nat por pieza. Estimamos los conteos solo en train, primero con la codificación de origen y luego con una segmentación por costo bigrama. Comparamos BPE, costo bigrama sobre vocabulario BPE, camino mínimo con poda y costo bigrama sobre el vocabulario podado.

Consultamos `subword tokenization bigram language model viterbi segmentation token bigram conditional likelihood tokenizer "Unigram" BPE vocabulary`, `"MinGram" "bigram" tokenization segmentation conditional token minimum path contextual tiebreak` y `subword bigram segmenter minimum token path contextual vocabulary pruning Viterbi tokenizer paper`. SaGe incorpora contexto al construir el vocabulario. WordPiece usa una señal del modelo para elegir fusiones. MinGram desambigua por probabilidad unigram. En las fuentes revisadas no apareció la combinación operativa de poda dura por camino mínimo seguida de una reasignación con costo bigrama suavizado dentro del pretoken. Los resultados de búsqueda sobre segmentación en general impiden atribuir novedad al uso de Viterbi o bigramas. [SaGe](https://aclanthology.org/2023.eacl-main.45/) · [Bostrom y Durrett](https://aclanthology.org/2020.findings-emnlp.414/) · [MinGram](https://arxiv.org/html/2606.27019v1)

El filtro pasó en 12,32 s. BPE, bigrama, camino mínimo y la combinación usaron 59.240, 59.259, 58.260 y 58.369 tokens. La penalización conservó casi todo el ahorro de la poda. Pasamos al filtro predictivo porque el objetivo adicional actúa directamente sobre la elección de las secuencias y no sobre su longitud.

El filtro predictivo de CPU tardó 75,84 s. En el mismo orden, los BPB de semilla 0 fueron 3,110385, 3,097595, 3,079794 y 3,080615. La combinación redujo 0,957 % frente a BPE y aumentó 0,027 % frente a camino mínimo. La señal condicional sola bajó el BPB numérico de 5,412 a 5,329, pero al aplicarla sobre la semilla podada subió a 5,646. La combinación no pasa el umbral. Dado que cambiar la decodificación sobre las mismas piezas no mejoró el mejor desarrollo previo, cerramos esta familia de ajustes y buscamos una intervención que cambie el conjunto de piezas disponibles desde otra fuente.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 5 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r5-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 6 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r6-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 6 --data $datosPiloto --stage development --output "$salidaPiloto/r6-development.json"
```

### Rondas 7 a 9 · Subcadenas y cobertura

Ronda 7. Propusimos n-gramas de bytes de hasta 12 bytes dentro del regex GPT-2 por ocurrencias no solapadas multiplicadas por el ahorro aislado. Comparamos BPE, camino mínimo con semilla BPE, las 512 mejores subcadenas con camino mínimo y una semilla de 4.096 subcadenas refinada por conteos duros y poda sucesiva del 25 % hasta 512. La hipótesis era que una semilla más amplia recuperaría piezas vedadas a las trayectorias de BPE y la poda corregiría redundancias entre ellas.

Consultamos `"MinGram" n-gram seed vocabulary frequency substring overshoot hard EM tokenizer SaGe PathPiece ngrams` y `"PathPiece" frequent n-grams weighted length tokenization seed count savings "MinGram"`. PathPiece ya usa n-gramas y poda por costo de quitar piezas. MinGram usa la semilla BPE y poda por frecuencia. El ensayo combina n-gramas elegidos por ahorro no superpuesto con reestimación por camino mínimo y poda iterativa por uso. En los resultados indexados consultados no encontramos esa combinación de criterios. [PathPiece](https://aclanthology.org/2024.emnlp-main.40/) · [MinGram](https://arxiv.org/html/2606.27019v1)

Los cuatro brazos pasaron el filtro en 16,98 s. Usaron 59.240, 58.260, 64.561 y 59.254 tokens sobre 138.115 bytes. La poda corrigió gran parte del deterioro de las subcadenas aisladas y quedó por detrás de camino mínimo con semilla BPE. Se cerró sin entrenamiento.

Rondas 8 y 9. Usamos las 4.096 subcadenas como candidatas y comparamos BPE, camino mínimo con semilla BPE, cobertura desde bytes y cobertura después de reservar las primeras 64 fusiones BPE. En la ronda 8 se reserva cada intervalo cubierto en el paso en que se elige una pieza. En la 9 se permite resegmentar con las piezas acumuladas, y se estima la ganancia marginal sumando para cada aparición el ahorro de insertarla entre dos caminos mínimos. Las apariciones múltiples en un mismo pretoken pueden contar rutas incompatibles. En ambos casos el codificador final usa camino mínimo. Con las anclas buscamos preservar piezas cortas útiles para muchas segmentaciones y usar el resto del presupuesto para candidatas fuera de la trayectoria BPE.

Consultamos `"multiway" byte pair encoding merge more than two tokens n-gram greedy maximum compression tokenizer vocabulary`, `"GreedTok" "BPE" initialization seed hybrid vocabulary fixed preselected BPE tokens partial GreedTok`, `"partition cover" tokenization "BPE seed" greedy hybrid fixed initial vocabulary tokenizer`, `"direct" greedy tokenization minimum token dynamic programming "ConvexTok" greedy vocabulary marginal reduction BPE warm start` y `"GreedTok" "ConvexTok" "BPE" warm start greedy shortest path vocabulary insertion dynamic programming`. GreedTok fija coberturas y sugiere usar su vocabulario como semilla de otros algoritmos. ConvexTok relaja el problema de vocabulario a un programa lineal. En los resultados indexados y fuentes primarias consultados no encontramos cobertura incremental con anclas BPE fijas y estimación por inserción en caminos mínimos. GreedTok reportó resultados comparables a BPE a igual exposición. [GreedTok](https://arxiv.org/html/2501.06246) · [Repositorio de GreedTok](https://github.com/PreferredAI/pcatt) · [ConvexTok](https://arxiv.org/abs/2605.22821)

Ronda 8. Los cuatro brazos pasaron el filtro en 8,40 s. En el orden anterior usaron 59.240, 58.260, 63.069 y 63.063 tokens. Las anclas apenas cambiaron el resultado, y fijar intervalos produjo una secuencia 6,45 % más larga que BPE. Se cerró sin entrenamiento.

Ronda 9. Los cuatro brazos pasaron en 14,86 s. Usaron 59.240, 58.260, 57.822 y 57.802 tokens en los mismos 138.115 bytes. La combinación redujo los tokens 2,43 % frente a BPE y 0,79 % frente a camino mínimo con semilla BPE. Pasó al filtro de BPB en CPU con el presupuesto y la semilla de las rondas anteriores.

El filtro de BPB demoró 79,95 s. En el mismo orden los BPB fueron 3,110385, 3,079794, 3,062123 y 3,078198. La cobertura sola mejoró 1,552 % y la combinación mejoró 1,035 %. Las anclas agregaron 0,525 % de BPB frente a la cobertura sola pese al ahorro de 20 tokens. Frente a BPE, la combinación subió de 5,412 a 5,504 BPB en números. Cerramos las anclas y conservamos la cobertura resegmentada como componente para otra combinación.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 7 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r7-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 8 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r8-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 9 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r9-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 9 --data $datosPiloto --stage development --output "$salidaPiloto/r9-development.json"
```

### Ronda 10 · Cobertura resegmentada y camino condicional

Sobre la cobertura sin anclas de la ronda 9 aplicamos el costo bigrama de la ronda 6. El control condicional entrena sobre el vocabulario BPE y el control de cobertura conserva camino mínimo. Buscamos que el ahorro se mantenga y que las fronteras alternativas sean más predecibles para el Transformer. Consultamos `"GreedTok" "bigram" Viterbi conditional decode contextual segmentation language model tokenizer` y `"partition cover" tokenization "bigram" inference weighted shortest path conditional "ConvexTok"`. En esas consultas y en los métodos primarios revisados no encontramos la combinación de inserción marginal con resegmentación y costo bigrama suavizado por pretoken. ConvexTok usa camino más corto al inferir. GreedTok tiene una fase de inferencia por número mínimo de piezas o aplicación de reglas en orden y distingue el problema de seleccionar vocabulario. [ConvexTok](https://arxiv.org/abs/2605.22821) · [GreedTok](https://arxiv.org/html/2501.06246)

BPE, condicional, cobertura y combinación usaron 59.240, 59.259, 57.822 y 57.933 tokens. El filtro intrínseco tardó 13,09 s. La combinación ahorró 2,21 % frente a BPE y conservó la mayor parte del ahorro de cobertura. Pasó al filtro predictivo.

El filtro predictivo tardó 75,54 s. En el mismo orden los BPB fueron 3,110385, 3,097595, 3,062123 y 3,067784. La combinación mejoró 1,370 % frente a BPE y quedó 0,185 % por detrás de cobertura sola. El BPB numérico de la combinación fue 5,596 frente a 5,412 en BPE. La variante queda fuera de verificación. El resultado dirige la siguiente ronda hacia cambiar el criterio de selección de cobertura, dado que la codificación condicional por sí sola no complementó ni el vocabulario de cobertura ni el podado de la ronda 6.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 10 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r10-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 10 --data $datosPiloto --stage development --output "$salidaPiloto/r10-development.json"
```

### Ronda 11 · Cobertura resegmentada con cohesión

Al insertar una pieza admitimos candidatas con al menos el 98 % del mayor ahorro estimado de esa iteración. Entre ellas elegimos la que mejor predice su mitad derecha al darle la izquierda. La señal es la media de la ganancia del proyecto sobre todos los cortes internos y sobre dos modelos de bytes de orden 3, ajustados en mitades de grupos de train. A diferencia de la cohesión del motor BPE, este promedio pondera ambos modelos por igual y no pondera ocurrencias por mitad. Conservamos el decodificador de camino mínimo. Las ablaciones son BPE, cohesión con fusiones BPE, cobertura sin cohesión y la combinación.

Consultamos `"GreedTok" "predictive cohesion" byte conditional surprisal vocabulary selection "ConvexTok"` y `"partition cover" tokenization predictive cohesion conditional wordpiece information gain shortest path marginal vocabulary selection`. GreedTok selecciona por cobertura y ConvexTok resuelve una relajación del tamaño del camino. SaGe incorpora similitud contextual en la poda de un vocabulario. En esos resultados y artículos no encontramos el filtro de ahorro marginal con resegmentación seguido de un desempate por ganancia n-grama de bytes en todos los cortes internos. [GreedTok](https://arxiv.org/html/2501.06246) · [ConvexTok](https://arxiv.org/abs/2605.22821) · [SaGe](https://aclanthology.org/2023.eacl-main.45/)

Los cuatro brazos reconstruyeron los textos y pasaron cobertura y determinismo. Usaron 59.240, 59.288, 57.822 y 57.781 tokens. El filtro tardó 33,60 s. La combinación ahorró 2,46 % de tokens frente a BPE y pasó al filtro de BPB.

El filtro predictivo tardó 164,10 s. En el mismo orden y con semilla 0, los BPB fueron 3,110385, 3,122931, 3,062123 y 3,082155. La combinación redujo 0,908 % frente a BPE y aumentó 0,654 % frente a cobertura. En números, cohesión sola llegó a 5,311 BPB frente a 5,412 de BPE, y la combinación a 5,683. El desempate por cohesión redujo 41 tokens frente a cobertura y subió los bits por token. Cerramos ese desempate sin abrir la mitad de verificación. La siguiente ronda debe cambiar el conjunto de piezas o el objetivo marginal, dado que los ajustes de desempate e inferencia ya empeoraron la cobertura sin ajustes.

### Rondas 12 a 14 · Reemplazo de piezas y representación de mayúsculas

Ronda 12. Medimos uso en train de cada pieza de BPE o cobertura, retiramos las 64 piezas aprendidas menos usadas y rellenamos por inserción marginal con resegmentación. Consultamos `GreedTok ConvexTok tokenizer vocabulary post-refinement replacement local search remove add tokens swap shortest path coverage ReTok` y `"tokenization" vocabulary "local search" token replacement swap minimum token count BPE GreedTok greedy`. GreedTok propone explícitamente la poda retrospectiva. La tomamos como antecedente de la idea y probamos una variante de lote único por uso final, seguida de relleno que permite resegmentación y reconsidera las candidatas retiradas. En el alcance de las consultas no encontramos ese procedimiento exacto como evaluación publicada. [GreedTok, discusión](https://openreview.net/pdf?id=prGyR9id7X#page=10)

BPE, cobertura, reemplazo con semilla BPE y reemplazo con semilla de cobertura usaron 59.240, 57.822, 58.078 y 57.823 tokens. El filtro tardó 32,89 s y pasó reversibilidad, cobertura y determinismo. Reemplazar piezas no mejoró cobertura y se cerró sin entrenar.

Rondas 13 y 14. Reservamos un ID para representar inicial mayúscula ASCII. Conservamos la pretokenización GPT-2. Los pretokens que cumplen el patrón de inicial mayúscula y resto minúsculo se normalizan en train del tokenizador. La ronda 13 emite siempre el marcador para esos pretokens. La 14 elige el camino marcado si resulta igual o más corto que el original en el mismo vocabulario. Comparamos BPE, cobertura, marcador con BPE y marcador con cobertura. El marcador consume una posición del Transformer y aporta sus bits al numerador. Su longitud es cero y el denominador cuenta los bytes de texto originales. Para atribuir pérdidas a categorías sumamos el costo del marcador a la pieza de texto contigua. El código de BPB y el protocolo congelado quedan intactos.

Consultamos `"GreedTok" "case code" capitalization title case reversible boundary markers tokenization`, `"ConvexTok" reversible capitalization "explicit boundary markers" title case tokenization BPE lowest bpb`, `tokenizer reversible title case optional adaptive marker only if fewer tokens raw folded tokenization GreedTok CapCode` y `"case code" "conditional" tokenizer capitalization shortest segmentation option token count title case tokenization`. Land y Meister publicaron códigos de caso con SCRIPT, marcadores de frontera y dos algoritmos de vocabulario. OpenNMT permite fusionar ciertas regiones de mayúsculas para amortizar el marcador. No encontramos en los resultados indexados consultados cobertura marginal con resegmentación de bytes junto con una decisión por longitud entre las dos codificaciones de un pretoken ASCII. La novedad se limita a esta implementación y al alcance de la búsqueda. [Land y Meister](https://arxiv.org/html/2608.08847) · [Repositorio de SCRIPT](https://github.com/sanderland/script_tok) · [OpenNMT](https://github.com/OpenNMT/Tokenizer/blob/master/docs/options.md)

La ronda 13 tardó 31,07 s. BPE, cobertura, marcador con BPE y combinación usaron 59.240, 57.822, 60.742 y 58.911 tokens sobre 138.115 bytes. Pasó las propiedades, pero la combinación aumentó 1,88 % los tokens respecto de cobertura y quedó fuera de entrenamiento.

La ronda 14 tardó 32,24 s. El marcador adaptativo redujo el costo frente al obligatorio. BPE, cobertura, marcador adaptativo con BPE y combinación usaron 59.240, 57.822, 60.099 y 58.561 tokens. La combinación todavía aumentó 1,28 % los tokens frente a cobertura. Pasó las propiedades y quedó fuera de entrenamiento.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 12 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r12-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 13 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r13-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 14 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r14-intrinsic.json"
```

### Ronda 15 · Cobertura y alfabeto UTF-8 válido

Liberamos los 13 IDs de bytes C0, C1 y F5–FF, imposibles en UTF-8 válido, y los asignamos a piezas aprendidas. El texto de entrada en este protocolo es Unicode codificado en UTF-8. La variante conserva cobertura para esos textos y restringe el dominio respecto de un tokenizador capaz de representar archivos binarios arbitrarios. No cambia el regex ni normaliza bytes. BPE y cobertura se comparan con y sin el cambio de alfabeto, siempre con 768 piezas. La hipótesis es que cobertura aprovecha mejor ese presupuesto que las fusiones por frecuencia.

Consultamos `byte tokenizer remove 13 invalid UTF-8 bytes c0 c1 f5 ff vocabulary reclaim tokenizer GreedTok ConvexTok BPE base alphabet`, `"GreedTok" "invalid UTF-8" alphabet bytes "ConvexTok" tokenizer remove unused byte fallback allocate vocabulary` y `tokenizer "well-formed UTF-8" "partition cover" remove invalid byte tokens 243 vocabulary byte-level BPE`. La exclusión de bytes imposibles es conocida. Encontramos una implementación con vocabularios que carecen de esos bytes y un trabajo sobre la validez de UTF-8 generado. En los resultados indexados no apareció la combinación con inserción marginal mediante resegmentación y reasignación de esos IDs a piezas aprendidas a vocabulario constante. [Validez UTF-8 en tokenizadores de bytes](https://openreview.net/attachment?id=j2hH02UVch&name=pdf#page=20) · [Código de Kopitiam](https://docs.rs/kopitiam-tokenizer/latest/src/kopitiam_tokenizer/bpe.rs.html)

BPE, cobertura, BPE con alfabeto UTF-8 y combinación usaron 59.240, 57.822, 58.972 y 57.591 tokens. El filtro de propiedades tardó 34,59 s. La combinación ahorró 2,78 % de tokens frente a BPE y 0,40 % frente a cobertura. Pasó al filtro de BPB.

El filtro de BPB terminó en 75,78 s. En el mismo orden, los BPB fueron 3,110385, 3,062123, 3,098457 y 3,066845. La combinación redujo 1,400 % frente a BPE y quedó 0,154 % por detrás de cobertura sola. En números, BPE con alfabeto UTF-8 bajó de 5,412 a 5,361 BPB, mientras que la combinación subió a 5,598. Se cerró sin verificación. Tras tres intervenciones sobre el presupuesto o la representación de piezas, vale cambiar la hipótesis y probar si la regularización de segmentación durante ajuste del modelo mejora la cobertura determinista al evaluar.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 15 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r15-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 15 --data $datosPiloto --stage development --output "$salidaPiloto/r15-development.json"
```

### Ronda 16 · Cobertura y regularización de longitud fija

Mantenemos el vocabulario y el flujo de evaluación deterministas. En la segunda exposición a cada documento, el brazo regularizado muestrea uniformemente entre las segmentaciones de cada pretoken que tienen exactamente la cantidad de piezas de su codificación canónica. El generador se inicializa con la semilla emparejada más 20261201. Verificamos la longitud y la reconstrucción por documento antes de entrenar. Entrenamos los cuatro brazos sobre un flujo único con dos pasadas contiguas y BOS por documento. En esa ronda el lote puede cruzar el límite entre las dos pasadas también en los controles. El presupuesto de bytes, la arquitectura y las reglas de BPB y cómputo siguen siendo los del piloto. Comparamos BPE, cobertura, BPE con muestreo y cobertura con muestreo.

Consultamos `"GreedTok" subword regularization equal length minimal path sampling tokenizer BPE dropout`, `subword regularization sample shortest tokenization equal token count PathPiece GreedTok segmentation alternative Kudo BPE dropout` y `"shortest path" "uniform" subword regularization "fixed length" tokenization Hofmann 2024 equal number of tokens segmentation`. Kudo muestrea según probabilidad Unigram y BPE-Dropout omite fusiones. Hofmann y colaboradores estudian muestreo uniforme y PathPiece discute regularización. GreedTok propone introducir aleatoriedad al elegir piezas de vocabulario. En esas fuentes no encontramos la combinación de cobertura marginal con resegmentación y muestreo uniforme condicionado por longitud canónica exclusivamente en la segunda pasada. El alcance de novedad es esa combinación operativa. [BPE-Dropout](https://aclanthology.org/2020.acl-main.170/) · [Muestreo uniforme](https://aclanthology.org/2024.emnlp-main.600/) · [PathPiece](https://aclanthology.org/2024.emnlp-main.40/) · [GreedTok](https://arxiv.org/html/2501.06246)

El filtro intrínseco pasó en 23,02 s. Los controles BPE y cobertura mantuvieron 59.240 y 57.822 tokens de evaluación con o sin regularización. El entrenamiento y la evaluación duraron 160,83 s de punta a punta. En la segunda pasada cambiaron 21.267 posiciones del brazo BPE con muestreo y 18.098 del combinado. En el orden BPE, cobertura, BPE con muestreo y combinado, los BPB fueron 3,114528, 3,063838, 3,134357 y 3,072622. La combinación mejoró 1,346 % frente al BPE de esta ronda y empeoró 0,287 % frente a cobertura. En números, el muestreo redujo cobertura de 5,570 a 5,536 BPB. La regresión global vino del resto del texto. No pasó al filtro de tres semillas. La siguiente hipótesis es corregir la estimación marginal de cobertura para las piezas repetidas dentro de un pretoken y medir por separado cuánto aporta fijar o revisar vocabularios de partida.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 16 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r16-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 16 --data $datosPiloto --stage development --output "$salidaPiloto/r16-development.json"
```

### Rondas 17 y 18 · Ganancia exacta y ponderación por grupo

Ronda 17. Al sumar el beneficio individual de cada aparición de una pieza, podemos contar caminos incompatibles y omitir efectos conjuntos. Recalculamos el camino completo al agregar todas las apariciones en cada pretoken repetido. Comparamos la corrección con las estimaciones anteriores en listas de 4.096 y 8.192 candidatas. Consultamos `tokenizer greedy exact marginal shortest path insertion repeated occurrences direct vocabulary optimisation GreedTok ConvexTok BPE anchors` y `"GreedTok" "exact marginal" tokenization "shortest path" repeat occurrences vocabulary greedy`. La selección por ganancia marginal verdadera ya tiene antecedentes teóricos y se trató como control metodológico. La implementación reutiliza los caminos de prefijo y sufijo y corrige solo pretokens con apariciones múltiples. [GreedTok](https://arxiv.org/html/2501.06246) · [Ganancia marginal verdadera](https://borowiecki.dev/pdf/2611.12348)

El filtro tardó 62,66 s. BPE, cobertura aproximada, exacta, lista ampliada aproximada y lista ampliada exacta usaron 59.240, 57.822, 57.822, 57.763 y 57.763 tokens. Revisamos 14 inserciones contra un cálculo exhaustivo en un ejemplo con repeticiones. La corrección alteró el orden de inserción pero produjo el mismo conjunto de piezas con el mismo peso de desempate en ambos tamaños. Se cerró sin repetir entrenamiento.

Ronda 18. Usamos listas de 4.096 y 8.192 candidatas. En cada tamaño comparamos el ahorro bruto con un objetivo de cobertura que pondera la contribución de cada pretoken por el inverso de la raíz de los bytes de su grupo. La lista inicial sigue elegida por ahorro aislado bruto. Así reducimos la influencia de grupos largos en la selección iterativa y ensayamos si una lista mayor preserva candidatas para grupos chicos. Los cinco brazos incluyen BPE clásico, ambas listas sin ponderar, la lista chica ponderada y la lista amplia ponderada.

Consultamos `"GreedTok" "group" corpus weighting document dispersion source attributed coverage tokenization PA-BPE fairness marginal gain` y `"ConvexTok" "dispersion" "source-attributed" tokenization document group balanced weighting`. GreedTok pondera por conteos y PA-BPE equilibra lenguas durante las fusiones. En los resultados indexados consultados no encontramos combinar una lista de subcadenas priorizada por ahorro aislado con la ponderación por raíz de tamaño de grupos de documentos en la selección marginal con resegmentación. La afirmación de novedad se limita a esa combinación específica. [GreedTok](https://arxiv.org/html/2501.06246) · [ConvexTok](https://arxiv.org/abs/2605.22821)

Los cinco brazos pasaron reversibilidad, cobertura y determinismo. El filtro tardó 62,72 s. En el orden anterior usaron 59.240, 57.822, 57.763, 57.703 y 57.639 tokens sobre 138.115 bytes. Ponderación y ampliación redujeron el conteo por separado. La combinación ahorró 2,70 % frente a BPE y pasó al filtro predictivo.

El desarrollo tardó 217,18 s. En el mismo orden, la semilla 0 obtuvo 3,110385, 3,062123, 3,075486, 3,043442 y 3,010207 BPB. La combinación bajó 3,221 % frente a BPE y 1,092 % frente a la lista chica ponderada. Bajó el BPB numérico de 5,412 a 5,336 y también mejoró en el resto. Sus 802.313.920.512 FLOPs equivalen al 97,33 % de los de BPE. El corte BPE queda fuera del presupuesto primario para la combinación y los controles de cobertura en desarrollo. Se seleccionó solo la combinación antes de evaluar la mitad de verificación. Los demás brazos se mantienen como controles para interpretar el efecto.

Ampliamos la búsqueda con `"group-balanced" "GreedTok" OR "ConvexTok" tokenizer document weighting square root group weight`, `"source-attributed" BPE "GreedTok" tokenization document subsampling square root weighting vocabulary groups marginal` y `"parity-aware" BPE Foroutan tokenizer fairness merge algorithm official paper`. PA-BPE elige por la lengua con peor compresión actual. Nuestra ponderación fija usa grupos de documentos de la misma lengua y actúa sobre la inserción de subcadenas en el vocabulario, con segmentación global óptima por longitud dentro de cada pretoken. No apareció un equivalente en los nuevos resultados indexados. [Parity-Aware BPE](https://aclanthology.org/2026.acl-long.342/) · [Repositorio de GreedTok](https://github.com/PreferredAI/pcatt)

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 17 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r17-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 18 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r18-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 18 --data $datosPiloto --stage development --output "$salidaPiloto/r18-development.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 18 --data $datosPiloto --stage verification --development-result "$salidaPiloto/r18-development.json" --output "$salidaPiloto/r18-verification.json"
```

La verificación terminó en 472,50 s sobre 131.652 bytes, 47 documentos y 47 grupos separados de selección y train. Los cinco brazos completaron 1.049.588 bytes por semilla. El protocolo principal y su reserva no se usaron.

| Método | Semilla 0 | Semilla 1 | Semilla 2 |
| --- | ---: | ---: | ---: |
| BPE | 3,115728 | 3,109003 | 3,083554 |
| Cobertura | 3,055885 | 3,057324 | 3,082695 |
| Lista amplia | 3,068205 | 3,048202 | 3,071874 |
| Lista chica ponderada | 3,060581 | 3,069628 | 3,037430 |
| Combinación | 3,022207 | 3,093392 | 3,082956 |

La razón de bits de la combinación fue 0,988212, reducción de 1,179 %. El intervalo percentil cruzado por grupos y semillas fue [0,970373, 1,000194] y el intervalo conservador fue [0,948489, 1,028024], equivalente a una reducción entre −2,802 % y 5,151 %. Las reducciones por semilla fueron 3,002 %, 0,502 % y 0,019 %. El efecto numérico favorable de desarrollo solo conservó el signo en semilla 0. Ningún control de cobertura alcanzó el corte de cómputo de BPE antes de completar su exposición. La lista chica ponderada tuvo una reducción descriptiva de 1,511 % con intervalo conservador de razón [0,978630, 0,991155].

La combinación seleccionada quedó fuera del criterio y la lista chica tampoco alcanzó el umbral puntual. Los 47 grupos de verificación de esta ronda quedan consumidos para esta búsqueda. Una segunda candidata debe verificarse sobre grupos que excluyan esos 47 además de los grupos usados en desarrollo y train. El archivo local de verificación guarda sus IDs y la huella de la muestra.

### Ronda 19 · Ponderación en la lista inicial y en la inserción

La lista chica ponderada fue el control más estable de la ronda 18. Probamos si conviene aplicar la ponderación por grupos también al construir la lista inicial de 4.096 subcadenas. La hipótesis es que si una candidata de un grupo pequeño queda excluida en la lista inicial, su mayor peso nunca llega a influir en la inserción. Los brazos son BPE, cobertura sin ponderación, ponderación solo en la lista inicial, solo en la inserción y en las dos etapas. El conteo de desempate al codificar sigue siendo bruto en todos los brazos. Consultamos `tokenizer group balanced candidate generation document weighting substring shortlist GreedTok ConvexTok source attributed group square root weighted candidate pruning` junto con las consultas previas. Los métodos relacionados discuten muestreo equilibrado y poda guiada por paridad. No encontramos en esos resultados indexados la ponderación por raíz de tamaño de grupo aplicada al ahorro no solapado de la lista inicial y a la ganancia de inserción resegmentable. [Parity-Aware BPE](https://aclanthology.org/2026.acl-long.342/) · [GreedTok](https://arxiv.org/html/2501.06246)

Los cinco brazos pasaron reversibilidad, cobertura y determinismo en 60,87 s. Usaron 59.240, 57.822, 57.763, 57.703 y 57.711 tokens. La combinación mantuvo 2,58 % de ahorro frente a BPE. El filtro de desarrollo reusa BPE, cobertura y ponderación solo en la inserción de la ronda 18 mediante comparación de muestras, métricas intrínsecas, huellas de vocabulario, grupos, semilla y versión de PyTorch.

La semilla 0 obtuvo 3,110385, 3,062123, 3,084721, 3,043442 y 3,013709 BPB en el mismo orden. La combinación bajó 3,108 % frente a BPE y 0,977 % frente a ponderar solo la inserción. En números, la combinación obtuvo 5,344 BPB frente a 5,412 de BPE y 5,450 de ponderación solo en la inserción. La medición más el ajuste de tokenizadores tardó 134,48 s y reutilizó tres brazos. La combinación pasó el filtro de semilla 0.

A partir de esta ronda, tras pasar 2 % con semilla 0, una candidata debe sostener 2 % de reducción agregada con semillas 0, 1 y 2 en desarrollo antes de habilitar otra verificación. El runner exige el artefacto de verificación anterior y excluye sus grupos de la nueva selección. Comprobamos la regla de exclusión sobre datos sintéticos. Los grupos consumidos no se utilizaron para elegir hiperparámetros de la ronda 19.

La réplica primaria en desarrollo tardó 154,58 s y dio razón de bits 0,979436, una reducción de 2,056 %. Por semilla, las reducciones fueron 3,108 %, 1,896 % y 1,159 %. El IC conservador de la razón fue [0,955004, 1,003907]. La condición de réplica de desarrollo era puntual y se cumplió. La verificación independiente mantiene el requisito adicional del límite conservador bajo 1.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 19 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r19-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 19 --data $datosPiloto --stage development --reuse-development "$salidaPiloto/r18-development.json" --output "$salidaPiloto/r19-development.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 19 --data $datosPiloto --stage development-replication --development-result "$salidaPiloto/r19-development.json" --output "$salidaPiloto/r19-development-replication.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 19 --data $datosPiloto --stage verification --development-result "$salidaPiloto/r19-development-replication.json" --prior-verification "$salidaPiloto/r18-verification.json" --output "$salidaPiloto/r19-verification.json"
```

La verificación tardó 319,94 s. Usó 132.670 bytes, 56 documentos y 56 grupos sin solapamiento con desarrollo, train o los 47 de la verificación anterior. El recibo local `r19-verification-cohort.json` registra la cohorte y su huella.

| Método | Semilla 0 | Semilla 1 | Semilla 2 |
| --- | ---: | ---: | ---: |
| BPE | 3,116876 | 3,105098 | 3,082143 |
| Cobertura | 3,054685 | 3,050297 | 3,074832 |
| Ponderación de candidatas | 3,079044 | 3,052560 | 3,074985 |
| Ponderación de inserción | 3,054918 | 3,059205 | 3,030981 |
| Combinación | 3,016298 | 3,052109 | 3,046337 |

La combinación produjo razón 0,979646 y reducción puntual 2,035 %. Las reducciones emparejadas fueron 3,227 %, 1,707 % y 1,162 %. El percentil cruzado de 10.000 réplicas fue [0,968236, 0,989793]. El IC conservador fue [0,953093, 1,006272], equivalente a una reducción entre −0,627 % y 4,691 %. El percentil y el conservador difieren porque la variación entre semillas amplía el intervalo t. La ponderación solo en la inserción dio una reducción puntual de 1,709 % con IC conservador de razón [0,976495, 0,989333]. La combinación mejoró 0,332 % frente a ese brazo y su IC conservador incluyó la razón 1. En números, la ventaja frente a BPE solo se sostuvo para la semilla 0. Las variantes de cobertura completaron la exposición antes del corte BPE de cómputo.

La combinación alcanzó el umbral puntual y quedó fuera del criterio de GPU por el intervalo conservador. Los 56 grupos quedan consumidos, además de los 47 de la ronda 18. Dado que la mejora del brazo de inserción es más estable y la variación dominante aparece entre semillas, la siguiente hipótesis debe tratar esa variación de entrenamiento. Los resultados previos se mantienen como comparaciones cerradas.

### Ronda 20 · Más datos para ajustar el vocabulario

Repetimos los cinco brazos de la ronda 19 con un prefijo de 1.051.793 bytes y 421 grupos para aprender los tokenizadores. El Transformer conserva los 524.794 bytes de train y las dos épocas. Cada brazo incluye los mismos datos de ajuste que sus controles. La hipótesis es que más evidencia por pieza y más grupos vuelven al vocabulario menos dependiente de unas pocas ocurrencias y pueden reducir la variación predictiva entre semillas. Es una prueba de sensibilidad de la combinación ya investigada, con una nueva cohorte de verificación si supera los dos filtros de desarrollo.

Consultamos `tokenizer training corpus size stability "ConvexTok" GreedTok group weighting vocabulary tokenizer sample size BPB`. ConvexTok estudia estabilidad con distintos tamaños de muestra y observa mayor sensibilidad al remuestreo que BPE. La prueba local aplica el cambio de muestra a la ponderación por grupos y a BPE con el mismo presupuesto de modelo. [ConvexTok](https://arxiv.org/html/2605.22821)

El filtro intrínseco tardó 35,83 s. En el orden BPE, cobertura, ponderación de candidatas, ponderación de inserción y combinación, obtuvimos 59.144, 57.579, 57.563, 57.446 y 57.435 tokens en 138.115 bytes. Los cinco brazos pasaron reversibilidad, cobertura y determinismo. La combinación ahorró 2,89 % frente a BPE y pasó al filtro de BPB.

En 114,92 s, la semilla 0 dio 3,140785, 3,065307, 3,037509, 3,072859 y 3,036752 BPB. La combinación redujo 3,312 % frente a BPE y 0,025 % frente a ponderar solo las candidatas. El BPB en números pasó de 5,551 a 5,464 con la combinación. Se abrió la réplica de desarrollo. Antes de evaluarla y de abrir una cohorte nueva, fijamos 512 KiB como presupuesto de evaluación de verificación, dados los amplios intervalos y pocas decenas de grupos en las dos verificaciones anteriores. Se excluyen los 103 grupos consumidos y se conservan las mismas tres semillas.

La réplica de desarrollo terminó en 90,04 s. La combinación redujo 2,604 % y sus tres reducciones fueron 3,312 %, 2,801 % y 1,686 %. El intervalo conservador de razón fue [0,953337, 0,994666]. Se seleccionó la combinación y se incluyeron los cuatro controles en la verificación.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 20 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r20-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 20 --data $datosPiloto --stage development --output "$salidaPiloto/r20-development.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 20 --data $datosPiloto --stage development-replication --development-result "$salidaPiloto/r20-development.json" --output "$salidaPiloto/r20-development-replication.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 20 --data $datosPiloto --stage verification --development-result "$salidaPiloto/r20-development-replication.json" --prior-verification "$salidaPiloto/r18-verification.json" --prior-verification "$salidaPiloto/r19-verification.json" --output "$salidaPiloto/r20-verification.json"
```

La corrida de verificación terminó en 409,86 s sobre 524.623 bytes de 211 documentos y 204 grupos separados. Las reducciones emparejadas de la combinación fueron 3,224 %, 2,895 % y 1,287 %. La razón agregada 0,975245 corresponde a 2,476 % de reducción. El percentil cruzado fue [0,967225, 0,986633] y el intervalo conservador [0,949568, 1,001064], equivalente a una reducción de −0,106 % a 5,043 %. El límite del intervalo t entre semillas impidió recomendar GPU. Las variantes de cobertura terminaron la exposición antes de llegar al corte de cómputo de BPE.

| Método | Semilla 0 | Semilla 1 | Semilla 2 |
| --- | ---: | ---: | ---: |
| BPE | 3,100553 | 3,104775 | 3,046246 |
| Cobertura | 3,020336 | 3,005940 | 2,998596 |
| Ponderación de candidatas | 2,991308 | 3,009164 | 2,999742 |
| Ponderación de inserción | 3,030531 | 3,009220 | 2,994039 |
| Ambas ponderaciones | 3,000606 | 3,014894 | 3,007048 |

El control de cobertura con ponderación solo de candidatas redujo 2,717 % frente a BPE con intervalo conservador de razón [0,946855, 0,998949]. Mejoró a la combinación en las tres semillas. El resultado es secundario para esta cohorte. Lo seleccionamos como candidato de la siguiente ronda, sobre grupos todavía sin consumir. Los 204 grupos de esta evaluación quedan excluidos junto con los 103 de las dos anteriores.

### Ronda 21 · Confirmación de la lista ponderada

Seleccionamos la combinación de cobertura con resegmentación y lista de 4.096 subcadenas ponderada por el inverso de la raíz del tamaño del grupo. El conteo de ahorro al insertar y el desempate del camino mínimo siguen siendo brutos. Reusamos la evidencia y la búsqueda de las rondas 17–20. Esta selección se fija antes de la nueva verificación. El primer filtro fue el brazo `balanced_pool` de la ronda 20, que obtuvo 3,037509 BPB frente a 3,140785 de BPE en desarrollo. La réplica de tres semillas se ejecuta sobre desarrollo con los mismos tokenizadores. Si supera el corte puntual, se abrirá la siguiente cohorte de 512 KiB tras excluir los 307 grupos ya evaluados. La combinación se contrasta con BPE, cobertura sin ponderar, ponderación solo de inserción y ponderación de ambas etapas.

La réplica tardó 111,37 s. La reducción agregada de desarrollo fue 2,582 % y el IC conservador de razón [0,954093, 0,994343]. Pasó el filtro. El recibo local `r21-verification-cohort.json` registra 187 documentos de 179 grupos nuevos y 529.727 bytes. Se verificó la separación de grupos con las tres cohortes anteriores, desarrollo y el ajuste del vocabulario.

Buscamos específicamente `"GreedTok" "candidate selection" "group weighting" tokenizer shortlist document weights`, `"ConvexTok" "source" tokenization candidate ranking frequency normalized sampling group vocabulary weighted distinct documents` y `tokenization greedy shortest path "candidate vocabulary" square root document frequency balanced tokenizer source attributed group substring`. GreedTok usa un objetivo de cobertura en la selección. ConvexTok usa una relajación lineal y Length-MAX selecciona mediante partición del grafo con un objetivo de longitud. SA-BPE pondera fusiones por fuentes en código. En los resultados indexados revisados no encontramos la combinación operativa de ahorro aislado ponderado por raíz de bytes de grupo para construir la lista prefiltrada más ganancia marginal de inserción bruta con resegmentación. La búsqueda no abarca implementaciones privadas ni todas las citas de estos trabajos. [GreedTok](https://arxiv.org/html/2501.06246) · [ConvexTok](https://arxiv.org/html/2605.22821) · [Length-MAX](https://arxiv.org/abs/2511.20849) · [SA-BPE](https://aclanthology.org/2026.acl-long.1812/)

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 21 --data $datosPiloto --stage development-replication --development-result "$salidaPiloto/r20-development.json" --output "$salidaPiloto/r21-development-replication.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 21 --data $datosPiloto --stage verification --development-result "$salidaPiloto/r21-development-replication.json" --prior-verification "$salidaPiloto/r18-verification.json" --prior-verification "$salidaPiloto/r19-verification.json" --prior-verification "$salidaPiloto/r20-verification.json" --output "$salidaPiloto/r21-verification.json"
```

La verificación terminó en 346,89 s. Cada semilla vio 1.049.588 bytes de entrenamiento y predijo los mismos 529.727 bytes de verificación. Todos los tokenizadores conservaron 768 piezas y pasaron reversibilidad, cobertura y determinismo. La combinación usó 223.061 tokens de evaluación frente a 228.660 de BPE y completó el presupuesto primario con 805.391.548.416 FLOPs frente a 827.171.684.352 de BPE, una reducción de 2,63 %. El corte de cómputo no estuvo disponible dentro de la exposición para los cuatro brazos de cobertura.

| Método | Semilla 0 | Semilla 1 | Semilla 2 |
| --- | ---: | ---: | ---: |
| BPE | 3,181882 | 3,191321 | 3,135850 |
| Cobertura | 3,110536 | 3,100746 | 3,093308 |
| Ponderación de inserción | 3,119369 | 3,106654 | 3,088042 |
| Ponderación de ambas etapas | 3,087965 | 3,108991 | 3,099651 |
| Combinación elegida, lista ponderada | 3,081862 | 3,104435 | 3,092501 |

La razón de bits fue 0,975786, una reducción de 2,421 %. Las reducciones por semilla fueron 3,143 %, 2,723 % y 1,382 %. El percentil cruzado fue [0,967340, 0,985637] y el conservador [0,952991, 0,998686], equivalente a [0,131 %, 4,701 %] de reducción. Se cumple el criterio de avance a GPU. El intervalo admite mejoras menores de 2 %. La selección de la lista aporta 0,277 % puntual sobre cobertura sola, con IC conservador [0,983232, 1,011242] para la razón. No se establece un aporte adicional frente a cobertura. En números, la combinación mejoró para semillas 0 y 1 y empeoró para semilla 2.

### Plan reproducible para una continuación en GPU

1. Reproducir en CPU la réplica de desarrollo y la verificación de ronda 21 con los comandos anteriores. Preservar las huellas de train de modelo, train de tokenizador, vocabularios y cohorte de evaluación. El recibo de evaluación debe tener SHA-256 `1f5d20886e5f4017eb9c83639144c5a4b73b1fa7f2a2718dcb31ccac0fad75df`. Guardar un manifiesto distinto del principal y mantener excluidos los 486 grupos consumidos por el piloto.
2. Como primer escalón, fijar en un manifiesto separado `xs` del proyecto, 2.048 piezas más BOS, máximo 8 MiB de texto para el tokenizador y 4 MiB por época de modelo. Trabajar con documentos completos y dos épocas. Usar prefijos de train de una partición autorizada del piloto, y reservar grupos nuevos antes de ajustar. Fijar en desarrollo los mismos grupos para todos los brazos y una cohorte de verificación de al menos 1 MiB con al menos 300 grupos. Si el corpus disponible no alcanza, registrar falta de datos antes de entrenar.
3. Construir los mismos cinco brazos. Usar `engine.train_incremental(texts, 1792, pretokenization="gpt2")` para BPE. Para cobertura, llamar `cover_with_resegmentation(texts, 2048, pool=14336)`, conservando ocho candidatas iniciales por pieza aprendida y un máximo de 12 bytes. Para la candidata, pasar además `groups=groups, balance_candidates=True, balance_gain=False`. Usar ambas opciones apagadas para cobertura, solo `balance_gain=True` para la ablación de inserción y ambas encendidas para la otra ablación. Donde no se pondera, omitir grupos. Registrar tiempo y RAM en CPU y comprobar cobertura y determinismo. La implementación de referencia puede ser costosa a esta escala. Si se reemplaza por una implementación más eficiente, exigir identidad de piezas, orden y segmentación a 768 antes de usarla.
4. Adaptar el guardado de vocabularios de lista para conservar bytes y pesos de desempate y reutilizar `lm.piece_initialized_gpt`, `lm.train` y `token_losses`. Antes de la matriz GPU, verificar que la serialización preserve exactamente los IDs en muestras fijas y que el adaptador reproduzca el BPB del runner CPU sobre un checkpoint pequeño. Usar batch 16 y tasa 0,001 como punto de partida fijado, y semillas 0, 1 y 2. Registrar diferencias de precisión o de lote si el preflight obliga a cambiar el plan. Ejecutar una sola prueba de capacidad de una semilla sobre desarrollo antes de autorizar la matriz.
5. Mantener igual exposición a bytes como comparación primaria. Para el contraste secundario, guardar el primer cruce de los FLOPs analíticos finales de BPE y aplicar la tolerancia de 1 %. Si un brazo termina antes del corte, registrar el contraste como no disponible dentro del presupuesto. Reproducir la razón de totales, el bootstrap cruzado de 10.000 réplicas y la unión con el intervalo t de semillas sobre grupos nuevos. Conservar los desgloses numéricos, tokens por byte, bits por token e intervalos para cada ablación. Este primer escalón requiere autorización del usuario antes de ejecutar GPU.

### Decisión para la primera réplica en GPU

La ronda 21 pasa el filtro de entrada a GPU. A igual exposición, la lista ponderada reduce el BPB frente a BPE en 2,42 % (IC conservador del 95 % de 0,13 % a 4,70 %) y la cobertura sin ponderar en 2,15 % (0,29 % a 4,00 %). Las tres semillas favorecen a la lista ponderada frente a BPE. Una de ellas baja solo 1,38 % y en esa semilla el resultado numérico local empeora. El aporte adicional de la lista ponderada frente a cobertura sola es de 0,28 % puntual (−1,12 % a 1,68 %). Los brazos finalizan por debajo del umbral de FLOPs de BPE y el contraste a igual cómputo queda sin medir dentro de esa exposición.

La primera matriz GPU se acota a **BPE clásico, cobertura con resegmentación y cobertura con lista ponderada**, en lugar de los cinco brazos del plan anterior. Usar los parámetros de ese plan para estos tres brazos, modelos `xs` y vocabulario de 2.048 piezas. Fijar las tres semillas emparejadas, el presupuesto y los grupos nuevos antes de medir. Reproducir primero la verificación CPU y hacer una prueba de capacidad en GPU sobre desarrollo. La matriz de nueve corridas requiere un encargo específico. Se conserva la reserva del trabajo principal.

La comparación primaria sigue siendo BPB a igual exposición sobre los mismos bytes. Se reportarán por separado el primer corte a igual cómputo, si se alcanza, y los costos de construir y ejecutar cada tokenizador. Reportar el resultado por semilla y el IC conservador, también para lista ponderada frente a cobertura sola. Si ambas mejoras se reproducen y la ventaja de ponderar sigue siendo incierta, priorizar la cobertura sola como candidata más simple. Si el intervalo frente a BPE incluye cero, dejar la mejora sin confirmar a esa escala. Para afirmar una reducción de al menos 2 %, exigir que el límite inferior del intervalo alcance ese umbral.

### Réplica en GPU · Resultado y decisión de no escalar

Se completaron nueve corridas en una RTX 4090, con modelos `xs`, 2.048 piezas y semillas emparejadas 0, 1 y 2. El lanzador fue `scripts/run_tokenization_gpu_replication.py` del commit `52dfa28`. La cohorte fijada antes de entrenar reunió 3.146.335 bytes y 1.128 grupos, con huella `8f62b9900fde00bc0744426c980f83de40df19759ca0657a502a0fb9cb1e64dc`. Se excluyeron 549 grupos del piloto CPU. Se usó una partición del desarrollo del proyecto, separada de la selección del piloto. La reserva confirmatoria principal quedó cerrada.

| Método | BPB semilla 0 | BPB semilla 1 | BPB semilla 2 |
| --- | ---: | ---: | ---: |
| BPE | 2,369285 | 2,357925 | 2,366802 |
| Cobertura sola | 2,359790 | 2,352543 | 2,360384 |
| Cobertura ponderada | 2,363609 | 2,356895 | 2,361588 |

| Contraste a igual exposición | Razón de bits | Reducción relativa del BPB | IC conservador 95 % de la reducción |
| --- | ---: | ---: | ---: |
| Cobertura sola / BPE | 0,996998100 | 0,300 % | 0,077 % a 0,523 % |
| Cobertura ponderada / BPE | 0,998319568 | 0,168 % | −0,100 % a 0,436 % |
| Cobertura ponderada / cobertura sola | 1,001325447 | −0,133 % | −0,311 % a 0,045 % |

Los intervalos combinan 10.000 réplicas de bootstrap cruzado por semillas y grupos (semilla 20261121) con el intervalo t de las tres semillas emparejadas. Cobertura sola obtuvo menor BPB que BPE en las tres semillas y su intervalo respalda una mejora pequeña. La ponderada también bajó el BPB frente a BPE en cada semilla, con un intervalo conservador que incluye cero. Frente a cobertura sola, la ponderación dio un BPB mayor en las tres semillas y el intervalo de la diferencia todavía admite cero. El informe devolvió `null` en los tres contrastes a igual cómputo. Las conclusiones se limitan a igual exposición.

**Decisión.** Se frena la ampliación de esta familia. El piloto CPU justificaba intentar la réplica y la magnitud de al menos 2 % no se reprodujo. Incluso el límite superior de la mejora de cobertura sola fue 0,523 %. Se conserva como antecedente o control. La comparación entre CPU y GPU cambió a la vez arquitectura, tamaño de vocabulario, exposición y grupos. El diseño no permite atribuir la atenuación a uno de esos factores. Para futuras candidatas, usar como filtro una prueba local que se acerque al régimen de réplica antes de lanzar otra matriz GPU.

**Procedencia.** Los BPB se transcribieron del log compartido desde el laboratorio. Las razones y sus intervalos se transcribieron de `outputs/gpu-replica-20261201T052424Z/replication.json`. El directorio de ejecución informado está en `piloto-tokenizacion-replica` bajo el área de trabajo de scratch. El manifiesto, los recibos por semilla, el JSON completo y los checkpoints siguen fuera de Git. La transcripción conserva la evidencia agregada y no reemplaza el respaldo de ese directorio.

### Idea del usuario · Una palabra por token e interlingua

En el corpus de desarrollo sin traducir, evaluamos como prueba intrínseca los 128, 256 y 512 bloques de palabra GPT-2 más frecuentes en el train de tokenizador de la ronda 20. Contamos como palabra un bloque cuyo texto, sin el espacio inicial, es alfabético y reservamos los 256 bytes para escape. Las tres listas emitieron respectivamente 108.991, 102.405 y 94.642 tokens para los mismos 138.115 bytes. La lista mayor reconoció 12.954 de 23.071 bloques de palabra, un 56,15 %. BPE de 768 piezas emitió 59.144 tokens. Se cerró este control antes de entrenar. Consultamos `KANT controlled language interlingua machine translation Mitamura Nyberg paper controlled vocabulary` y `word level neural language model open vocabulary word byte fallback tokenization whole word fixed vocabulary rare words primary paper`. [KANT](https://aclanthology.org/1991.mtsummit-papers.9/) · [Palabras completas con escape por bytes](https://aclanthology.org/2026.mrl-1.44/)

El piloto de interlingua usaría datos paralelos de un dominio acotado, un léxico controlado y escapes explícitos para nombres, cantidades y distinciones no expresables. Compararía BPE y una palabra por token sobre los mismos bytes intermedios, y mediría aparte preservación de sentido y costo de traducción en ambos sentidos. Para un contraste de BPB sobre el texto original, exigir reconstrucción exacta y contar todos los bits de excepciones y señales auxiliares.

```powershell
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 11 --data $datosPiloto --stage intrinsic --output "$salidaPiloto/r11-intrinsic.json"
& $pythonPiloto scripts/run_tokenization_cpu_pilot.py --round 11 --data $datosPiloto --stage development --output "$salidaPiloto/r11-development.json"
```

Este archivo junta lo que antes estaba en los notebooks como notas internas: comandos de reconstrucción, rutas locales, máquinas, commits, recibos, cortes de ejecución y decisiones de organización. Lo sacamos de los notebooks para que la entrega se lea como un informe y no como una bitácora. Nada de lo que está acá cambia los resultados, que siguen en los notebooks.

Los pendientes y su estado están en `PENDIENTES.md`. Las salidas de código no se tocaron, así que algunas todavía muestran numeraciones viejas («notebook 06», «notebook 12», «notebook21») o rutas y nombres de host de la máquina donde se ejecutaron. En cada caso lo aclaramos abajo.

## 02_experimentos_opus

### `02_experimentos_opus`, sección 02 (baseline bilingüe)

Para preparar y correr desde la raíz, con las dependencias de `requirements.txt`:

```bash
python3 scripts/run_baseline.py --prepare-only
python3 scripts/run_baseline.py
```

La descarga inicial ocupa unos 95 MB. El script verifica fuentes y particiones si ya existen y no sobrescribe una corrida. Para otra semilla o configuración, guardar otra configuración JSON con un `experiment` nuevo, y si cambia la preparación, usar otro `data.name`. Con `tokenizers: ["bpe", "bpe_a"]` se pueden comprobar otras variantes existentes. La salida de la celda de corridas todavía menciona «notebook 06», que es la sección 03 actual.

### `02_experimentos_opus`, sección 03 (BPE e información en libros y noticias)

Para entrenar desde la raíz, con `requirements.txt` instalado:

```bash
python3 scripts/run_baseline.py --config configs/comparison_books.json
python3 scripts/run_baseline.py --config configs/comparison_globalvoices.json
```

El script no sobrescribe corridas. Para repetir, guardar otra configuración con un `experiment` nuevo, y si cambia la preparación, otro `data.name`. Los resultados quedan en `outputs/comparison_*_v1/`. Las celdas del notebook no reentrenan: leen resultados y completan la auditoría de libros, cuyas primeras corridas son anteriores a esa instrumentación. El resumen se guarda en `outputs/comparison_summary_v1.json` y la figura en `outputs/comparison_bpb.png`.

### `02_experimentos_opus`, sección 04 (desarrollo, controles y reserva)

Para preparar, entrenar y analizar desde la raíz:

```bash
python3 scripts/run_iteration.py --stage prepare
python3 scripts/run_iteration.py --workers 2
python3 scripts/analyze_iteration.py
```

`configs/iteration_v2.json` define el protocolo. La reanudación lee resultados guardados y no vuelve a evaluar la reserva. Los archivos de apertura identifican por hash la selección congelada y los checkpoints. `execution_notes.json` registra los dos intentos de entrenamiento repetidos y el cambio de dos a cuatro procesos. El análisis se exporta a `outputs/iteration_v2/analysis.json` y la figura a `outputs/iteration_v2/reserved_bpb.png`. Los textos de la reserva no se cargan en el análisis, solo las métricas ya guardadas.

### `02_experimentos_opus`, sección 05 (inicialización y réplicas)

Requiere los archivos locales de `iteration_v2`. Para ejecutar fuera del notebook, desde la raíz:

```bash
python3 scripts/run_replication.py --stage prepare --corpus GlobalVoices --language en
python3 scripts/run_replication.py --stage train --corpus GlobalVoices --language en
python3 scripts/run_replication.py --stage train
```

El último comando completa las cuatro condiciones y reutiliza noticias/inglés si ya terminó. En el notebook, `PREPARAR` y `ENTRENAR` empiezan en `False`: activarlos inicia la preparación o el entrenamiento. Los intentos incompletos se reentrenan y sus registros se archivan. Las corridas nuevas se guardan en `outputs/replication_v3/`. Los hashes de código, selección, datos y tokenizadores se registran antes de entrenar, y cambiar esas entradas requiere otro nombre de experimento. La salida de la lectura histórica lista los archivos de código modificados después del entrenamiento.

### `02_experimentos_opus`, sección 06 (diagnóstico de fusiones)

El código de análisis y las entradas quedan firmados, y la caché va en `outputs/merge_diagnostics_v1/`. Cambiar el diagnóstico requiere otro nombre de experimento. Se registran el tiempo de CPU y los bytes de train y de la muestra, sin estimar FLOPs. La lectura histórica de los 72 modelos lista cuatro archivos de código modificados después del entrenamiento (`bpe_cohesion.py`, `cohesion_experiment.py`, `merge_diagnostics.py` y `replication.py`).

### `02_experimentos_opus`, sección 07 (cohesión predictiva)

Pasos para preparar y entrenar desde el notebook: activar `PREPARAR = True` con `ENTRENAR = False` y revisar las tablas de la sección 5. Si se cumple el margen, activar `ENTRENAR = True` con `PREPARAR = False`. Al terminar, dejar ambos en `False` y volver a ejecutar el análisis. `CORPUS = None` e `IDIOMA = None` recorren las cuatro condiciones (12 modelos). Con `'GlobalVoices'` y `'en'` se entrenan tres. `ENTRENAR = True` también prepara lo que falte.

Desde la raíz:

```bash
python3 scripts/run_cohesion.py --stage prepare
python3 scripts/run_cohesion.py --stage train
```

El runner registra configuración y hashes antes de preparar y usa `outputs/cohesion_v1/`. Una corrida completa se reanuda solo con firmas coincidentes, y cambiar código o parámetros requiere otro nombre de experimento. Para no modificar la implementación histórica de la señal cruzada, la preparación ajusta sus tres n-gramas y reconstruye los dos de mitades que el helper no devuelve. Para publicar el notebook se omitió el log de entrenamiento y se desactivaron las opciones de ejecución.

### `02_experimentos_opus`, sección 08 (estabilidad)

Fases del notebook, todas con `False` por defecto: `PREPARAR = True` fija el protocolo y revisa grupos y copias. `EVALUAR_EXISTENTES = True` evalúa los 84 modelos anteriores sin entrenar. `ENTRENAR_NUEVAS = True` agrega las semillas 3 a 5 (84 entrenamientos). `EVALUAR_DISPONIBLES = True` evalúa todo lo completo y reutiliza evaluaciones firmadas. Desactivar cada opción al terminar su fase. Con `CORPUS = 'Books'` e `IDIOMA = 'en'` se empieza por libros/inglés (21 modelos anteriores y 21 nuevos).

Desde la raíz:

```bash
python3 scripts/run_stability.py --stage prepare
python3 scripts/run_stability.py --stage evaluate_existing
python3 scripts/run_stability.py --stage train
python3 scripts/run_stability.py --stage evaluate
```

Cada fase admite `--corpus Books --language en`. Reanudar verifica firmas, y cambiar código o parámetros requiere otro nombre de experimento. Los resultados van a `outputs/stability_v1/`. Para publicar el notebook se omitió el log de evaluación y se desactivaron las opciones de ejecución.

## 03_medicion_y_diagnostico

### `03_medicion_y_diagnostico`, sección 01 (pérdida por token)

El exportador es `scripts/export_token_losses.py`, que se invoca con el Python del kernel, en CPU, con 2 hilos y batch 32. Los checkpoints son de `stability_v1`, los tokenizadores de `replication_v3` y las particiones de `iteration_v2`. Los archivos `.npz` quedan en `outputs/token_losses/validation_v1/` y guardan los hashes del checkpoint, el tokenizador y la partición, las versiones y los parámetros de evaluación. `lm.py` no se modifica porque los protocolos de las secciones 07 y 08 de `02_experimentos_opus` exigen su hash.

### `03_medicion_y_diagnostico`, sección 02 (pipeline)

Con los artefactos locales, `python scripts/run_pipeline.py --stage all` corre ingesta, registro, análisis y plan según `configs/pipeline_v1.json`. `--stage train` ejecuta celdas del barrido de escala y no forma parte de `all`. Escribe en `outputs/tidy/`, `outputs/scale_plan/` y `configs/partition_ledger.json`. La ingesta busca el resumen de entrenamiento en la ruta de `stability._model_path`. El plan integrado del equipo, que antes era el apartado 8 de esta sección, está más abajo en este archivo.

### `03_medicion_y_diagnostico`, sección 04 (categorías y documentos)

Configuración: `configs/category_diagnostics_v1.json`. Módulo: `survey/category_diagnostics.py`. Comando completo: `python scripts/run_category_diagnostics.py --stage all`. `--stage freeze` verifica entradas y protocolo, `--stage extract` reanuda resultados compatibles y `--stage analyze` reconstruye contrastes y ejemplos. Antes de evaluar se congela `outputs/category_diagnostics_v1_reviewed/protocol.json` con la configuración, los hashes de 462 archivos de entrada y del código, y las versiones de Python, NumPy y PyTorch. Cambiar esa firma requiere otra carpeta.

La primera ejecución usó `outputs/category_diagnostics_v1/`. Se corrigió solo un metadato que contaba los estratos vacíos como documentos elegidos, y se repitió la misma evaluación en otra carpeta para no sobrescribir el protocolo original. No cambiaron datos, semillas, comparadores, categorías, intervalos ni reglas de selección.

Los textos, contextos y piezas de los ejemplos están solo en `outputs/category_diagnostics_v1_reviewed/examples_local.json`, fuera de Git. El JSON local también guarda los contrastes contra todos los controles.

## 04_tokenizadores_a_escala

### `04_tokenizadores_a_escala`, sección 01 (motor incremental)

La sección se reejecutó entera con el motor corregido: seis celdas de código con contadores 1 a 6, sin errores guardados, con Python 3.12.12 y el kernel `base`. Se retiraron metadatos de tiempos de celda heredados de ejecuciones anteriores. La atribución de tiempos a Apple Silicon de una corrida anterior no se conserva porque esta ejecución no registró hardware. La reserva antigua de TinyStories ya fue consultada y no sirve como evaluación independiente. La celda de validación numérica (apartado 7) tiene contador 6, después de las construcciones.

### `04_tokenizadores_a_escala`, sección 02 (pretokenización)

Los resultados completos y su procedencia de `compare_pretokenization.py` quedan locales en `outputs/pretokenization_real_v1/`. Los pilotos se preparan con `python scripts/prepare_dolma_pilot.py --config configs/dolma_pilot_v1.json --stage all` o con `configs/dolma_scale_pilot_v1.json`. El módulo `survey/` no toca los archivos de primer nivel porque los protocolos de las secciones 04 a 08 de `02_experimentos_opus` firman sus hashes (ver su docstring).

### `04_tokenizadores_a_escala`, sección 03 (dispersión y cohesión)

El piloto real se construyó con:

```bash
python scripts/build_pilot_tokenizers.py --train data/dolma_pilot_v1/train.jsonl --dev data/dolma_pilot_v1/signal_dev.jsonl --language en --pretokenization gpt2 --order 3 --alpha 0.9 --train-max-bytes 8388608 --sizes 512 2048 8192 16384 32768 --out-dir outputs/pilot_dolma_v1
```

Los tokenizadores de Dolma de `outputs/pilot_dolma_v1` identifican las corridas en GPU, por eso la prueba de reanudación usa un directorio temporal. Los tiempos de la sección 03 cambiaron respecto de ejecuciones anteriores.

## 05_piloto_dolma

### `05_piloto_dolma`, sección 01 (barrido de escala)

La revisión de la RTX 4090 lee artefactos locales de `outputs/scale_dolma_gpu_v1/` y escribe los derivados en `outputs/scale_dolma_gpu_v1_audit/`. El backend simulado escribe en `outputs/_dryrun/scale_v1`. La salida del apartado 4 dice «notebook 12», que es la numeración vieja de la sección 01 de `04_tokenizadores_a_escala`, y no se puede cambiar sin reejecutar. La mejora de 512 piezas que se diluye es la del «smoke test» inicial con una sola semilla.

### `05_piloto_dolma`, sección 02 (categorías en Dolma)

El diagnóstico se corre con `python scripts/run_category_diagnostics.py --config configs/scale_categories_dolma_v1.json --stage all`. Los textos, contextos y piezas de los ejemplos se guardan solo en `outputs/`, nunca en el notebook ni en Git. Las piezas se guardan en hexadecimal para no perder bytes UTF-8. Los derivados revisados están en `outputs/scale_categories_dolma_v1_reviewed/`.

### `05_piloto_dolma`, sección 03 (contexto en bytes)

Los insumos se verifican contra el registro de artefactos del piloto, `docs/datos/dolma_pilot_handoff.json` (105 archivos). Python 3.13.12, torch 2.14.1, numpy 2.5.4. La revisión del límite de bytes (apartado 8) se comparó con los planes del commit `6910384` y se ejecutó en CPU. El apartado 9 se agregó y ejecutó el 16 de noviembre de 2026 en una máquina local con macOS. El resto de las salidas es de la ejecución original. La condición de 512 piezas aparece repartida entre `vocab_sweep` (4 corridas) y `smoke` (2). `doc_bits.npz` no existe en ninguna carpeta y no hace falta. Las salidas de los modelos de OPUS no estaban en esa máquina, y las carpetas `outputs/04_modelo_chico` y `data/tinystories` no se verificaron. Al escribir el apartado 2, la primera versión de la aserción esperaba un inicio en 3 para el objetivo 4, y el error estaba en el valor esperado, no en la función.

La propuesta para los modelos nuevos, que después quedó adoptada como sensibilidad predeclarada en `docs/protocolo-escala-principal.md`, era mantener la evaluación original como medida principal, agregar una sensibilidad con contexto comparable en bytes con un presupuesto fijado antes de entrenar y una muestra por hash, y preferir la política en bytes para el análisis por documento o los ejemplos locales.

### `05_piloto_dolma`, sección 04 (intervención en embeddings)

Requiere los artefactos locales del piloto, fuera de Git: `outputs/pilot_dolma_v1/{bpe,information}_32768.json`, los seis directorios `outputs/scale_dolma_gpu_v1/vocab_sweep__v32768__xs__x1__*` y `data/dolma_scale_pilot_v1/train.jsonl`. Sin ellos los apartados 2 a 5 informan NO EJECUTADO. La ejecución completa tardó unos 15 minutos en una laptop con MPS, y los resultados por modelo quedan en `outputs/embedding_intervention_v1.json`. Python 3.13.12, NumPy 2.5.4, PyTorch 2.14.1.

## 06_datos_dolma

### `06_datos_dolma`, sección 01 (preparación con SQLite)

La celda de prefijos truncados del apartado 2 se agregó y ejecutó el 16 de noviembre de 2026 en macOS con Python 3.13.12. Las demás salidas son de la ejecución del 14 de noviembre en Linux (Python 3.12.12, NumPy 1.26.4, SQLite 3.51.1) y no se regeneraron, porque los apartados 6 y 7 miden memoria con `/proc`. Con el código corregido se volvieron a correr en macOS los apartados 1 a 5 sin fallos, y el CLI sobre los cuatro prefijos reales dio los mismos tres JSONL que el piloto.

Reconstrucción: instalar `requirements.txt` y ejecutar la sección desde la raíz (kernel python3, nbclient con timeout de 180 s por celda). Los ejemplos no necesitan red. La parte real requiere `data/dolma_scale_pilot_v1/raw` y su manifiesto original. Si faltan, informa NO EJECUTADO y no descarga. Los reportes de `outputs/nb24_real_*/verification.json` solo se reutilizan si coinciden código e insumos. Para preparar otra salida con los prefijos existentes:

```bash
python scripts/prepare_dolma_disk.py --config configs/dolma_scale_pilot_v1.json --raw-root data/dolma_scale_pilot_v1/raw --output-root data/dolma_disk_local --max-seconds 600
python scripts/prepare_dolma_disk.py --stage audit --output-root data/dolma_disk_local
```

Un corte cooperativo devuelve 75 y repetir el primer comando sigue desde la etapa en que quedó. El presupuesto de tiempo se revisa en checkpoints, no es un límite exacto. Cambiar configuración científica, código o entorno requiere una base de trabajo nueva. El runner puede leer los mismos JSONL, pero quien lea manifiestos tiene que distinguir el formato nuevo y conservar los archivos de grupos. Este trabajo no necesita GPU.

### `06_datos_dolma`, sección 02 (corpus principal)

La comprobación con la lista oficial necesita la copia local `data/dolma_v1_7_urls.txt`, que no se versiona. El ensayo y el corpus principal se prepararon en una máquina local con macOS. El tiempo del piloto usado como comparación es 15,2 s para 24.133 documentos en esa misma máquina. La muestra de 256 MiB también entra en las máquinas del laboratorio según la extrapolación. El manifiesto queda ligado al entorno donde se preparó, así que `prepare()` no lo reutiliza en otra máquina, pero la auditoría sí funciona.

Reconstrucción, con `requirements.txt` instalado, desde la raíz:

```bash
python -c "import json,sys; sys.path.insert(0,'src'); from pathlib import Path; from information_guided_bpe.survey import dolma_pilot; dolma_pilot.download(Path('.'), json.load(open('configs/dolma_scale_trial_v1.json')))"
python scripts/prepare_dolma_disk.py --config configs/dolma_scale_trial_v1.json --output-root data/dolma_scale_trial_v1
python scripts/prepare_dolma_disk.py --stage audit --output-root data/dolma_scale_trial_v1
```

La descarga pide solo los primeros 32 MiB de cada shard y exige respuesta parcial. Para el corpus principal se usan los mismos tres comandos con `dolma_scale_main_v1`. La descarga son 4,5 GiB y conviene repetirla si se corta, porque los recibos evitan bajar lo ya verificado. Los tiempos de los apartados 3 a 5 se leen de archivos `outputs/*_medicion.json`, escritos a mano a partir de `/usr/bin/time -l` en cada corrida. Corpus, SQLite y mediciones quedan fuera de Git, y sin ellos la sección informa NO EJECUTADO.

## 07_regimen_principal

### `07_regimen_principal`, sección 01 (runner de escala, apartados 1 a 12)

Los apartados 1 a 6 conservan las salidas de una Mac (Python 3.13.12, torch 2.14.1, numpy 2.5.4). Los apartados 7 y 8 se corrieron después en CPU con PyTorch 2.5.1+cpu. Los insumos se verifican contra el registro de artefactos del piloto. Las corridas del piloto se produjeron con el código del commit `7d20b78`, que se exporta con `git archive` como `code_root`. Antes del commit, la celda del apartado 4 dio resultados idénticos con ese código, comparación hecha fuera del notebook. Para repetir la auditoría completa de los 42 resultados hacen falta sus `doc_bits.npz` y checkpoints originales, que están en la máquina donde se entrenaron. Los estados v1 de corridas en curso hay que reiniciarlos con un directorio de resultados nuevo.

El inventario local del apartado 10 se hizo en la máquina de un integrante del equipo, y en su salida el nombre del host quedó tachado. Se genera con `python scripts/inspect_scale_resources.py` (salida en `outputs/resource_inventory/`). En cada máquina remota hay que correrlo con el Python de entrenamiento y agregar `--storage-root` por cada ruta de datos o checkpoints. No sumar el espacio de rutas del mismo filesystem. Cuota, persistencia y mantenimiento se confirman con el laboratorio. En esa etapa no se creó `scale_main_v1.json` con valores inventados.

La calibración del apartado 11 se corrió en `labo-s004-06` con `python -u scripts/validate_scale_cuda.py --calibrate --calibration-steps 100` en un checkout limpio de `e8f8c1b`. El Python del sistema no tenía torch y se usó el entorno de entrenamiento. Train y BPE de 32K verificados con hashes `6aff404e…` y `fc806d0e…`. Solo los recibos chicos se copiaron a la máquina local (`outputs/resource_inventory/labs004_training_env_*.json` y `labs004_calibration_100_20261118.json`, fuera de Git). El estado de unos 1,3 GB y los datos quedaron en el laboratorio. `procedencia.json` identifica commit, estado limpio y hashes. Después de la calibración se dejó de usar la GPU por instrucción del equipo hasta nuevo aviso.

### `07_regimen_principal`, sección 02 (igual cómputo)

Reconstrucción: dependencias en `requirements.txt`. Ejecutar las celdas desde la raíz con Jupyter o con `nbclient.NotebookClient`, kernel `python3` y timeout de 180 s por celda. Las salidas y checkpoints de los ejemplos quedan en `outputs/nb23_compute_*`, fuera de Git. `python -u scripts/validate_compute_comparison.py` corre estas mismas comprobaciones en CUDA y guarda una copia con salidas y procedencia en `outputs/validacion_computo_cuda_*`, sin Jupyter remoto. El script selecciona las celdas de código de esta sección por su `origen` (`23_comparacion_igual_computo.ipynb`). `--device cpu` completó las seis celdas en CPU, y la copia en GPU se guarda aparte sin sobrescribir las salidas del notebook. La salida del apartado 6 menciona «la calibración de 20 pasos», que es el valor por defecto de la calibración del apartado 9 de la sección 01.

### `07_regimen_principal`, sección 03 (tokenizadores finales)

Los cachés del constructor anteriores al recibo con huellas por documento requieren otra carpeta. La máquina de selección tenía 181 GiB de disco libre. El ejecutor secuencial vigila tiempo y VmRSS/VmHWM en Linux cada 50 ms, y un exceso breve invalida la búsqueda. El constructor individual no impone esas cotas. Las cotas no se aumentan porque otra máquina tenga más RAM. En un primer intento, la prueba del apartado 8.2 suponía que el worker imprimiría su PID antes del corte y falló. Se corrigió para usar el PID registrado por el padre y se repitió la sección completa.

Reconstrucción con el corpus principal, desde la raíz y con el snapshot extraído en `data/dolma_scale_main_v1/`:

```bash
python scripts/select_main_tokenizers.py --snapshot-root data/dolma_scale_main_v1 --out-dir outputs/tokenizers_main_selection_v1
python -u scripts/select_main_tokenizers.py --config outputs/tokenizers_main_selection_v1/registered_config.json --snapshot-root data/dolma_scale_main_v1 --out-dir outputs/tokenizers_main_selection_v1 --stage build --max-seconds 3600
```

El primer comando exige el manifiesto publicado y corre la auditoría completa antes de seleccionar. Puede leer `model_dev` para integridad, nunca para elegir. El presupuesto de una hora empieza después de la auditoría. `selection.json` conserva decisiones, exposiciones, código, comandos y cortes. Un intento cortado requiere otra salida. No pisar evidencia.

Recepción: copia comprimida en `outputs/traspaso_dolma_v1/` y contenido en `data/dolma_scale_main_v1/` (extracción de 59,4 s). Primera auditoría interrumpida con SIGINT (código 130) a las 19:47:18 UTC del 18/11. Durante la selección del 19/11 el padre terminó con 143/SIGTERM. Los recibos y el auxiliar forense quedan en el paquete. La construcción se detuvo el 19/11 a las 22:14:54 UTC por pedido del equipo de cerrar y continuar después. El intento quedó en `outputs/tokenizers_main_selection_v1/interrupted_final_20261119T221454Z/` y `registered_config.json` conserva la configuración exacta.

La selección y la matriz principal usaron el código de `9bddc41`, contrastado con Git. Para reconstruir la identidad histórica: `9bddc41`, el snapshot identificado y `registered_config.json` del paquete en un directorio nuevo. El código corregido de SIGTERM cambia la huella de procedencia pero no los algoritmos. Los JSON incluyen tiempos, así que reconstruir piezas y fusiones no reproduce el SHA de los JSON con telemetría. Paquete final: `outputs/traspaso_dolma_v1/tokenizers_main_final_v1_20261120.zip` (22.712.266 bytes), SHA-256 `5e7d75cc89614ad6f15902929f04490a1c4c6fb2e310dae12865a6218a611b29`, con CRC y hashes de sus 49 miembros verificados. Corpus, vocabularios y logs quedan fuera de Git.

### `07_regimen_principal`, sección 04 (preflight y protocolo, apartados 13 a 16)

Preflight: `python scripts/prepare_scale_preflight.py --out-dir outputs/scale_main_preflight_v2 --probe`, con directorio de salida nuevo y el snapshot y los tokenizadores finales en las rutas de `configs/scale_main_preflight_v1.json`. SHA-256 del recibo v2: `1d1f47c1692e116a91053d5a3f89fe33b5cd378f528078bee974e7ff26d52c9b`. Hash de configuración: `af90da3f7d8cc618697373d981ea8d8cdddb1336b6ad1f027b08bcfbc829d14e`. Las celdas reconstruyen las pruebas en CPU en directorios nuevos. No confundir espacio libre con cuota ni «una GPU por persona» con horas ilimitadas.

Paquete de calibración: `python scripts/prepare_scale_preflight.py --out-dir outputs/scale_main_preflight_v3 --probe --calibration-bundle`. La calibración se corrió en un checkout limpio de `99bb6d5c6ba92d411153d9f643e49c8ebdb160c9` con `python -u scripts/calibrate_scale_main.py --bundle outputs/scale_calibration_bundle_v1 --out-dir outputs/calibration_final_v1`. Para reconstruir, usar como `--bundle` la ruta `outputs/scale_main_preflight_v3/calibration_bundle`. El orquestador ejecuta solo las dos celdas con la etiqueta `calibrate_main_inputs_cuda`. Los recibos (`procedencia.json`, `calibration.json`, `inventory.json`, `encoding.json` y `calibration_execution.ipynb`) quedan en `outputs/calibration_final_remote_v1/`, fuera de Git. Los estados quedaron en el laboratorio: `bpe_train_state.pt` (1.326.529.024 bytes, SHA-256 `1d853ff361ea67885e344655f10b384a65c10f0d50cc53b80b6e21dbbf441dc9`) y `information_train_state.pt` (1.326.532.336 bytes, SHA-256 `6b5c0fc6aec79018ea4f324574d5a9c5d41a5e9e0de03b9685735506d8d3e6f8`). Son estados del corte de 600 actualizaciones, no modelos del estudio. La propuesta de un techo de 110 horas quedó retirada.

Flujos completos: `python scripts/prepare_main_streams.py --output-root outputs/main_streams_v1` (fuera de Git). Operación entre sesiones: por defecto una GPU en la máquina ya calibrada. El reparto 3/3/2 se usa solo después de registrar cada máquina. No terminar una sesión sin verificar el respaldo local fuera del laboratorio. Si falla, conservar el checkpoint remoto y no iniciar otra sesión. Traer solo los archivos de la corrida a un staging local con `rsync` o `scp`, excluyendo `_streams/`, `previous_attempts/`, corpus y `.part`, y verificar con:

```bash
python scripts/backup_scale_checkpoints.py --source outputs/lab_checkpoint_staging_v1/worker_0 --destination outputs/checkpoint_backups_v1/worker_0 --config configs/scale_main_v1.json --retain-generations 2
```

Cada worker usa su propio destino. Para restaurar, usar la generación en una raíz nueva con los mismos datos, tokenizadores y código, y reconstruir los flujos si no se conservaron. No elegir generaciones por pérdida.

Las conclusiones originales del apartado 16 mencionaban además que la cohorte externa está auditada pero no abierta, que BLiMP y la reversión tienen procedimientos y pilotos en CPU, y que ByteSpan tiene una comparación intrínseca final. Eso se trata en `08_capacidades_y_h4` y `10_extensiones_vocabulario`.

### `07_regimen_principal`, sección 05 (contrato de H2 y tablas)

Los ocho checkpoints reutilizados son los del preflight del viejo notebook 21 (ahora sección 04 de este notebook). La salida dice «notebook21». Artefactos locales: `outputs/results_contract_v1/historical_tidy.csv`, `historical_tables/`, `t1_current_selection.csv` y `summary.json`. Resumen versionado: `docs/datos/results_contract_v1_summary.json`. Reconstrucción: ejecutar solo esta sección con `outputs/scale_dolma_gpu_v1`, `outputs/pilot_dolma_v1` y `outputs/scale_categories_dolma_v1_reviewed` disponibles. No reejecutar las celdas anteriores con otra API. Los costos son los recibos observados, no presupuestos de GPU aprobados. El estado de los ocho modelos está en `PENDIENTES.md`.

## 08_capacidades_y_h4

### `08_capacidades_y_h4`, sección 01 (detectores de H4 y H2)

La primera celda imprime la raíz del repositorio (`information-guided-bpe-main`), que es la de la copia donde se ejecutó. Las pérdidas por token de los 42 modelos no estaban en ese entorno, por eso el apartado 6 usa los `loss_cv` agregados.

### `08_capacidades_y_h4`, sección 02 (capacidades y cruce de reservas)

BLiMP no está en el repositorio (CC-BY 4.0, se obtiene de `alexwarstadt/blimp`). La verificación con 5 de los 67 paradigmas reales se hizo fuera del notebook y no se reproduce. Los apartados 4 y 5 se llamaban 9 y 10 en el notebook original (los apartados intermedios nunca existieron en esta sección). Se conservaron las APIs ya integradas en `main` en lugar de duplicar los módulos que preveían las issues. Las dos celdas que repiten las pruebas (ids `27-bc218613` y `27-3a952e7c`) leen este notebook filtrando por `origen`. Las salidas muestran la raíz de la copia donde se ejecutaron (`information-guided-bpe-main`, `igbpe-main-preparation`).

Cruce real: recibos versionados `docs/datos/reserve_opening_v1_receipt.json`, `reserve_overlap_main_v1_report.json` y `dolma_final_accepted_v1_manifest.json`. `configs/main_reserve_ledger_v1.json` registra `opened/integrity_audit` con grupos externos verificados por SHA. Artefactos locales: `data/dolma_reserved_v1` (prefijos), `data/dolma_final_candidate_v1` (pool), `outputs/reserve_overlap_main_v1` (índice y primer cruce), `data/dolma_final_accepted_v1` (cohorte y verificación extendida). Reconstrucción: `scripts/prepare_reserved_sources.py --output data/dolma_reserved_v1`, `scripts/prepare_reserved_pool.py --raw-root data/dolma_reserved_v1 --output data/dolma_final_candidate_v1`, y ver `--help` de `audit_reserve_overlap.py` y `accept_reserved_cohort.py` para rutas y autorización. Usar configuración idéntica y rutas nuevas. El primer cruce se interrumpió y retomó: los 1.550,6 s del último tramo no son el costo total. La aceptación en CPU sumó unos nueve minutos.

BLiMP y reversión: `python scripts/prepare_blimp.py --output data/blimp_v1` y ejecutar solo esa sección. Checkpoints y tokenizadores en `outputs/scale_dolma_gpu_v1` y `outputs/tokenizers_main_selection_v1`. Resultados locales en `outputs/blimp_preparation_v1`, `outputs/reversal_preparation_v1` y `outputs/reversal_preparation_v2`. Los pesos del ajuste quedan en memoria y no alteran los originales.

## 09_extension_multilingue

### `09_extension_multilingue`, sección 01 (protocolo y corpus)

La condición para correr la matriz era revisar el protocolo, que el equipo confirmara la lista de idiomas y la matriz, y un turno de GPU que no compitiera con los ocho modelos principales. Al final los modelos se entrenaron en CPU (sección 02).

Reconstrucción, con `requirements.txt` instalado, desde la raíz y para cada idioma (`en`, `es`, `de`, `fi`, `tr`, `ru`, `eu`, `sw`):

```bash
python -c "import json,sys; sys.path.insert(0,'src'); from pathlib import Path; from information_guided_bpe.survey import multilingual_data as ml; ml.prepare_language(Path('.'), json.load(open('configs/multilingual_pilot_v1.json')), 'fi')"
python scripts/build_pilot_tokenizers.py --train data/multilingual_pilot_v1/fi/train.jsonl --dev data/multilingual_pilot_v1/fi/signal_dev.jsonl --language en --pretokenization gpt2 --order 3 --alpha 0.9 --sizes 8192 16384 --rules bpe information --train-max-bytes 33554432 --out-dir outputs/multilingual_pilot_v1/fi
```

`--language en` es el nombre del campo de texto en los JSONL, no el idioma. Cada idioma descarga 32 MiB, se prepara en medio minuto y construye sus tokenizadores en unos tres minutos con cerca de 3 GiB de RAM. El diagnóstico de japonés necesita su prefijo de 8 MiB: `ml.download_diagnostic(Path('.'), config, 'ja')`. Corpus y tokenizadores quedan en `data/multilingual_pilot_v1` y `outputs/multilingual_pilot_v1`, fuera de Git. Sin ellos los apartados 2 y 3 informan que no están preparados.

### `09_extension_multilingue`, sección 02 (resultados)

Requiere los corpus y tokenizadores de la sección 01 y los controles de `outputs/multilingual_controls_v1`. Para cada idioma, desde la raíz:

```python
import json, sys; sys.path.insert(0, 'src')
from pathlib import Path
from information_guided_bpe.survey import multilingual_data as ml, scale, scale_run
config = json.load(open('configs/multilingual_pilot_v1.json'))
settings = ml.scale_config(config, 'ru', 'cpu')            # o ml.control_scale_config(Path('.'), config, 'ru', 17, 'cpu')
for cell in scale.expand_grids(settings):
    scale_run.run_cell(cell, settings, Path('.'), backend='torch')   # reanudable
```

Cada modelo con 32 MiB tarda de 6 a 10 minutos en CPU con 4 hilos, y uno con 2 MiB unos 2 minutos. Los resultados quedan en `outputs/multilingual_models_v1` y `outputs/multilingual_model_controls_v1`, fuera de Git. Sin ellos, los apartados 4 a 6 informan que no se ejecutaron.

## 10_extensiones_vocabulario

### `10_extensiones_vocabulario`, sección 01 (ByteSpan)

El apartado 5 se llamaba 8 en el notebook original. Sus celdas se ejecutaron aparte y sus salidas se incorporaron sin reejecutar el piloto. No se modificó `SurveyBPE`. En la salida de su tercera celda se tachó la ruta local donde se guardó el recibo. El caché pickle de la señal es propio y local: no distribuirlo ni cargar uno de terceros, y no se versiona.

Reconstrucción del piloto, con `requirements.txt` instalado y los datos locales del corpus de ensayo (`data/dolma_scale_trial_v1`) y del piloto (`data/dolma_scale_pilot_v1`), primero las referencias y después la sección:

```bash
python scripts/build_pilot_tokenizers.py --train data/dolma_scale_trial_v1/train.jsonl --dev data/dolma_scale_trial_v1/signal_dev.jsonl --language en --pretokenization gpt2 --order 3 --alpha 0.9 --sizes 16384 32768 --rules bpe bpe_a information dispersion --train-max-bytes 33554432 --out-dir outputs/bytespan_pilot_v1/referencias
```

La sección tarda unos 10 minutos y necesita varios GiB de RAM por la señal de orden 7. Los tokenizadores y `resumen.json` quedan en `outputs/bytespan_pilot_v1`. Sin los datos, los apartados 2 a 4 informan NO EJECUTADO, y sin las referencias la tabla solo muestra ByteSpan.

Construcción final: se preservaron dos intentos anteriores en `outputs/bytespan_main_v1` y `outputs/bytespan_main_v1_verified`, que fallaron por comprobaciones del harness (metadatos y claves duplicadas del reporte), no por entrenamiento ni selección. El primer ajuste de señal costó 436,416 s. El segundo está en el recibo de costos. Para reconstruir, ejecutar solo el apartado 5 con los datos y dependencias de los tokenizadores finales, en una carpeta de salida nueva (`mkdir(exist_ok=False)` evita sobrescribir). Resultados en `outputs/bytespan_main_v1_validated`. `docs/datos/bytespan_main_v1_results.json` conserva métricas y hashes.

### `10_extensiones_vocabulario`, sección 02 (Scaffold y SA)

El train de los tokenizadores del piloto que no está disponible tiene hash `4dae5e2e…`. La construcción con 32 MiB se hizo con `scripts/build_pilot_tokenizers.py`, y la medición previa que reproduce los 1.868.157 tokens es la del 16 de noviembre en `outputs/tokenizer_scaling_32m`. El criterio de decisión se fijó en la issue #14, y la referencia de la sección 04 de `05_piloto_dolma` es la vieja #26 (así aparece en la salida del apartado 6). El cambio de la matriz prevista (BPE, información, Scaffold, SA y combinación) a Scaffold e información lo aprobó el equipo. El piloto está en el PR #69 (ver `PENDIENTES.md`). El primer paso es sin modelos (compresión, CV y uso del vocabulario con 16K).

Reconstrucción, con `data/dolma_scale_trial_v1` preparado (sección 02 de `06_datos_dolma`), desde la raíz:

```bash
python scripts/build_pilot_tokenizers.py --train data/dolma_scale_trial_v1/train.jsonl --dev data/dolma_scale_trial_v1/signal_dev.jsonl --language en --pretokenization gpt2 --order 3 --alpha 0.9 --sizes 16384 32768 --rules bpe information dispersion --train-max-bytes 33554432 --out-dir outputs/scaffold_sa_diag_v1/tokenizers
```

Tarda unos 5 minutos con 3,1 GiB de RAM. Los tokenizadores quedan en `outputs/scaffold_sa_diag_v1/`, fuera de Git. Sin ellos, los apartados 2 a 6 informan que no se ejecutaron.

## Plan integrado del equipo

Era el apartado 8 de la sección 02 de `03_medicion_y_diagnostico`. Lo conservamos como estaba, salvo la puntuación. Cuando dice «este notebook» o «esta sección» se refiere a `03_medicion_y_diagnostico`, y sus pendientes ya están reflejados en `PENDIENTES.md`.

### Plan integrado de continuidad y extensión (12/11/2026)

Decisión operativa del 12 de noviembre de 2026. La prioridad es preparar y ejecutar la comparación BPE/información en el régimen de mayor escala que pide el survey, después del piloto de la sección 01 de `05_piloto_dolma`. Scaffold-BPE + SA-BPE es una extensión secundaria acotada que reutiliza la evidencia y las herramientas del proyecto. La comparación principal no depende de que esa combinación mejore. Esta sección sustituye las propuestas de orden anteriores. No constituye una ejecución nueva ni modifica las salidas históricas. El [plan para compartir con el equipo](docs/plan-trabajo-equipo.md) distribuye entregables, revisiones y decisiones con este mismo orden.

#### 1. Un argumento que utiliza todo el recorrido anterior

La pregunta del survey sigue siendo si cambiar la selección de fusiones por información mejora BPB, con igual exposición a bytes y restricciones de eficiencia/capacidades. Las observaciones existentes justifican examinar los mecanismos y la generalización de esa selección, aunque el resultado no sea favorable.

- `01_tokenizadores`: fundamentos, BPE/BPE-A y ahorro sin superposición. Referencias para las propiedades de cualquier extensión.
- `02_experimentos_opus`, secciones 01–05: construcción del experimento, comparación bilingüe, desarrollo/reserva e inicialización por identidad de pieza. La sección 01 de `02_experimentos_opus` es histórica y tiene diferencias de evaluación. Las reservas consultadas no recuperan independencia.
- `02_experimentos_opus`, secciones 06–08: aproximación por tipos, margen de elección, cohesión, controles y estabilidad. Los 168 modelos muestran que reducir CV no basta para identificar una ventaja predictiva general. No prueban que el problema se resuelva corrigiendo solo la aproximación por tipos.
- `04_tokenizadores_a_escala` y sección 01 de este notebook: motor incremental, pretokenización común `gpt2` para nuevos pilotos Dolma, pérdidas alineadas a bytes y 40 tokenizadores hasta 32K. Incluyen dispersión y controles aleatorios. No hay que reconstruir esta infraestructura.
- Secciones 02 y 03 de este notebook: pipeline tidy, exposición de particiones y calibración de intervalos. La configuración histórica ejecutada arriba deja T1/T3/T4 vacías. La integración posterior de Dolma sí genera T1–T5. Son configuraciones distintas, no resultados contradictorios.
- Secciones 01 y 02 de `05_piloto_dolma` y sección 04 de este notebook: 42 modelos pequeños Dolma, siete condiciones y categorías/documentos. Ningún intervalo conservador global respalda una mejora de información. Más vocabulario o datos con `xs` no equivale a estudiar la capacidad de ~100M. En los fragmentos elegidos de la sección 02 de `05_piloto_dolma`, 62/63 tienen las mismas piezas locales y 63/63 posiciones de ventana distintas: es una limitación de atribución de esa muestra, no una frecuencia estimada para todo el corpus ni una invalidación del BPB original.

Todas las secciones anteriores son evidencia del recorrido. No todos tienen que ocupar una sección del paper ni reejecutarse. OPUS, piloto Dolma, régimen mayor y extensión se identifican por separado. Sus efectos no se mezclan como si fueran réplicas equivalentes.

#### 2. Preguntas, prioridades y condiciones de avance

Principal: ¿persiste el resultado mixto de información/BPE en un régimen mayor, con datos dimensionados, cómputo registrado y evaluación independiente? Es la continuación del survey, no una pregunta sustituida por combinar métodos. Si cambian capacidad y cantidad de datos, se estudia el nuevo régimen. No se atribuye causalmente toda diferencia al tamaño del modelo sin controles adicionales.

Secundaria: ¿controlar uso residual del vocabulario y diversidad de fuentes aporta algo distinto de uniformar información? La combinación Scaffold+SA permite una ablación, pero primero necesita una intervención medible, propiedades correctas y viabilidad. No se ha demostrado que esos mecanismos expliquen nuestros resultados.

Orden único: evidencia actual → cierre acotado de medición y preparación de escala → ejecución principal y piloto secundario con presupuesto separado → decisión de integración antes del test → tablas y escritura. La extensión puede avanzar durante la preparación de datos, pero no bloquear ni consumir los recursos reservados al principal. La escritura empieza con las tablas existentes y continúa durante todos los hitos.

#### 3. Hito 1: tres entregas de preparación, sin entrenamientos grandes

A — Evidencia y contexto. Asociar resultados de las secciones 02–04 de este notebook y de las secciones 01–02 de `05_piloto_dolma` con datos, configuraciones, código, entorno y hashes. Distinguir reconstrucción de derivados, reevaluación y entrenamiento. Mantener la política histórica como referencia y completar una sensibilidad acotada a cortes/contextos comparables en bytes con checkpoints existentes. Fijar fragmentos por una regla reproducible, rangos objetivo, exclusiones, contexto máximo en tokens y tratamiento de fronteras diferentes antes de medir. Una pérdida repartida proporcionalmente a bytes no es una sorpresa observada por byte. Declarar si la equivalencia de contexto solo es aproximada. Cierre: inventario y política de evaluación documentados, con resultado y límites del diagnóstico. No reejecutar todas las secciones para reorganizar.

Alcance inicial de A: 32K/×1, BPE/información, tres semillas (seis checkpoints existentes), por conexión con el vocabulario del survey. Fijar por hash hasta 64 documentos de desarrollo antes de medir. Documentar límites de muestra, no presentarla como confirmación ni ampliar automáticamente a todo el barrido.

B — Datos y cómputo de la comparación original. Preparar un régimen principal ~100M/32K, sin lanzar la grilla diagonal completa. Usar `survey.scale` para dimensionar y la infraestructura `scale_run`, `scale_audit` y pipeline para ejecutar/auditar. Agrupar hosts/copias y deduplicar antes del split. Fijar train, desarrollo y grupos/fuentes finales nuevos. Las fuentes reservadas del manifiesto actual aún necesitan auditoría cruzada. Registrar separadamente bytes de entrenamiento del tokenizador/señal y del Transformer. Elegir α y señal solo con train/desarrollo. Orden 3 y α=0,9 eran decisiones operativas del piloto, no una selección confirmatoria completada.

Dimensionamiento, no resultado experimental. `MODEL_LADDER['xl']` con 32K produce 110.532.864 parámetros totales y 84.973.056 no embebidos. Con 20 tokens únicos por parámetro no embebido y 4,574377947740193 bytes/token del BPE del piloto, se obtienen 7.773.977.470 bytes, unos 7,24 GiB, frente a 33.554.187 bytes de train actual. La cuenta se reconstruye con `scale.parameter_counts` y `configs/scale_dolma_gpu_v1.json`. Usa una heurística y una compresión aproximada, no establece un requisito empírico de suficiencia. Repetir épocas no agrega datos únicos. Medir nuevamente compresión y calibrar memoria/velocidad en la arquitectura objetivo antes de presupuestar. Los supuestos de `scale_v1.json` y los tiempos de `xs` no son mediciones del principal. Cierre B: manifiestos auditados, configuración con rutas/valores reales, matriz y recursos acordados. Si no es viable, revisar el alcance.

Adecuaciones de ejecución identificadas: `scale_run._torch` materializa flujos completos y guarda solo `model.pt` final. No conecta `TrainConfig.comparison_flops`, aunque `lm.train` ya admite evaluación a ese presupuesto. Antes del principal medir RAM/VRAM y, si hace falta, preparar lectura/codificación por bloques manteniendo flujo y bytes, conectar el presupuesto de cómputo y guardar el estado requerido para su auditoría/evaluación. `scale_audit.audit` compara BPE/información con tres semillas y supuestos del piloto: adaptar cobertura y controles a la matriz nueva. Estas adecuaciones se verifican con ejemplos pequeños en notebooks y no implican modificar resultados ni firmas históricas. No confundir reutilización del circuito con soporte completo ya implementado.

C — Pertinencia de la extensión. Revisar antecedentes y especificaciones. Medir en BPE/información existentes uso residual, piezas poco/nunca usadas, componentes intermedios y concentración entre grupos. Comparar intrínsecamente con `dispersion` si las entradas coinciden, sin renombrarla SA-BPE. Relacionar descriptivamente con pérdidas en bytes, sin confundir rareza con un embedding probado como poco entrenado ni asociación con causalidad. No seleccionar vocabularios por su BPB favorable. Cierre: una decisión fundamentada de implementar/descartar, una intervención verificable y un presupuesto de piloto. Si se descarta, A/B y la comparación original siguen adelante.

Alcance inicial de C: seis tokenizadores existentes (BPE/información/dispersión × 16K/32K), mismo prefijo de train usado en su construcción y desarrollo identificado. No hay nueva búsqueda de parámetros ni entrenamiento neuronal.

#### 4. Hito 2: comparación principal y piloto de la extensión

Prioridad principal — ocho modelos grandes según el survey. BPE e información con tres semillas cada uno. BPE-A y dispersión con una cada uno, exploratorios. Mantener textos, exposición a bytes, arquitectura, tamaño de vocabulario, inicialización controlada, pretokenización y codificación comunes dentro de este método. ByteSpan se completa como comparador del piloto de tokenizadores, no se agrega automáticamente al entrenamiento principal. Definir checkpoints del presupuesto fijo y al alcanzar los FLOPs de BPE antes de entrenar. No elegir el mejor retrospectivamente. Auditar cobertura de bytes, firmas, pérdidas y costos como en 18/20. Cierre: matriz completa o interrupción documentada y T1–T5 de desarrollo reconstruidas. El resultado nulo se informa y no dispara otra grilla automática.

Prioridad secundaria — extensión acotada. Si C justifica avanzar, implementar referencia pequeña y versión eficiente en `src/`, con comprobaciones explicadas en notebooks: reversibilidad, determinismo, cobertura UTF-8, ahorro sin superposición, reactivación/descomposición y recuperación de componentes. No crear suite separada de tests ni modificar silenciosamente protocolos históricos firmados. Presupuestar primero tokenizadores de 16K piezas activas, con entradas compartidas y costos separados de nodos internos.

Si el piloto intrínseco y los recursos permiten pasar a modelos pequeños, la matriz de análisis es BPE, información/CV, Scaffold, SA adaptado y Scaffold+SA × tres semillas = quince modelos. BPE/Scaffold/SA/combinación forman la ablación de dos factores. Información conecta la extensión con la propuesta original y no es un tercer componente. Quince es el total de modelos analizados: reutilizar los existentes solo tras verificar identidad completa de datos, tokenizador, inicialización, entrenamiento y evaluación. Presupuestar los faltantes. Mantener bytes, arquitectura y vocabulario activo comparables y registrar cómputo. Cerrar estadístico, intervalos, categorías, ejemplos y fallos antes de ejecutar. Cierre: una matriz auditada y una decisión de escala, con efectos favorables/desfavorables. No reservar la conclusión solo para un promedio ganador ni añadir variantes sin una pregunta nueva. Este piloto no tiene prioridad sobre los ocho principales.

#### 5. Especificación y antecedentes de Scaffold + SA

Scaffold-BPE (AAAI 2025): usa tokens intermedios marcados durante la construcción y descompone los que sobreviven al codificar. El presupuesto final cuenta piezas activas. Sus autores reportan mejoras neuronales y ya evalúan Scaffold+BPE-Dropout. Fuentes: [artículo con algoritmos](https://arxiv.org/html/2404.17808v3), [publicación AAAI](https://ojs.aaai.org/index.php/AAAI/article/download/34633/36788), [repositorio consultado](https://github.com/Aaron-LHR/Scaffold-BPE), cuyo README aún anuncia futura publicación del código. No asumir una implementación oficial utilizable.

SA-BPE (ACL 2026): regulariza selección por cobertura de repositorios/lenguajes y reporta menos tokens poco entrenados en código. No demuestra mejora de BPB en Dolma. Fuentes: [publicación](https://aclanthology.org/2026.acl-long.1812/), [artículo completo](https://arxiv.org/html/2604.14053v1), [código oficial](https://github.com/pchizhov/sa-bpe) y [puntuaciones](https://raw.githubusercontent.com/pchizhov/sa-bpe/main/sabpe/scoring.py). El artículo propone extensión a lenguaje natural y combinación con PickyBPE. También estudia poda posterior. Son antecedentes cercanos, no una combinación genérica sin precedente.

Hipótesis propia: diversidad de fuentes evita algunas piezas específicas, mientras Scaffold recupera espacio de intermediarios incluso de palabras comunes. Pueden ser complementarios, redundantes o perjudiciales. Se mide contra ambos componentes y contra información/BPE. Mejorar BPE no basta para demostrar utilidad de combinar y mejorar ambos componentes no prueba superaditividad sin un estadístico/escala de interacción definidos.

Adaptación de protocolo: usar grupos de host/copia en lugar de repositorios, comprobando diversidad efectiva. Una variante monolingüe publicada que sirve de punto de partida es `f(par) × log(1 + G(par))`. No incluir factor de lenguajes de programación ni agregar α como tercer componente. La dispersión del proyecto minimiza DP dentro de un filtro de ahorro y no equivale a esa fórmula. Separar frecuencia residual cruda del score de selección: una posible extensión conserva el umbral de Scaffold con la máxima frecuencia cruda vigente, en una estructura separada de la cola ponderada. Debe recuperar Scaffold al apagar SA. Esa equivalencia no está verificada aún. Definir IDs internos, piezas base protegidas, reactivación, desempates y casos de autorrepetición.

Cambio de alcance explícito: Scaffold modifica la codificación/conjunto activo, algo que `SurveyBPE` no soporta agregando solo otra función de selección. La extensión debe registrar esa diferencia y su codificador compartido/política de descomposición como factor controlado antes de implementar. No afirmar que conserva la codificación estándar ni modificar por ello el método principal del survey. Conservar `gpt2` y los bytes entre brazos comparables.

Registro de búsqueda del 12 de noviembre: artículos primarios, discusión/apéndices y repositorios. Consultas incluyeron `"Scaffold-BPE" "SA-BPE"`, `"Scaffold-BPE" "source-attributed"`, `"Scaffold-BPE" "source attribution"`, `"Scaffold-BPE" "dispersion"`, `"Scaffold-BPE" "SuperBPE"` y `"SA-BPE" "PickyBPE"`. No se encontró una evaluación específica Scaffold+SA en lenguaje natural. No es prueba de ausencia ni revisión exhaustiva de citas/implementaciones. La contribución plausible sería evidencia de complementariedad/transferencia controlada, no haber inventado combinar regularización y poda. SuperBPE+Scaffold quedó secundario porque amplía además fronteras de pretokenización. No se verificó su novedad. No se entrenó ninguna combinación.

#### 6. Hito 3: decidir integración antes del test y evaluar

Mientras el survey siga vigente, conservar un único contraste confirmatorio principal información/BPE. Antes de abrir test fijar métodos, checkpoints, semillas, estadístico/esquema de intervalos, categorías, capacidades y márgenes. La sección 03 advierte subcobertura con pocas semillas: el esquema exploratorio no se convierte automáticamente en una garantía confirmatoria. Las categorías actuales no equivalen a entidades/idioma. H4 completa necesita detectores validados. Conservar los márgenes del survey: tokens/byte <1,03, BLiMP >−2 puntos y reversión >−3 puntos, con la inferencia acordada antes del test. La comparación a igual bytes tampoco reemplaza la de igual cómputo.

La combinación solo escala con propiedades correctas, aporte interpretable y recursos adicionales acordados, no por una media favorable. Tres semillas de Scaffold, SA y combinación suman nueve modelos grandes adicionales a los ocho principales. Compartir BPE/información solo bajo identidad de protocolo. Es opcional y no está presupuestado. Menos semillas exige declarar su limitación exploratoria. Cerrar antes del test si participa como análisis secundario fijado o queda como estudio de desarrollo. Una validación futura posterior requiere grupos nuevos, no reabrir el test para elegir variantes.

Agrupar relacionados antes del split y registrar exposición. Las reservas históricas abiertas no recuperan independencia. Si el presupuesto no permite la extensión grande, se conserva principal+piloto secundario. Si no permite el principal, acordar reducción explícita del alcance, sin presentar modelos pequeños como cumplimiento de ~100M. Ningún resultado nulo obliga a expandir la grilla.

#### 7. Tablas, escritura, responsabilidades y cierre

- T1: compresión, CV, uso del vocabulario, fuentes, margen de elección, error de aproximación y costos. Distinguir métricas por tipos/ocurrencia. El error de OPUS no se traslada numéricamente a Dolma.
- T2: BPB y CV de pérdida del principal y controles. Extensión en panel separado con condiciones comparables. Distinguir razón de totales de media de razones e intervalos de políticas de contexto diferentes.
- T3: categorías con soporte, contribuciones que reconstruyen ΔBPB y heterogeneidad documental. Ejemplos deterministas favorables/desfavorables/neutros.
- T4: asociaciones descriptivas entre mecanismos y resultado, sin mezclar escalas/corpus/presupuestos como réplicas ni afirmar causalidad.
- T5: exposición separada, costos de señal/tokenizador/búsqueda/modelo, FLOPs aproximados, tiempos medidos y capacidades realmente evaluadas.

La ingesta integrada existente es `configs/pipeline_dolma_categories_v1.json`. `scripts/run_pipeline.py` tiene etapas de resultados y entrenamiento separadas. La configuración principal nueva y su comando se documentarán cuando haya datos/valores reales. No presentar `scale_v1.json`, con supuestos y rutas incompletas, como principal listo para ejecutar. Reutilizar código y circuito, no asumir compatibilidad automática de artefactos.

Reparto propuesto, sin nombres/fechas asignados: A evidencia/contexto/tablas. B datos/calibración/escala principal. C literatura/especificación/piloto secundario. Escribir desde ahora método y evidencia existente y completar resultados al cerrar hitos. El primer entregable conjunto es un protocolo principal viable y una decisión documentada sobre la extensión, no otra grilla exploratoria abierta.

Embeddings y aplicación permanecen como líneas posteriores con pregunta y presupuesto propios. Ya hay control de inicialización por pieza. En el modelo entrada y salida comparten pesos. No comparar coordenadas de espacios entrenados por separado como si estuvieran alineados, ni atribuir utilidad predictiva a un visor. No bloquean los hitos anteriores.

## Evaluación final del régimen principal (notebook 07, sección 06)

Registramos una única apertura el 1/12/2026 a las 01:02 UTC, a nombre de María Saráchaga y con autorización de Estanislao. El alcance previo figura en `configs/final_evaluation_v1.json` y en la issue #18. Verificamos los 14 checkpoints contra la auditoría de desarrollo y persistimos el recibo y el consumo antes de calcular pérdidas.

Las pasadas de pérdidas, BLiMP y reversión corrieron en `labo-s004-05` (RTX 4090). Los comandos de entrada son `scripts/evaluate_final_bpb.py`, `scripts/evaluate_final_capabilities.py` y `scripts/evaluate_final_information.py`. La sección 06 lee los agregados versionados en `docs/datos/final_evaluation_v1_*.json`. Los SHA coinciden con los del laboratorio y las pérdidas por token quedan fuera de Git. El [registro de la ejecución en #18](https://github.com/estanislaomolina/information-guided-bpe/issues/18#issuecomment-7299462512) y el [respaldo verificado en Drive](https://github.com/estanislaomolina/information-guided-bpe/issues/18#issuecomment-7299836524) documentan la reconstrucción.
