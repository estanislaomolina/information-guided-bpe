# A contestar tras finalizar la Fase 1: ¿Qué aspecto de la relación entre tokenización, costo y capacidades todavía no está suficientemente resuelto?

El análisis sistemático de la literatura revela un vacío fundamental que define el estado del arte en segmentación de texto: **la falta de un criterio general, unificado y validado para diseñar tokenizadores que optimicen el costo end-to-end de un modelo de lenguaje** (incluyendo longitud de secuencia, parámetros de embeddings, proyección de salida, memoria y latencia) **mientras se preserva de manera verificable un conjunto amplio de capacidades lingüísticas y de desempeño downstream**. 

Los enfoques existentes tienden a optimizar componentes de manera aislada (como la compresión, el tamaño del vocabulario o la velocidad de procesamiento) y evalúan su impacto mediante tareas sumamente acotadas o métricas intrínsecas que no predicen consistentemente el comportamiento de los modelos en producción.

Este gran vacío de investigación se desglosa en los siguientes aspectos críticos no resueltos:

### 1. La desconexión y falta de alineación entre los cuatro tipos de costo
El costo computacional y financiero de un sistema de lenguaje se divide en cuatro dimensiones que la literatura actual no ha logrado unificar en un solo marco de optimización:
*   **Costo de tokenización:** El tiempo físico de CPU y los recursos requeridos para codificar y decodificar el texto (donde herramientas como SentencePiece pueden acelerar drásticamente el preprocesamiento pero no alteran el costo interno del Transformer).
*   **Costo del modelo:** Los FLOPs físicos consumidos por posición, el tamaño en memoria de la matriz de embeddings y la proyección de salida (softmax), el tamaño de la caché KV y el balance entre las fases de pre-llenado (*prefilling*) y decodificación (*decode*).
*   **Costo de entrenamiento:** Las horas de GPU consumidas y la energía requerida para que el modelo converja sobre un volumen de datos dado.
*   **Costo comercial:** El precio facturado por los proveedores de APIs comerciales por volumen de tokens transmitidos.

La literatura demuestra que **estos costos no escalan de manera proporcional ni unificada**. Por ejemplo, reducir el conteo de tokens en una API comercial mediante tokenizadores de alta compresión disminuye el costo de facturación, pero no necesariamente reduce de forma equivalente el costo físico de hardware (FLOPs y memoria de atención) del Transformer subyacente. Del mismo modo, aumentar el tamaño del vocabulario para disminuir la fertilidad (tokens por palabra) incrementa el tamaño de la capa softmax y los embeddings, lo que a menudo cancela las ventajas de compresión al elevar los FLOPs de cómputo por palabra y degradar la latencia.

### 2. La brecha entre compresión intrínseca y desempeño real downstream
Durante mucho tiempo se asumió de manera dogmática que la efectividad de algoritmos como BPE se debía a su capacidad para minimizar el recuento de tokens en el corpus (CTC). Sin embargo, evaluaciones experimentales controladas con modelos a gran escala demuestran que **la compresión pura no está correlacionada de forma directa con el desempeño downstream** (con un coeficiente de Pearson de apenas 0.241 entre CTC y exactitud promedio). 

Asimismo, las métricas intrínsecas clásicas, como la **fertilidad** y la **paridad** (paridad multilingüe), se utilizan de forma generalizada en la literatura como indicadores de calidad. No obstante, los análisis demuestran que **estas métricas intrínsecas no son predictoras viables del rendimiento real del modelo**, funcionando como condiciones de umbral necesarias pero no suficientes.

### 3. La falta de aislamiento de los mecanismos causales de degradación
Cuando se elimina la pre-tokenización (como en el modo de preprocesamiento "Identity" o en enfoques puros de bytes/caracteres) para dar libertad absoluta al algoritmo de maximizar la compresión, se observa empíricamente una fuerte degradación en el desempeño downstream en benchmarks de programación y razonamiento. 

Sin embargo, **la contribución causal de la estructura morfológica, las fronteras de palabras y otros efectos distribucionales todavía no está aislada** en la literatura. Los experimentos evidencian la caída de desempeño, pero no prueban formalmente si el origen es la pérdida de la alineación de morfemas o distorsiones puramente estadísticas en la distribución de las secuencias.

### 4. La limitación metodológica en la evaluación del "razonamiento"
Los estudios evalúan la calidad de los tokenizadores sobre tareas asociadas con razonamiento (como MathQA, MMLU, GSM8K o HumanEval). No obstante, el hecho de que un tokenizador optimizado rinda mejor en estos entornos **aporta evidencia sobre el desempeño en benchmarks específicos de razonamiento, pero no demuestra la preservación universal del razonamiento del modelo**. El uso del término "capacidades cognitivas" resulta inexacto en la literatura técnica actual, debiendo limitarse a la medición estricta de métricas downstream y benchmarks lingüísticos.

### 5. Clasificación de la reducción de vocabulario en tiempo de inferencia
El desarrollo de metodologías avanzadas de **Reducción de Vocabulario Sin Pérdidas (K-LVR)** permite proyectar exactamente distribuciones probabilísticas entre tokenizadores incompatibles y habilitar ensambles multimodelo eficientes sobre el Vocabulario Común Máximo (MCV). 

A pesar de su innegable valor técnico, este campo se sitúa en un eje periférico clasificado como **"Compatibilidad y transformación entre vocabularios en inferencia"**. No resuelve la pregunta de cómo diseñar y preentrenar el tokenizador óptimo inicial, sino cómo mitigar las consecuencias de la fragmentación de vocabularios una vez que los modelos ya han sido entrenados.

En consecuencia, definir cómo seleccionar y entrenar la granularidad (tokens, subpalabras, superpalabras o parches de bytes) y el tamaño de vocabulario óptimo bajo un presupuesto computacional determinado, manteniendo de manera verificable la calidad del modelo, sigue siendo el principal interrogante abierto de la disciplina.

---

## Paper 1: [Between words and characters: A Brief History of Open-Vocabulary Modeling and Tokenization in NLP](https://arxiv.org/pdf/2112.10508)

**Referencia**: Sabrina J. Mielke, Zaid Alyafeai, Elizabeth Salesky, Colin Raffel, Manan Dey, Matthias Gallé, Arun Raja, Chenglei Si, Wilson Y. Lee, Benoît Sagot, Samson Tan. (2021). Between words and characters: A Brief History of Open-Vocabulary Modeling and Tokenization in NLP.

**Familia**: Artículo de revisión / Encuesta de literatura (survey).

**Problema**: El diseño y la selección de las unidades de texto óptimas que deben modelar los sistemas de procesamiento de lenguaje natural (NLP). El artículo aborda cómo la transición histórica desde modelos que operan con palabras discretas y atómicas hacia enfoques basados en subpalabras ha permitido resolver el modelado de vocabulario abierto, planteando si la meta final reside en enfoques puros a nivel de caracteres o de bytes.

**Hipótesis**: No existe una única solución mágica ("silver bullet") en tokenización que sea óptima para todas las aplicaciones de NLP. El diseño y la reflexión sobre la granularidad del texto (desde bytes hasta expresiones multipalabras) siguen siendo indispensables y dependen críticamente de la aplicación.

**Método**: Revisión y análisis descriptivo sistemático de la literatura científica. Conecta diferentes líneas de investigación desarrolladas tanto en la era pre-neuronal como en la neuronal para mostrar cómo se han diseñado y evaluado los enfoques de segmentación híbridos y basados en aprendizaje.

**Modelos y datos**: Al ser un artículo de revisión exhaustiva, no introduce conjuntos de datos cuantitativos propios ni propone nuevos modelos predictivos entrenados desde cero. En su lugar, sintetiza y teoriza sobre algoritmos existentes en la literatura (tales como BPE, WordPiece, Unigram, y modelos de caracteres y bytes).

**Baselines**: Los puntos de comparación conceptuales analizados a lo largo del texto son las arquitecturas clásicas de NLP: el modelado tradicional a nivel de palabras (con vocabularios cerrados o diccionarios de respaldo), los modelos puros a nivel de caracteres, y las aproximaciones basadas en subpalabras dominantes.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** El estudio analiza y compara conceptualmente la granularidad de todas estas unidades: bytes, caracteres, subpalabras (tokens), palabras y expresiones de múltiples palabras.

**Métricas de compresión**: Se discuten desde una perspectiva analítica, evaluando la eficiencia en términos de la relación inversa entre el tamaño del vocabulario de la unidad seleccionada y la longitud de secuencia resultante.

**Métricas de costo**: Analiza conceptualmente el impacto de la granularidad en el costo computacional y en la velocidad de inferencia, destacando cómo las subpalabras permiten mantener vocabularios pequeños mientras habilitan un procesamiento rápido en comparación con la excesiva longitud de las secuencias de caracteres.

**Métricas de capacidad**: Evalúa de manera teórica la capacidad de los enfoques para realizar modelado de vocabulario abierto (open-vocabulary modeling), su nivel de generalización ante palabras o caracteres no vistos, y cómo resuelven problemas morfológicos sin sufrir de palabras fuera de vocabulario (OOV).

**Resultados principales**: 
1. Concluye de manera categórica que no existe una única segmentación perfecta o "silver bullet" para todas las tareas en NLP.

2. Demuestra cómo las aproximaciones híbridas y de subpalabras estadísticas resuelven de forma viable los balances de velocidad e inferencia con vocabularios pequeños.

3. Reafirma la necesidad de que la comunidad científica siga reflexionando de forma seria sobre el diseño de la tokenización para optimizar las aplicaciones del lenguaje.

**¿Mide costo real o solamente longitud?**: Al ser una recopilación sistemática, analiza y discute cualitativamente los balances teóricos entre la longitud de secuencia (caracteres frente a subpalabras) y su impacto directo en la inferencia, sin realizar mediciones cuantitativas directas o físicas de hardware en el estudio.

**¿Evalúa razonamiento?**: No evalúa directamente capacidades de razonamiento a través de experimentos de ejecución propios; resume de forma cualitativa los resultados reportados en investigaciones previas sobre tareas de NLP clásicas y traducción automática.

**Fortalezas**:
- Proporciona una excelente contextualización histórica que unifica de forma muy clara las eras pre-neuronal y neuronal del procesamiento de texto.

- Ofrece un mapa estructurado de las granularidades posibles, ayudando a los investigadores a identificar los puntos ciegos y decisiones de diseño detrás de los tokenizadores modernos.

**Limitaciones**: Al tratarse de un estudio teórico e histórico de síntesis, carece de experimentos empíricos nuevos o propuestas algorítmicas originales que introduzcan métricas cuantitativas inéditas en el área de la tokenización.

**Relación con nuestro proyecto**: Nos brinda la fundamentación teórica e histórica esencial para justificar por qué es necesario optimizar o alterar los tokenizadores tradicionales de subpalabras, proveyendo la taxonomía clásica para situar nuevas metodologías de granularidad y modelado de vocabulario abierto.

**Ideas o experimentos derivados**:
- Estudiar cómo los nuevos enfoques que rompen la barrera de las subpalabras (como el uso de superwords que cruzan espacios en SuperBPE o el uso de parches dinámicos basados en entropía de bytes en BLT) expanden y redefinen el mapa taxonómico presentado en esta revisión.

- Diseñar una comparativa sistemática basada en morfología para medir si los métodos híbridos clásicos de palabras y caracteres logran mejor interpretabilidad semántica en dominios técnicos en comparación con BPE regular.

---
## Paper 2: [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/pdf/1508.07909)

**Referencia**: Rico Sennrich, Barry Haddow, Alexandra Birch. (2016). Neural Machine Translation of Rare Words with Subword Units. In Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1715–1725.

**Familia**: Algoritmos de segmentación de texto por subpalabras (creación y adaptación de Byte Pair Encoding - BPE para NLP).

**Problema**: La traducción de palabras raras y fuera de vocabulario (OOV) en traducción automática neuronal (NMT). Los modelos neuronales de traducción convencional operan típicamente con un vocabulario fijo y limitado (de 30,000 a 50,000 palabras), mientras que la traducción real es un problema de vocabulario abierto. Esto es especialmente crítico en lenguas con procesos de formación de palabras altamente productivos (como la aglutinación y composición del alemán).

**Hipótesis**: La segmentación de palabras raras en unidades de subpalabras adecuadas es suficiente para que la red de traducción neuronal aprenda mapeos y traducciones transparentes, logrando generalizar este conocimiento para producir y traducir palabras que no fueron vistas durante el entrenamiento (como nombres mediante copia, compuestos por traducción composicional y préstamos por transformaciones morfológicas).

**Método**: Adaptación del algoritmo de compresión de datos Byte Pair Encoding (BPE) (Gage, 1994) para realizar segmentación de palabras en subpalabras de longitud variable. Se evalúan dos aproximaciones: aprender dos codificaciones BPE independientes (una para origen y otra para destino) o aprender una codificación conjunta sobre la unión de ambos vocabularios (joint BPE) para maximizar la consistencia entre los textos.

**Modelos y datos**: Modelo de traducción automática neuronal encoder-decoder con redes recurrentes (GRU) y mecanismo de atención (Bahdanau et al., 2015). Evaluación en las tareas de traducción de WMT 2015 para los pares Inglés→Alemán (4.2 millones de pares de frases, ~100M tokens) e Inglés→Ruso (2.6 millones de pares de frases, ~50M tokens).

**Baselines**:

1. Un modelo a nivel de palabras tradicional que hace respaldo (back-off) a un diccionario bilingüe externo para traducir las palabras fuera de vocabulario (WDict).

2. Un modelo que simplemente reemplaza las palabras OOV por la etiqueta de desconocido (WUnk).

3. Segmentación basada en bigramas de caracteres clásicos con una lista de palabras más frecuentes sin segmentar (C2-50k).

4. Enfoques tradicionales de segmentación morfológica y de compuestos para traducción estadística como Morfessor, segmentación basada en frecuencia y reglas de separación por guiones.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara principalmente tokens de longitud variable (subpalabras BPE), caracteres y n-gramas de caracteres (bigramas) de longitud fija.

**Métricas de compresión**: Se evalúa la eficiencia midiendo la longitud resultante de la secuencia (número de tokens o # tokens) frente al tamaño del vocabulario (número de tipos o # types) y la cantidad de tokens desconocidos en desarrollo o pruebas (# UNK).

**Métricas de costo**: Evaluación cualitativa de eficiencia temporal y espacial: reducción del vocabulario de la red (para optimizar la velocidad en la capa Softmax y reducir el costo en memoria) frente a la minimización de la longitud de la secuencia de texto (para evitar que las redes tengan que pasar información a través de distancias excesivas).

**Métricas de capacidad**: Calidad de traducción global mediante BLEU y CHRF3 (F-score de n-gramas de caracteres). También evalúa de forma específica la puntuación F1 de unigramas segmentada para todas las palabras del conjunto de prueba, para palabras raras (fuera de las 50,000 más frecuentes) y para palabras completamente desconocidas (OOVs).

**Resultados principales**: 

1. La tokenización por subpalabras BPE permite un modelado de traducción de vocabulario abierto nativo en la propia red neuronal, sin recurrir a diccionarios o post-procesamiento bilingüe externo.

2. Los modelos de subpalabras BPE superan de forma consistente al baseline de palabras con diccionario de respaldo en hasta 1.1 BLEU para Inglés→Alemán y 1.3 BLEU para Inglés→Ruso.

3. El aprendizaje conjunto (joint BPE) es el más eficaz porque unifica los criterios de segmentación a nivel de origen y destino, lo cual es de gran utilidad cuando se trabaja con alfabetos distintos (como el cirílico y el latino en Inglés→Ruso) para facilitar la transliteración de nombres propios.

4. Reducir el vocabulario de la red utilizando subpalabras estabiliza y mejora la precisión general, ya que las unidades de subpalabras sufren de menor dispersión de datos (data sparseness) en comparación con palabras completas poco comunes.

**¿Mide costo real o solamente longitud?**: Analiza teóricamente el compromiso de costo computacional entre la longitud de la secuencia y el tamaño del vocabulario, midiendo empíricamente la longitud en número de tokens en el corpus. No computa mediciones físicas directas de hardware (como FLOPs de GPU o tiempos de ejecución de entrenamiento en milisegundos).

**¿Evalúa razonamiento?**: No. Evalúa estrictamente capacidades de traducción de lenguas y generalización morfológica (habilidad para aprender composicionalidad en compuestos, transliteración y flexión verbal o nominal).

**Fortalezas**:

- Resuelve el cuello de botella del vocabulario OOV de forma completamente autocontenida dentro de la propia arquitectura NMT.

- Al representar el texto mediante unidades interpretables de longitud variable, las capas de atención de la red logran centrarse en morfemas y estructuras altamente semánticas.

- El algoritmo adaptado se convirtió en el estándar de tokenización indiscutido de la era de los modelos de lenguaje modernos.

**Limitaciones**:

- La segmentación de subpalabras BPE es puramente estadística (basada en frecuencias de co-ocurrencia) y a veces produce cortes morfológicos que no tienen consistencia lingüística o semántica intuitiva (aunque la red es capaz de aprender a traducirlos a pesar de ello).

- La elección del número óptimo de operaciones de fusión de BPE es un hiperparámetro empírico y un tanto arbitrario.

**Relación con nuestro proyecto**: Es el artículo fundacional de la tokenización clásica en el NLP neuronal. Nos proporciona la base teórica y conceptual sobre cómo la segmentación en subpalabras aborda el balance entre costo en Softmax (tamaño de vocabulario) y longitud de secuencia, un problema central al que se enfrentan todos los tokenizadores y métodos de compresión posteriores analizados en el proyecto.

**Ideas o experimentos derivados**: Estudiar si el sesgo estadístico de BPE hacia fusiones basadas en frecuencia degrada el rendimiento en dominios altamente especializados (como medicina o finanzas) si no se le asiste con morpho-supervisión o aproximaciones sin pre-tokenizar.
Evaluar la robustez al ruido (como errores tipográficos en el texto de entrada) que tiene un modelo entrenado con la segmentación rígida de BPE versus aproximaciones flexibles de carácter o byte puro.

---
## Paper 3: [SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://aclanthology.org/D18-2012.pdf)

**Referencia**: Taku Kudo, John Richardson. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pages 66–71.

**Familia**: Sistemas y pipelines de procesamiento, tokenización y detokenización de texto neuronal independientes del idioma.

**Problema**: Las herramientas de segmentación de subpalabras dominantes (como subword-nmt) asumen de manera predeterminada que el texto de entrada ya ha sido pre-tokenizado a nivel de palabra por herramientas externas dependientes del idioma (por ejemplo, Moses para lenguas occidentales, KyTea o MeCab para japonés, segmentadores específicos para chino o coreano). Esto tiene tres grandes inconvenientes:

1. No se pueden diseñar sistemas puramente end-to-end ni multilingües sencillos, ya que la gestión de reglas hechas a mano para cada lengua es compleja.

2. Muchas lenguas no usan espacios entre palabras (como el japonés o chino), por lo que requieren costosos y heurísticos analizadores morfológicos previos.

3. La tokenización no es reversible de manera exacta y sin pérdidas (lossless), puesto que la pre-tokenización destruye información original sobre espacios múltiples o consecutivos.

**Hipótesis**: El procesamiento neuronal del texto puede mejorarse y simplificarse mediante un tokenizador que trabaje directamente sobre oraciones en bruto (raw sentences) sin pre-tokenización externa, tratando el espacio en blanco como un carácter ordinario (representado con un carácter especial "_"). Esto permite que el pipeline sea reversible de manera trivial (detokenización sin pérdidas) e independiente de cualquier lenguaje específico.

**Método**: SentencePiece implementa un motor que trata la entrada simplemente como una secuencia de caracteres Unicode en bruto. Introduce el concepto de tratamiento de espacios como caracteres ordinarios (usando el símbolo meta "_") para garantizar que decode(encode(x)) == x de forma exacta e inequívoca. Ofrece integrados dos algoritmos de subpalabras: BPE y el modelo de lenguaje Unigram (que opera top-down eliminando tokens para maximizar la verosimilitud del corpus). Adicionalmente, incluye normalización personalizable e integrada de caracteres (como variantes de NFKC) dentro del propio modelo autocontenido.

**Modelos y datos**: Sistema de traducción automática neuronal GNMT (Google Neural Machine Translation) implementado con redes LSTM. Validación experimental en la tarea de traducción Inglés-Japonés utilizando el corpus de Wikipedia de la Kyoto Free Translation Task (KFTT) (440k frases de entrenamiento, 1166 de desarrollo y 1160 de prueba).

**Baselines**:

1. Un modelo a nivel de palabras convencional (Word model baseline).

2. SentencePiece entrenado con pre-tokenizadores externos convencionales específicos de cada idioma (Moses para inglés y KyTea para japonés) frente a SentencePiece sin pre-tokenización (entrenado de forma directa sobre texto en bruto).

3. La herramienta estándar subword-nmt.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara unidades de tokens (subpalabras) extraídas de manera agnóstica desde secuencias de caracteres Unicode crudos.

**Métricas de compresión**: El estudio no se centra en optimizar tasas de compresión de forma directa, sino en asegurar la reversibilidad exacta sin pérdidas de información (lossless tokenization) de las secuencias resultantes.

**Métricas de costo**: Mide físicamente el rendimiento computacional de tiempo real: el tiempo en segundos empleado para el entrenamiento del submodelo de subpalabras (subword training) y para el proceso de segmentación de texto (detokenización/segmentación).

**Métricas de capacidad**: Calidad final de traducción medida de forma cuantitativa mediante la puntuación BLEU (sensible a mayúsculas) en la tarea KFTT (en las direcciones japonés→inglés e inglés→japonés).

**Resultados principales**:

1. Entrenar el modelo de subpalabras directamente a partir de texto en bruto (sin el uso de analizadores morfológicos específicos como KyTea o tokenizadores de palabras como Moses) ofrece puntuaciones BLEU comparables o incluso mejores en traducción automática (por ejemplo, en inglés→japonés se logra un BLEU de 21.62 frente al 20.86 obtenido con pre-tokenización externa).

2. SentencePiece es excepcionalmente más rápido que herramientas previas como subword-nmt cuando no se utiliza pre-tokenización (por ejemplo, en el corpus japonés, subword-nmt tarda 528.0 segundos en entrenar y 216.2 segundos en segmentar, mientras que SentencePiece tarda 217.3 segundos y tan solo 5.9 segundos, respectivamente).

3. Al unificar la normalización Unicode y la tokenización en un único binario autocontenido, el modelo es perfectamente transportable y reproducible de forma exacta en entornos de producción.

**¿Mide costo real o solamente longitud?**: Mide costo real de procesamiento en términos de tiempos físicos de CPU de Xeon de 3.5 GHz (tanto de entrenamiento del segmentador como de inferencia/segmentación de tokens). No realiza análisis de FLOPs de hardware sobre el modelo de traducción en sí.

**¿Evalúa razonamiento?**: No. Evalúa estrictamente calidad de traducción y rendimiento de ingeniería/pipeline de software.

**Fortalezas**: 

- Facilita de forma masiva el modelado multilingüe al proporcionar un framework unificado que no requiere diccionarios o reglas sintácticas hechas a mano por idioma.

- Su diseño de tokenización sin pérdidas (lossless) resuelve la pérdida clásica de información en espacios consecutivos y caracteres raros.

- El modelo es completamente autocontenido y agnóstico, lo que lo convirtió en el preprocesador predeterminado elegido para la gran mayoría de los LLMs contemporáneos (LLaMA, Albert, T5, etc.).

**Limitaciones**: La normalización de caracteres agresiva integrada (como subconjuntos de NFKC) puede ser destructiva en ciertos contextos matemáticos o técnicos si no se gestiona con cuidado (por ejemplo, perdiendo exponentes o formatos específicos).

**Relación con nuestro proyecto**: Es el motor técnico fundamental bajo el cual se ejecutan y evalúan los algoritmos de tokenización y segmentación de subpalabras en la mayoría de los estudios del proyecto (incluyendo las comparaciones sistemáticas en PathPiece, los análisis de entropía en Russian/English y los análisis de costos multilingües de Orevaoghene Ahia et al., 2023).

**Ideas o experimentos derivados**: 
- Diseñar un experimento para medir en qué medida la detokenización reversible de SentencePiece influye en la robustez de los LLMs ante entradas de código fuente o scripts que dependen críticamente de la indentación exacta y de múltiples espacios (como Python), en comparación con tokenizadores que descartan espacios de pre-tokenización.

- Evaluar si la pérdida de rendimiento que sufren las lenguas de tipologías morfológicas ricas e idiomas de baja representación se puede compensar integrando el algoritmo Unigram de SentencePiece en lugar de BPE en modelos con hiperredes dinámicas.

---
## Paper 4: [Tokenizer Choice For LLM Training: Negligible or Crucial?](https://arxiv.org/pdf/2310.08754)

**Referencia**: Mehdi Ali, Michael Fromm, Klaudia Thellmann, Richard Rutmann, Max Lübbering, Johannes Leveling, Katrin Klug, Jan Ebert, Niclas Doll, Jasper Schulze Buschhoff, Charvi Jain, Alexander Arno Weber, Lena Jurkschat, Hammam Abdelwahab, Chelsea John, Pedro Ortiz Suarez, Malte Ostendorff, Samuel Weinbach, Rafet Sifa, Stefan Kesselheim, Nicolas Flores-Herr. Tokenizer Choice For LLM Training: Negligible or Crucial? (NAACL 2024 / arXiv 2023).

**Familia**: Análisis empírico sistemático y diseño de tokenizadores para Modelos de Lenguaje autorregresivos (decoder-only).

**Problema**: El impacto del diseño y la elección del tokenizador (algoritmo, biblioteca de implementación, tamaño del vocabulario y balanceo de idiomas) en el rendimiento final de los LLMs (downstream) y en la eficiencia computacional de su preentrenamiento. El papel de los tokenizadores ha sido históricamente un "punto ciego" donde los investigadores simplemente reutilizan tokenizadores existentes (como el de GPT-2) sin analizar su repercusión real.

**Hipótesis**: La elección del tokenizador no es un mero detalle de implementación, sino un factor crucial que afecta significativamente tanto al rendimiento del modelo en tareas de lenguaje natural como a la eficiencia del entrenamiento en términos de coste computacional real. Asimismo, las métricas intrínsecas clásicas de tokenización, como la fertilidad y la paridad, no siempre son predictoras viables del rendimiento extrínseco de los modelos.

**Método**: Se realiza un estudio de ablación donde se aíslan y varían las configuraciones de tokenización manteniendo fijos la arquitectura del modelo y los datos de entrenamiento. Se consideran:

1. Dos algoritmos principales: BPE y Unigram.

2. Dos bibliotecas ampliamente utilizadas: HuggingFace (HF) y SentencePiece (SP).
    
3. Cuatro tamaños de vocabulario: 33k, 50k, 82k, 100k.
    
4. Variaciones entre configuraciones monolingües en inglés y multilingües equilibradas. Posteriormente, se realiza una evaluación intrínseca (fertilidad, paridad multilingüe y solapamiento léxico) y una evaluación extrínseca (rendimiento en tareas y cálculo de GFLOPs consumidos en entrenamiento por palabra).

**Modelos y datos**:

- Modelos: Se entrenaron 24 modelos de lenguaje autorregresivos (decoder-only) basados en la arquitectura de GPT-3 a escala de 2.6 mil millones de parámetros (2.6B), procesando un total de 52.6 mil millones de tokens (52.6B) por cada ejecución.

- Datos: Dos corpus de 70 mil millones de palabras (70B words). Uno monolingüe en inglés y otro multilingüe balanceado equitativamente entre cinco lenguas de la Unión Europea (inglés, alemán, francés, italiano y español), construidos con datos filtrados de OSCAR y RedPajama.

**Baselines**: El tokenizador preentrenado de GPT-2 (con tamaño de vocabulario de 50,257 tokens) se evalúa como baseline estándar tanto en contextos monolingües como multilingües.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** El estudio evalúa el comportamiento a nivel de tokens (vocabulario), longitud de secuencias generadas, palabras (para la métrica de fertilidad), y computación física cuantificada en GFLOPs por palabra procesada durante un paso completo de entrenamiento (capas de forward y backward).

**Métricas de compresión**:
- Fertilidad: Promedio de tokens requeridos por palabra o documento en un conjunto de validación retenido.

- Paridad: Relación simétrica de longitud del texto tokenizado entre un idioma de prueba y el inglés (usando el corpus de traducción paralela FLORES-200) para medir el "premium" de fragmentación de idiomas no ingleses.

- Solapamiento léxico: Proporción de tokens idénticos compartidos en el vocabulario entre diferentes configuraciones.

**Métricas de costo**: Coste computacional por palabra ($C_{word}$ en GFLOPs), derivado a partir del costo teórico por token de un transformador ($C_{token}$) multiplicado por la fertilidad del tokenizador en un idioma específico ($C_{word} = C_{token} \times \text{fertility}$).

**Métricas de capacidad**:Precisión general (accuracy) medida en escenarios de evaluación zero-shot a través de un espectro diverso de 23 tareas de procesamiento de lenguaje natural:

- Inferencia lógica (NLI): XNLI, MNLI, RTE, WNLI, CB.

- Preguntas y respuestas (QA): X-CSQA, XStoryCloze, PubMedQA.

- Comprensión lectora: BoolQ, LAMBADA, RACE, MRPC.

- Razonamiento de sentido común: HellaSwag, WinoGrande, ARC, XCOPA, XCODAH, WSC, COPA.

- Clasificación: PAWS-X, GNAD10, SST, WiC, PIQA.


**Resultados principales**:

1. Rendimiento monolingüe frente a multilingüe: El mejor tokenizador para inglés monolingüe resultó ser BPE-SP-33 (BPE de SentencePiece con vocabulario de 33k). En el entorno multilingüe, el mejor fue BPE-SP-100.

2. Superioridad de la biblioteca: El uso de la implementación de SentencePiece (SP) superó consistentemente a la biblioteca de tokenizadores de HuggingFace (HF) en la efectividad de las tareas de NLP, debido a sutiles diferencias en la normalización y preprocesamiento de caracteres.

3. Comportamiento según el algoritmo: Las lenguas germánicas (inglés, alemán) se benefician más de segmentaciones basadas en BPE, mientras que las romances (francés, español) muestran mejores resultados con el algoritmo Unigram.

4. Impacto en costes y longitud de secuencia: El uso de un tokenizador monolingüe en inglés para procesar texto multilingüe provoca una fragmentación excesiva (alta fertilidad), lo que impide que el modelo aprenda dependencias a largo plazo e incrementa el costo computacional del entrenamiento hasta en un 68%.

5. Ineficiencia de vocabularios gigantescos: En el inglés monolingüe, un vocabulario de 33k es suficiente; aumentar el tamaño del vocabulario añade parámetros a las capas densas de embeddings y softmax que incrementan los GFLOPs de ejecución, cancelando los hipotéticos beneficios de una fertilidad más baja. Por el contrario, en escenarios multilingües, se requiere escalar el vocabulario de manera crucial (hasta tres veces el tamaño estándar, ~100k) para balancear la fertilidad entre lenguas y no mermar el rendimiento.

6. Falta de correlación de métricas intrínsecas: No existe una correlación predictiva directa entre la fertilidad/paridad y el rendimiento extrínseco de los modelos, demostrando que la fertilidad baja es una condición necesaria pero no suficiente para el éxito de un LLM.

**¿Mide costo real o solamente longitud?**: Mide coste real teórico. A través de la estimación de GFLOPs reales en preentrenamiento por palabra procesada (combinando la fertilidad y la dimensión del modelo). Discute el impacto ambiental asociado al desperdicio computacional (huella de carbono), aunque no ofrece mediciones directas de energía de hardware en kW/h.

**¿Evalúa razonamiento?**: Sí, evalúa extensamente razonamiento utilizando benchmarks clásicos como ARC (lógica científica), HellaSwag y WinoGrande (sentido común), y XCOPA (razonamiento causal multilingüe) en formato de opción múltiple zero-shot.

**Fortalezas**:
- Se trata del primer estudio a gran escala (modelos de 2.6B entrenados sistemáticamente) que aísla de forma rigurosa los factores de tokenización y mide directamente su efecto extrínseco.

- Proporciona una justificación de costos mediante el modelado analítico de FLOPs teóricos aplicados al flujo real de entrenamiento por palabra.

- Desmitifica el supuesto de que una fertilidad baja automáticamente equivale a un mejor LLM.

**Limitaciones**:
- Las evaluaciones se limitan al entorno de transferencia zero-shot, sin examinar configuraciones in-context (few-shot).

- Debido a restricciones de computo (se consumieron más de 59,000 horas de GPU), no se optimizaron de forma fina los hiperparámetros de entrenamiento para cada tokenizador en particular.

- Se enfoca principalmente en la familia de idiomas occidentales de base latina/cirílica (EN, DE, FR, IT, ES), dejando fuera escrituras de alta fragmentación con sistemas no alfabéticos (como lenguas de la India, del Este Asiático o Semíticas).

**Relación con nuestro proyecto**:Es un estudio angular para las decisiones de diseño del proyecto. Nos demuestra de forma matemática y experimental que SentencePiece BPE de 33k es robusto para arquitecturas en inglés, pero que en escenarios multilingües (como el análisis de disparidades lingüísticas) es obligatorio expandir el vocabulario del tokenizador al menos un factor de 3x para evitar degradación en inferencia y un sobrecoste de entrenamiento de hasta el 68%.

**Ideas o experimentos derivados**:

- Ablación de SuperBPE vs BPE-SP-33: Probar si el uso de un curriculum que asocie palabras completas cruzando espacios (como hace SuperBPE) puede reducir el coste computacional por palabra ($C_{word}$) en español e inglés sin sufrir pérdidas en tareas de razonamiento comunes.

- Reducción Lossless en Multilingüe: Diseñar un experimento de reducción de vocabulario sin pérdidas (K-LVR) sobre los modelos multilingües evaluados para determinar si es viable mapear dinámicamente distribuciones de tokens de SentencePiece hacia un sub-vocabulario de menor tamaño durante la inferencia para optimizar la velocidad de decodificación.

---
## Paper 5: [Tokenization Is More Than Compression](https://aclanthology.org/2024.emnlp-main.40.pdf)

**Referencia**: Craig W. Schmidt, Varshini Reddy, Haoran Zhang, Alec Alameddine, Omri Uzan, Yuval Pinter, Chris Tanner. (2024). Tokenization Is More Than Compression. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP 2024), pages 678–702.

**Familia**: Análisis empírico y diseño sistemático de tokenizadores para modelos de lenguaje autoregresivos (decoder-only).

**Problema**: Evaluar de forma rigurosa la asunción dogmática imperante en la literatura de procesamiento del lenguaje natural (NLP) de que la efectividad de algoritmos de tokenización como Byte-Pair Encoding (BPE) radica en su capacidad de compresión. El estudio busca responder si una mayor compresión de texto (es decir, representar un documento mediante un menor número de tokens) se traduce de forma inequívoca en un mejor rendimiento del modelo en tareas de capacidad downstream.

**Hipótesis**: La hipótesis evaluada es que un menor número de tokens de corpus (menor Corpus Token Count - CTC) conduce de manera directa a un rendimiento downstream superior. El artículo refuta esta hipótesis, demostrando que la cantidad de compresión no es una explicación directa del éxito de un tokenizador.

**Método**:

- Presentan PATHPIECE, un nuevo tokenizador sin pérdidas (lossless) diseñado específicamente para aislar el factor de compresión. Dado un vocabulario y un documento, PATHPIECE encuentra la segmentación óptima que minimiza de forma absoluta el número de tokens mediante la búsqueda del camino más corto en un grafo acíclico dirigido (DAG).

- Deconstruyen la tokenización en tres fases secuenciales distintas para realizar ablaciones controladas: pre-tokenización, construcción del vocabulario e inferencia/segmentación.

- Varían sistemáticamente estas decisiones de diseño junto con los tamaños del vocabulario para observar su efecto aislado en el rendimiento downstream.

**Modelos y datos**:
- Modelos: Entrenaron 64 modelos de lenguaje con la arquitectura decoder-only MosaicML Pretrained Transformers (MPT):

    - 54 modelos de 350M parámetros.
    - 6 modelos de 1.3B parámetros.
    - 4 modelos de 2.4B parámetros.

- Datos: Entrenados sobre 200 mil millones de tokens (200B) usando el corpus The Pile (825 GB de datos en inglés). Los vocabularios de los tokenizadores se entrenaron en MiniPile (6 GB).

**Baselines**:

- Algoritmos clásicos de subpalabras: BPE, Unigram, WordPiece y SaGe (un tokenizador sensible al contexto).

- Implementaciones de HuggingFace frente a las de SentencePiece para evaluar diferencias sutiles de preprocesamiento.

- El comportamiento clásico de segmentación codiciosa (Greedy) frente al esquema de optimización exacta de PATHPIECE.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara principalmente unidades de tokens a través del conteo total del corpus (Corpus Token Count - CTC en miles de millones de tokens) y el tamaño del vocabulario. Los modelos se entrenan con un presupuesto controlado de tokens e incorporan variaciones de hiperparámetros de modelo (como la dimensión oculta y capas).

**Métricas de compresión**:
- Corpus Token Count (CTC): Cantidad agregada de tokens necesarios para codificar el corpus de evaluación516.

- Eficiencia de Rényi: Métrica que cuantifica la uniformidad en la distribución del uso de los tokens con un parámetro $\alpha = 2.5$.

**Métricas de costo**: El análisis de costo se centra principalmente en la longitud de secuencia (tokens generados), pero no computa variables de hardware específicas (como GFLOPs físicas o consumo de energía por palabra) ni costos financieros de APIs comerciales.

**Métricas de capacidad**: Exactitud promedio (en %) evaluada en 10 benchmarks de opción múltiple con prompting de 5-shot usando lm-evaluation-harness:

- Razonamiento de sentido común e inferencia: copa, piqa, wsc273 y hendrycksTests-sociology.

- Conocimiento y razonamiento científico: arc_easy, sciq y mathqa.

- Comprensión de lectura en contexto: race y qa4mre_2013.

**Resultados principales**:

1. Compresión frente a rendimiento: No existe una correlación clara entre un menor número de tokens (CTC) y una mayor exactitud14. El coeficiente de correlación de Pearson entre CTC y exactitud promedio es de apenas 0.241, lo que contradice la idea de que mayor compresión (menos tokens) mejora el rendimiento.

2. Equivalencia de algoritmos: No hay un único tokenizador que supere al resto con significancia estadística ($p > 0.05$ según la prueba de rangos con signo de Wilcoxon). El grupo de cabeza (PATHPIECEL-BPE, Unigram, BPE, WordPiece y SaGe) funciona de manera muy competitiva e intercambiable.

3. El rol crítico de la pre-tokenización: La pre-tokenización (segmentar por espacios o dígitos) es fundamental. Cuando se elimina la pre-tokenización por completo para dar libertad absoluta a PATHPIECE de minimizar el CTC (lo cual maximiza la compresión), el rendimiento downstream cae catastróficamente (ej. variante 18).

4. Tamaño del vocabulario: El tamaño del vocabulario (dentro del rango de 32k a 49k) tiene un impacto casi nulo en la exactitud final del modelo.

5. Inicialización: Para los algoritmos de poda de vocabulario de arriba hacia abajo (top-down como SaGe o PATHPIECE), inicializar el vocabulario con BPE funciona significativamente mejor que con n-gramas planos.

**¿Mide costo real o solamente longitud?**: Mide únicamente longitud de secuencia en tokens (CTC) y su impacto directo en benchmarks de exactitud, sin realizar mediciones de GFLOPs de GPU reales ni costos monetarios de infraestructura.

**¿Evalúa razonamiento?**: Sí, evalúa exhaustivamente el razonamiento a través de benchmarks de lógica científica (arc_easy, sciq), razonamiento matemático (mathqa) y sentido común (copa, piqa, wsc273).

**Fortalezas**:

- Deconstruye de manera metodológica y rigurosa la tokenización en tres fases bien definidas (pre-tokenización, construcción y segmentación) para aislar variables de confusión.

- El tamaño del estudio empírico es masivo: entrenar y evaluar 64 modelos de hasta 2.4B parámetros sobre 200B de tokens otorga una alta fiabilidad estadística y reproducibilidad a las conclusiones.

- El algoritmo exacto de PATHPIECE actúa como el control experimental perfecto ("laboratorio") para llevar la compresión al límite teórico.

**Limitaciones**:

- El estudio está completamente restringido al inglés. Las asunciones sobre pre-tokenización (como romper por espacios con FirstSpace) no se aplican en lenguas que no usan espacios delimitadores (chino o japonés).

- Se evalúa únicamente con tareas de opción múltiple, dejando fuera el análisis del impacto de la segmentación en tareas de generación de texto libre, resumen o traducción.

**Relación con nuestro proyecto**: Nos proporciona la evidencia científica definitiva para no obsesionarnos únicamente con la "compresión pura" (reducir tokens) en detrimento de la estructura lingüística. Nos enseña que la pre-tokenización es una restricción cognitiva vital: romper la estructura de las palabras para optimizar el CTC degrada severamente el razonamiento y la capacidad de los modelos de lenguaje.

**Ideas o experimentos derivados**:

- Evaluación de SuperBPE frente a pre-tokenización clásica: Investigar si el algoritmo de curriculum dinámico de SuperBPE (que primero aprende subpalabras con pre-tokenización y luego superpalabras sin ella) es capaz de evadir el daño cognitivo documentado por Schmidt et al. cuando se elimina la pre-tokenización desde el inicio.

- Ablación de Pre-tokenización en Código Fuente: Dado que el código depende críticamente de espaciados fijos y símbolos semánticos estructurados (como tabulaciones y puntos), evaluar si el uso de PATHPIECE sin pre-tokenización (que cruza espacios) destruye por completo el rendimiento en benchmarks de compilación y generación de código (HumanEval/MBPP) en comparación con tokenizadores especializados.

---
## Paper 6: [Getting the most out of your tokenizer for pre-training and domain adaptation](https://arxiv.org/pdf/2402.01035)

**Referencia**: Gautier Dagan, Gabriel Synnaeve, Baptiste Rozière. (2024). Getting the most out of your tokenizer for pre-training and domain adaptation. In Proceedings of the 41st International Conference on Machine Learning (ICML 2024).

**Familia**: Análisis empírico, especialización de vocabulario y adaptación de dominio de algoritmos de segmentación por subpalabras (Byte-Pair Encoding - BPE).

**Problema**: El diseño y la optimización de los tokenizadores es un componente críticamente descuidado e ignorado en el entrenamiento de LLMs modernos, donde los desarrolladores suelen reutilizar pasivamente un único tokenizador preexistente (como el de Llama) para todas sus tareas. Esta práctica obliga a aplicar tokenizadores subóptimos cuando un modelo base se adapta a un dominio especializado (como el código de programación), limitando severamente la velocidad de inferencia, la longitud efectiva del contexto y la eficiencia en el uso de memoria.

**Hipótesis**:

1. Los factores clave de diseño del tokenizador (el dominio de los datos de entrenamiento, la expresión regular de pre-tokenización y el tamaño del vocabulario) tienen un impacto significativo y cuantificable en la latencia de inferencia, el tamaño del contexto efectivo, el uso de memoria y el rendimiento final del LLM.

2. Es posible reemplazar o especializar completamente el tokenizador de un LLM base preentrenado durante la fase de fine-tuning si se entrena sobre un volumen suficiente de datos (más de 50 mil millones de tokens).

**Método**:

- Estudian de manera sistemática los tres ejes de compresión: datos de entrenamiento (variando la mezcla de código y texto), pre-tokenización por expresiones regulares (comparando GPT-2, GPT-4, Llama, una variante simplificada llamada Punct y un enfoque sin restricciones llamado Identity), y tamaño del vocabulario (de 32k a 256k).

- Desarrollan fórmulas matemáticas para deducir el tamaño óptimo de vocabulario en función de los costos de hardware (latencia de GPU por paso de decodificación frente al consumo de memoria de la caché de atención/KV cache).

- Implementan el método de Transferencia Rápida de Vocabulario (FVT) y de extensión por fusión de tokenizadores (Merged) para adaptar modelos existentes a un nuevo vocabulario.

**Modelos y datos**:

- Modelos: Entrenaron y adaptaron modelos decoder-only de 1.5B parámetros (un modelo general llamado NL 1.5B entrenado en 2T tokens y un modelo especializado llamado Code 1.5B entrenado en 500B de tokens adicionales de código), junto con experimentos de validación a escala con Llama 2 de 7B parámetros entrenados con 500B de tokens de código adicionales.

- Datos: Tokenizadores entrenados en CCnet, Wikipedia y The Stack (70% código y 30% inglés). Evaluados en benchmarks de generación de código: HumanEval y MBPP.

**Baselines**:

- Modelos que mantienen el tokenizador estático de Llama (32k de vocabulario), que actúa como la aproximación convencional (como en Code Llama 7B).

- Tokenizadores in-domain de modelos populares de código: GPT-2, DeepSeek Coder, CodeGen, CodeT5, SantaCoder, StarCoder, Replit Code e InCoder.

- El tokenizador sin pre-tokenización (Identity) que representa la compresión extrema teórica.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara el rendimiento utilizando tokens (a través de la longitud de secuencia normalizada o NSL con respecto a Llama), la tasa de bytes por token, y evalúa a los modelos bajo dos esquemas estrictos: equivalencia de cómputo en tokens (Token-Equivalent, fijado en 500B tokens) y equivalencia de datos en caracteres (Word-Equivalent, controlando la cantidad de texto leído). Asimismo, analiza analíticamente el costo físico en embeddings y FLOPs de inferencia.

**Métricas de compresión**:
- Normalized Sequence Length (NSL): Proporción entre el total de tokens generados por el tokenizador evaluado frente al tokenizador de Llama para un mismo documento.

- Bytes por token (BPT): Cantidad de bytes Unicode UTF-8 procesados por cada token individual.

- Entropía de Rényi (con $\alpha = 2.5$): Métrica utilizada para calificar la uniformidad en la distribución del uso de los tokens en el corpus.

**Métricas de costo**:

- Inference Time (Tiempo de inferencia): Latencia física medida en GPU por paso de decodificación en función del tamaño de vocabulario y modelada mediante regresiones lineales.

- KV Cache Memory (Memoria de caché KV): Cuantificación del impacto del vocabulario y su compresión (NSL) en el consumo de memoria física de la caché de atención en función de la longitud de secuencia, número de capas, dimensiones ocultas y tamaño de lote (batch size).

**Métricas de capacidad**: Desempeño en generación de código medido a través del porcentaje de éxito de ejecución funcional: Pass@1, Pass@100 y Compile@1 en los benchmarks de Python HumanEval y MBPP.

**Resultados principales**:

1. La pre-tokenización es una restricción vital: Aunque prescindir de ella (tokenizador Identity) optimiza la compresión de código en un 31% extra en comparación con Llama, esto provoca una caída estrepitosa del desempeño en HumanEval (Pass@1 cae a menos del 1% si no se usa token healing).

2. Efectividad en el cambio de tokenizador: Si se entrena un LLM preentrenado con más de 50 mil millones de tokens (50B) de fine-tuning, el modelo es capaz de reajustar sus representaciones y recuperar por completo el rendimiento en tareas complejas downstream, superando al modelo que retiene el tokenizador original.

3. El tamaño del vocabulario no degrada la capacidad: No se encontró correlación significativa entre un mayor vocabulario (hasta 256k) y pérdidas de exactitud en código, rechazando el mito de que los vocabularios grandes dañan el rendimiento por dispersión de datos.

4. Beneficios de FVT: El uso del método Fast Vocabulary Transfer (FVT) acelera sustancialmente la convergencia y alineación semántica en comparación con una inicialización aleatoria de embeddings (No-FVT).

5. Recomendación de diseño: Los autores aconsejan el uso de la expresión regular de pre-tokenización de GPT-4, dado que equilibra de manera óptima una alta compresión (un 5% superior a la regla Punct) sin introducir costos de degradación cognitiva.

**¿Mide costo real o solamente longitud?**: Mide costo real físico. No se limita al conteo analítico de tokens; mide latencias reales de ejecución en GPU en segundos y modela matemáticamente el uso de memoria RAM de hardware para el almacenamiento de la caché KV y embeddings en entornos reales de inferencia.

**¿Evalúa razonamiento?**: Sí, evalúa el razonamiento de programación a nivel lógico, sintáctico y semántico mediante la capacidad de resolver problemas de programación y pasar pruebas unitarias complejas en HumanEval y MBPP.

**Fortalezas**: 

- Proporciona un estudio empírico riguroso a una escala de cómputo realista y representativa de los LLMs modernos (modelos de 1.5B y 7B parámetros entrenados en cientos de miles de millones de tokens).

- Ofrece herramientas analíticas y de optimización matemática de gran valor práctico para el diseño de infraestructura de LLMs en producción.

- Cuestiona con éxito las prácticas de diseño conformistas de reutilización pasiva de vocabularios.

**Limitaciones**:

- El análisis extrínseco downstream se limita exclusivamente al dominio de código de programación en inglés, omitiendo comprobar si los tokenizadores especializados merman las capacidades lingüísticas generales en textos conversacionales convencionales o multilenguaje.

- Por razones de costo (más de 59,000 horas de GPU consumidas), no se optimizaron de forma fina los hiperparámetros de entrenamiento de manera independiente para cada variante de tokenización.

**Relación con nuestro proyecto**: Nos otorga el fundamento de ingeniería definitivo para justificar la especialización o alteración de tokenizadores en preentrenamientos continuos o fine-tunings de dominio. Demuestra que no tenemos por qué vernos limitados por el tokenizador de un modelo base (como Llama 2 o Mistral) si contamos con al menos 50B de tokens para fine-tunear, abriendo la puerta a usar inicializadores avanzados (FVT) para optimizar la velocidad de inferencia del LLM adaptado.

**Ideas o experimentos derivados**:

- Curriculum de SuperBPE en Código: Medir si aplicar el algoritmo de superpalabras SuperBPE (que supera la frontera de espacios) en código de programación logra una compresión superior a la regex de GPT-4, evaluando si el modelo adaptado mejora su Pass@1 en HumanEval gracias a que retiene sintaxis más semánticas.

- FVT Multilingüe en Dominios Técnicos: Experimentar con la transferencia de vocabulario (FVT) desde un LLM en inglés hacia un tokenizador adaptado a un dominio médico o legal en español, analizando el volumen mínimo de tokens necesarios para estabilizar la exactitud downstream en comparación con preentrenamientos tradicionales.

---
## Paper 7: [Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies](https://arxiv.org/pdf/2407.13623)

**Referencia**: Chaofan Tao, Qian Liu, Longxu Dou, Niklas Muennighoff, Zhongwei Wan, Ping Luo, Min Lin, Ngai Wong. (2024). Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies. In Proceedings of the 38th Conference on Neural Information Processing Systems (NeurIPS 2024).

**Familia**: Estudios empíricos de Scaling Laws (Leyes de Escala) para Modelos de Lenguaje (LLMs) enfocados en la optimización del tamaño del vocabulario.

**Problema**: La exclusión del tamaño del vocabulario ($V$) en el diseño de las leyes de escala tradicionales de LLMs (como las de Kaplan o Chinchilla, que solo contemplan parámetros no relacionados con el vocabulario e ignoran el impacto de los embeddings). Esta falta de sistematización ha conducido a una enorme disparidad empírica en el tamaño de vocabulario de LLMs públicos de escalas similares (por ejemplo, Llama 2-7B usa un vocabulario de 32K, mientras que Gemma-7B utiliza uno de 256K). Se desconoce cómo determinar el tamaño óptimo de vocabulario para maximizar la capacidad del modelo bajo un presupuesto de cómputo específico.

**Hipótesis**:

1. El tamaño óptimo del vocabulario ($V$) no es estático, sino que depende estrictamente del presupuesto de cómputo (FLOPs); modelos más grandes entrenados con más recursos merecen y requieren vocabulario sustancialmente más amplios.

2. La relación de escala entre los parámetros fuera de vocabulario ($N_{nv}$) y los parámetros óptimos del vocabulario ($N_v^{opt}$) sigue una ley de potencia de la forma $N_v^{opt} \propto (N_{nv})^\gamma$, donde el exponente de escala $\gamma$ es menor que 1 ($\gamma \approx 0.83$), lo que implica que el vocabulario debe crecer más lentamente que la profundidad/ancho de las capas ocultas del Transformer.

**Método**: Proponen y contrastan tres aproximaciones metodológicas para predecir el tamaño de vocabulario óptimo computacionalmente:

- Approach 1 (IsoFLOPs): Entrenan empíricamente múltiples familias de modelos de distintos tamaños (desde 33M hasta 1.13B de parámetros ocultos) variando sistemáticamente su vocabulario (de 4K a 96K) para trazar curvas IsoFLOPs y ajustar leyes de potencia sobre los puntos óptimos que minimizan la pérdida normalizada.

- Approach 2 (Estimación basada en derivadas): Un método analítico y rápido basado en calcular la derivada de la función de coste de FLOPs con respecto a $V$ para hallar el punto extremo donde la derivada es igual a cero ($\frac{\partial C}{\partial V} = 0$).

- Approach 3 (Ajuste paramétrico de pérdida): Formulan una versión modificada de la ley de Chinchilla que incorpora el vocabulario y ajustan los parámetros de la función sobre los datos experimentales para predecir la pérdida en función de $N_{nv}$, los parámetros de vocabulario ($N_v$) y los caracteres de entrenamiento ($H$) de manera conjunta.

**Modelos y datos**:

- Modelos: Entrenaron desde cero múltiples series de modelos autoregresivos basados en la arquitectura Llama (desde 33M, 85M, 151M, 302M, 631M hasta 1.13B de parámetros $N_{nv}$ para el ajuste de las leyes de escala). Para la validación empírica a escala real de sus leyes, entrenaron modelos de 3 mil millones de parámetros (3B).

- Datos: Muestreados uniformemente del corpus SlimPajama. Miden el volumen de datos en caracteres de entrenamiento ($H$) en lugar de tokens ($D$) para asegurar que las mediciones de volumen de datos sean totalmente independientes del tokenizador utilizado4. Para validar el modelo de 3B, se procesaron más de 500 mil millones de caracteres ($H \approx 509\text{B}$ a $517\text{B}$).

**Baselines**: El baseline de comparación directa fue un modelo de tamaño equivalente (3B) que utiliza el tamaño de vocabulario estándar y más popular en la industria, que es de V = 32K.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Se evalúa la cantidad de datos en caracteres ($H$), los parámetros del modelo segregados en parámetros fuera de vocabulario ($N_{nv}$) y parámetros de vocabulario ($N_v = V \cdot d$), bajo un presupuesto estricto de FLOPs de cómputo físico121.

**Métricas de compresión**:

Tokens por carácter (f(V)): Relación de compresión estimada analíticamente a través de una función cuadrática de la representación logarítmica de $V$: $f(V) = a \log^2(V) + b \log(V) + c$ (con $a = 0.0064, b = -0.1581, c = 1.2047$ para BPE).

**Métricas de costo**: Coste computacional modelado teóricamente en FLOPs (C) mediante la ecuación adaptada: $C \approx 6(N_{nv} + V \cdot d) \cdot H \cdot f(V)$.

**Métricas de capacidad**:

- $\mathcal{L}_u$ (Unigram-normalized loss): Pérdida unigram-normalizada que elimina el sesgo del tamaño de vocabulario de la función de pérdida por entropía cruzada estándar (un vocabulario grande tiene por definición más elecciones posibles y produce pérdidas más altas, por lo que Lu es necesaria para una comparación justa).

- Bits Per Character (BPC): Métrica tradicional de compresión que correlaciona fuertemente con Lu.

- Rendimiento extrínseco zero-shot en 7 benchmarks downstream de opción múltiple: ARC-Challenge (ARC-C), ARC-Easy (ARC-E), HellaSwag, OpenBookQA (OBQA), WinoGrande (WG), PIQA y BoolQ.

**Resultados principales**:

1. Leyes de potencia validadas: Los tres enfoques convergen en que la relación óptima de los parámetros de vocabulario respecto a los ocultos sigue una ley de potencia $N_v^{opt} \propto (N_{nv})^\gamma$, donde $\gamma \approx 0.83$ a $0.86$, lo que corrobora matemáticamente que el vocabulario debe crecer de manera más lenta que las dimensiones de procesamiento del Transformer.

2. Subestimación generalizada de la industria: Prácticamente todos los LLMs comerciales modernos utilizan vocabularios extremadamente pequeños y subóptimos en relación con sus parámetros ocultos. Por ejemplo, se predice que el tamaño óptimo de vocabulario para Llama2-70B debió haber sido de al menos 216K (7 veces más grande que sus 32K reales).

3. Validación empírica robusta (3B): Los modelos de 3B entrenados con el vocabulario óptimo sugerido ($V_{opt}$) superaron consistentemente a los modelos con $V = 32K$ bajo el mismo presupuesto estricto de FLOPs en todos los escenarios prácticos:

- Compute-optimal (Datos y tamaño equilibrados): $V_{opt} = 35K$ supera a 32K (promedio downstream de 48.5% frente a 47.9%).

- Subentrenamiento / Undertraining (Pocos datos disponibles): $V_{opt} = 24K$ supera a 32K (43.9% frente a 43.2%).

- Sobreentrenamiento / Overtraining (Datos masivos): $V_{opt} = 43K$ supera a 32K (51.6% frente a 50.3%). En este caso, aumentar el vocabulario de 32K a 43K elevó el rendimiento en ARC-Challenge de 29.1% a 32.0%.

4. Desplazamiento del óptimo según la disponibilidad de datos: Cuando los datos de entrenamiento son escasos, el tamaño de vocabulario óptimo se reduce drásticamente para evitar el sobreajuste (overfitting) en la representación de tokens infrecuentes; cuando los datos son masivos, el tamaño óptimo de vocabulario se expande considerablemente.

**¿Mide costo real o solamente longitud?**: Mide coste real teórico. No se limita únicamente a cuantificar la longitud de las secuencias en tokens; computa el costo real medido en FLOPs teóricos de entrenamiento (incorporando capas densas y proyecciones de atención) combinando la fertilidad real de compresión del tokenizador. Adicionalmente, analiza el impacto de la dimensión del vocabulario en la velocidad física de decodificación autoregresiva en la inferencia de hardware real.

**¿Evalúa razonamiento?**: Sí, evalúa razonamiento de sentido común, físico y científico a nivel lógico mediante las tareas downstream zero-shot ARC-Challenge, HellaSwag, WinoGrande y PIQA.

**Fortalezas**:
- Resuelve con éxito el obstáculo teórico de comparar el rendimiento de modelos que utilizan distintos tamaños de vocabulario mediante la introducción y justificación formal de la pérdida unigram-normalizada.

- Desarrolla tres marcos metodológicos independientes de optimización matemática que convergen de manera consistente en leyes de escala coherentes.

- El enfoque paramétrico (Approach 3) ofrece una enorme utilidad práctica para la industria al desligarse del supuesto idealista de que el modelo y los datos se escalan equitativamente, permitiendo predecir configuraciones óptimas en escenarios reales de sobreentrenamiento (como Llama 3).

**Limitaciones**:

- Las simulaciones y entrenamientos experimentales están restringidos exclusivamente al inglés ( SlimPajama), por lo que no es evidente si los coeficientes de escala calculados se mantienen inalterados en lenguas con estructuras morfológicas complejas o sistemas de escritura sin espacios (como el chino).

- Por motivos de recursos computacionales, los ajustes empíricos de vocabulario de los modelos más pequeños se limitaron a un rango de 4K a 96K, confiando en las ecuaciones paramétricas para realizar las extrapolaciones de predicciones de escalas muy superiores.

- La degradación física en embeddings (clustering de vectores de palabras infrecuentes en el espacio semántico bajo vocabularios grandes) se discute de forma cualitativa con SVD pero no se mitiga algorítmicamente en el estudio.

**Relación con nuestro proyecto**: Se trata de un artículo metodológico clave para las decisiones de arquitectura de nuestro proyecto. Nos enseña de manera matemática que si adaptamos modelos a nuevos dominios técnicos o multilingües (donde la cantidad de tokens efectivos escalará masivamente), no debemos conformarnos con mantener estático el tamaño del vocabulario de un tokenizador base (por ejemplo, los 32K de Llama 2 o Mistral). Nos brinda la fundamentación para justificar expansiones de vocabulario significativas para optimizar los FLOPs de cómputo.

**Ideas o experimentos derivados**: 

- Leyes de escala multilingües: Extender la función $f(V)$ de relación de tokens-caracteres incorporando múltiples familias de idiomas para modelar cómo el coeficiente $\gamma$ del crecimiento del vocabulario se ve afectado por la competencia de representación entre lenguas de diferentes tipologías.

- Interacción entre SuperBPE y la escala de vocabulario: Investigar si aplicar el algoritmo de superpalabras SuperBPE (que supera la restricción de espacios y permite alta compresión de texto) permite mantener vocabularios óptimos de menor tamaño en comparación con SentencePiece tradicional sin sufrir de la degradación semántica o el agrupamiento excesivo de embeddings que documenta este estudio.

---
## Paper 8: [How Much is Enough? The Diminishing Returns of Tokenization Training Data](https://arxiv.org/pdf/2502.20273)

**Referencia**: Varshini Reddy, Craig W. Schmidt, Yuval Pinter, Chris Tanner. (2025). How Much is Enough? The Diminishing Returns of Tokenization Training Data. In Proceedings of the 42nd International Conference on Machine Learning (ICML 2025).

**Familia**: Análisis empírico del impacto del volumen de datos de preentrenamiento en algoritmos de tokenización y segmentación de texto.

**Problema**: El impacto del tamaño del corpus de entrenamiento en la calidad y consistencia del vocabulario final de un tokenizador ha sido históricamente un hiperparámetro ignorado. Los desarrolladores suelen asumir que entrenar tokenizadores con volúmenes masivos de datos es siempre preferible o, por el contrario, reutilizan tokenizadores preexistentes sin cuestionar la cantidad de cómputo y memoria que requiere procesar colecciones masivas para este propósito.

**Hipótesis**: Existe un punto de saturación y rendimientos decrecientes (diminishing returns) en la calidad y las propiedades del vocabulario del tokenizador a medida que se escala el volumen de datos de entrenamiento. Añadir más datos más allá de este límite proporciona mejoras insignificantes en las métricas de tokenización intrínseca debido a los límites impuestos por las heurísticas de pre-tokenización tradicionales.

**Método**:

- Entrenan tokenizadores utilizando los tres algoritmos principales: BPE, UnigramLM y WordPiece.

- Varían de manera augmentativa el tamaño del corpus de entrenamiento de inglés desde 1 GB hasta 900 GB (en incrementos finos de 1, 5, 15 GB y luego en pasos de 30 GB).

- Evalúan cuatro tamaños de vocabulario comunes monolingües: 40,960, 64,000, 128,000 y 256,000.

- Miden de forma intrínseca las propiedades resultantes sobre un conjunto de validación retenido de 150 GB utilizando métricas de alineación morfológica, puntuaciones cognitivas y eficiencia de entropía de Rényi.

- Analizan la estabilidad cruzada de los vocabularios en múltiples dominios específicos (biología, código, finanzas, historia, legal, matemáticas, conversación) mediante índices de Jaccard tradicionales y ponderados.

- Validan la generalización de las conclusiones en ruso como caso de estudio de una lengua morfológicamente rica, entrenando configuraciones de BPE de 30 GB a 600 GB.

**Modelos y datos**:

- Modelos: El estudio no entrena LLMs propiamente (lo declaran como limitación, confiando en evaluaciones de métricas intrínsecas de tokenización validadas previamente como proxy). Sin embargo, se entrenan un total de 396 configuraciones de vocabularios de tokenizadores para inglés (3 algoritmos $\times$ 4 tamaños de vocabulario $\times$ 33 tamaños de corpus) más las configuraciones adicionales para ruso.

- Datos de inglés: Corpus agregado de 900 GB proveniente de versiones de-duplicadas de The Pile y RedPajama5. Se retiene un conjunto de 150 GB para validación intrínseca.

- Datos de ruso: Datos extraídos del corpus OSCAR de-duplicado en subconjuntos progresivos de hasta 600 GB.

- Datos de dominios específicos: Subconjuntos de evaluación datados en 2024 de biología (PubMed), código (LeetCode), finanzas (SEC), historia (Oxford Academic), legal (opiniones de la Corte Suprema de EE. UU.), matemáticas (arXiv) y conversación general.

**Baselines**: Los baselines de comparación de estabilidad son los tokenizadores de referencia entrenados con el corpus de escala completa para cada algoritmo respectivo (900 GB para inglés y 600 GB para ruso).

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** El estudio compara unidades de gigabytes (GB) de datos de entrada para entrenamiento del tokenizador, caracteres de los corpora de evaluación, y el solapamiento y la coincidencia de tokens de vocabulario.

**Métricas de compresión**:

- Proporción de vocabulario común: Fracción del vocabulario que un tokenizador comparte con el tokenizador de referencia de escala completa.

- Índice de Jaccard (WTD y estándar): Mide el solapamiento léxico de los tokens empleados al codificar un corpus multidominio entre el modelo entrenado y el de referencia.

- Proporción de pre-tokens en vocabulario: Fracción de los bloques resultantes del pre-tokenizador que se representan de forma directa como un token atómico individual.

**Métricas de costo**: No se calculan FLOPs físicas de preentrenamiento ni latencias de inferencia de LLM. En su lugar, el costo analizado reside de forma cualitativa en el gasto computacional de preprocesamiento, memoria de CPU y tiempo de ejecución requeridos para ingerir y tabular frecuencias de texto de magnitudes de terabytes durante el entrenamiento de tokenizadores.

**Métricas de capacidad**: Evalúa las propiedades que correlacionan con la viabilidad del tokenizador en tareas downstream mediante métricas intrínsecas:

- Morphological alignment: Grado de concordancia entre los límites de los tokens resultantes y la segmentación morfológica de referencia (morfemas de estándar de oro).

- Cognitive score: Correlación con la capacidad humana de procesamiento léxico en tareas de decisión psicológica.

- Rényi efficiency (con $\alpha = 2.5$): Uniformidad de la distribución del vocabulario del tokenizador sobre texto real para evitar sesgos extremos de uso.

**Resultados principales**:

1. Existencia del punto de saturación: El estudio demuestra empíricamente la existencia de rendimientos decrecientes claros en el escalamiento de datos para tokenizadores. En inglés, el rendimiento morfológico, cognitivo y de Rényi se estabiliza por completo en torno a los 150 GB.

2. Generalización a lenguas morfológicamente ricas: En ruso, el punto de saturación ocurre un poco más tarde, requiriendo aproximadamente un 33% más de datos (estabilizándose alrededor de los 200 GB). Esto se debe a la gran riqueza inflectiva y derivativa del ruso, lo que requiere que el tokenizador observe más variaciones léxicas para consolidar regularidades morfológicas y estabilizar la eficiencia de entropía.

3. El cuello de botella de la pre-tokenización: Se atribuye esta saturación a la fase de pre-tokenización (como la expresión regular de GPT-4). Al forzar la ruptura del texto en palabras antes de entrenar las subpalabras, el tokenizador rápidamente aprende los pre-tokens de alta frecuencia con pocos datos (ej. con 15-30 GB). Los cientos de gigabytes adicionales solo añaden tokens extremadamente raros y de baja frecuencia (de acuerdo con la ley de Zipf) que apenas se utilizan en el texto real (el 80% de un documento se codifica usando solo el 20% del vocabulario).

4. Diferencia entre algoritmos: Los algoritmos BPE y UnigramLM convergen de manera mucho más rápida y estable hacia el tokenizador de referencia que WordPiece. WordPiece exhibe una fuerte sensibilidad al ruido de baja frecuencia en grandes volúmenes de datos debido a las fluctuaciones en sus criterios de puntuación de fusiones pairwise, mostrando curvas de solapamiento de vocabulario mucho más graduales.

**¿Mide costo real o solamente longitud?**: Mide únicamente longitud y volumen en términos de Gigabytes (GB) de corpora de datos de entrenamiento del tokenizador y sus impactos en el vocabulario, sin calcular FLOPs de GPU reales ni costos financieros en in-context learning.

**¿Evalúa razonamiento?**: No, la evaluación está restringida al análisis intrínseco y la estabilidad léxica/morfológica de los vocabularios en corpora multidominio.

**Fortalezas**:

- Cuestiona con rigor científico un dogma metodológico de la industria (que los tokenizadores requieren terabytes de texto de entrenamiento) demostrando que conjuntos de 150 GB son suficientes.

- Ofrece una explicación teórica elegante de la saturación del vocabulario al combinar la ley de Zipf con el papel restrictivo que juegan las expresiones regulares de pre-tokenización.

- Aporta un análisis de generalización valioso al contrastar el inglés con un idioma morfológicamente complejo como el ruso.

**Limitaciones**:

- La principal limitación radica en no evaluar la hipótesis extrínsecamente, es decir, preentrenando LLMs reales con los diferentes tokenizadores para confirmar si las variaciones de vocabulario por debajo del umbral de saturación realmente impactan el rendimiento downstream.

- No abarca familias de lenguas no alfabéticas o con escrituras continuas sin espacios (como el chino o japonés) donde el impacto de la pre-tokenización puede ser diferente.

**Relación con nuestro proyecto**: Es un artículo de inmensa utilidad pragmática para la ingeniería de nuestro proyecto. Nos demuestra que si necesitamos adaptar, refinar o reconstruir un tokenizador especializado para optimizar compresión en dominios técnicos o multilingües, no necesitamos gastar cómputo en procesar bases de datos masivas de terabytes. Filtrar y de-duplicar un corpus representativo de 150 GB a 200 GB es matemáticamente suficiente para obtener un vocabulario óptimo y robusto, reduciendo radicalmente los requerimientos de memoria y CPU.

**Ideas o experimentos derivados**: 

- Requerimientos de datos en SuperBPE: Evaluar si algoritmos como SuperBPE (que rompen la restricción de espacios y aprenden superpalabras) tienen el mismo punto de saturación (150 GB) o si, al evadir la barrera de pre-tokenización tradicional, pueden beneficiarse de conjuntos de datos más grandes para capturar colocaciones y multiword expressions más complejas a gran escala.

- Ablación Downstream: Entrenar modelos decoder-only ligeros (de ~150M de parámetros) empleando tokenizadores entrenados en 15 GB, 150 GB y 900 GB de datos para comprobar si la saturación intrínseca documentada a los 150 GB se traduce de forma idéntica en una meseta de la exactitud final en tareas de razonamiento lógico y generación downstream.

---
## Paper 9: [ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models](https://arxiv.org/pdf/2105.13626)

**Referencia**: Linting Xue, Aditya Barua, Noah Constant, Rami Al-Rfou, Sharan Narang, Mihir Kale, Adam Roberts, Colin Raffel. (2022). ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models. Publicado en Transactions of the Association for Computational Linguistics (TACL).

**Familia**: Modelos de lenguaje generativos autorregresivos (Encoder-Decoder) libres de tokenizadores (token-free / vocabulary-free) basados en secuencias de bytes Unicode.

**Problema**: Los tokenizadores de subpalabras dominantes (BPE, WordPiece, SentencePiece) imponen un vocabulario estático y un pipeline de preprocesamiento heurístico complejo e imperfecto. Esto introduce múltiples deficiencias:

- Fragilidad ante el ruido: Errores ortográficos, de puntuación, cambios de capitalización y typos alteran por completo las representaciones del tokenizador y degradan la capacidad del modelo.

- Deuda técnica e inequidad: Los tokenizadores complican la adaptación a nuevos idiomas o caracteres no incluidos en el preentrenamiento (palabras fuera de vocabulario u OOV).

- Ineficiencia de parámetros: En modelos multilingües, una gran proporción de los parámetros totales se destina de forma pasiva a almacenar una matriz de embeddings de vocabulario escasamente utilizada.

**Hipótesis**: Una arquitectura Transformer estándar puede adaptarse con cambios mínimos para procesar directamente secuencias de bytes crudos. Al eliminar el vocabulario fijo y reasignar los parámetros de los embeddings hacia capas densas del Transformer, se puede mejorar sustancialmente la robustez al ruido y la eficiencia de aprendizaje, logrando un rendimiento altamente competitivo frente a modelos basados en tokens con compensaciones computacionales aceptables.

**Método**:

- Procesamiento directo de bytes: Se elimina por completo el tokenizador SentencePiece y se alimenta texto codificado en bytes UTF-8 directamente al modelo. El vocabulario consta de solo 256 posibles valores de byte más 3 IDs reservados para tokens especiales (padding, EOS y UNK por convención).

- Preentrenamiento adaptado: Modifican el objetivo de "corrupción de tramos" (span corruption). Debido a la longitud de los bytes, en lugar de enmascarar tramos de 3 tokens promedio (como mT5), ByT5 enmascara tramos promedio más largos de 20 bytes.

- Encoder-Decoder asimétrico: Decoplan la profundidad de las capas; ByT5 funciona óptimamente con un encoder tres veces más profundo que su decoder (ratio de capas 3:1). Esto permite que el encoder asuma la carga de modelar un "léxico suave" mapeando de ortografía a semántica sin embeddings de palabras, mientras que el decoder ligero reduce la latencia autoregresiva por byte.

**Modelos y datos**:

- Modelos: Lanzados en cinco tamaños equiparables a la escala de T5/mT5: Small (300M), Base (582M), Large (1.23B), XL (3.74B) y XXL (12.9B). Para equiparar los parámetros con mT5, se ampliaron las dimensiones internas ($d_{model}$, $d_{ff}$ y capas) para absorber la capacidad liberada por la matriz de vocabulario.

- Datos: Preentrenados en el corpus multilingüe mC4 (más de 100 idiomas) por 1 millón de pasos. Debido a que una secuencia de 1024 bytes es ~4 veces más corta en contenido textual que 1024 tokens de subpalabras (promedio global de 4.1 bytes por token de mT5), ByT5 se preentrenó efectivamente con 4 veces menos texto que su contraparte basada en tokens.

- Evaluación: Evaluado en GLUE/SuperGLUE, tareas generativas en inglés (GEM-XSum, TweetQA, DROP), XTREME multilingüe, tareas a nivel de palabra (transliteración en Dakshina, G2P y flexión morfológica en SIGMORPHON 2020), y robustez ante ruido sintético (Drop, Repetitions, Antspeak, Uppercase, Random Case).

**Baselines**:

- mT5 (Multilingual T5) en sus cinco tamaños equivalentes con un vocabulario SentencePiece de 250k tokens.

- Modelos especializados de la literatura para tareas de transliteración y G2P (como Yu et al., 2020 o Roark et al., 2020).

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara de forma directa bytes (UTF-8) contra tokens (subpalabras). Mide el coste computacional tanto analíticamente en operaciones de multiplicación de matrices (einsum FLOPs) como empíricamente en FLOPs de preentrenamiento y ejemplos procesados por segundo en inferencia.

**Métricas de compresión**: Mide la compresión de SentencePiece como el ratio promedio de bytes por token por idioma en mC4 (rango de 2.5 en maltés a 9.0 en jemer; promedio de 4.1 bytes por token). ByT5 no comprime a nivel de datos (1 byte = 1 unidad de entrada).

**Métricas de costo**:

- FLOPs de paso forward: Operaciones einsum totales estimadas por el framework de T5.

- Velocidad física de entrenamiento: Secuencias por segundo procesadas en una TPUv3-64.

- Velocidad de inferencia: Ejemplos por segundo procesados en pruebas de test de hardware (TPUv3-32 y TPUv3-128).

- Eficiencia de fine-tuning: Número de pasos de entrenamiento requeridos para alcanzar la convergencia óptima en validación.

**Métricas de capacidad**:

- Exactitud (% Accuracy) en tareas de clasificación (GLUE, SuperGLUE, XNLI, PAWS-X, WikiAnn NER).

- F1 y Exact Match (EM) en lectura comprensiva y extracción de QA (DROP, TyDiQA-GoldP, XQuAD, MLQA).

- BLEU en GEM-XSum y BLEU-1 en TweetQA.
CER (Character Error Rate), WER/PER (Word/Phoneme Error Rate) y exactitud (%) en tareas a nivel de palabra.

**Resultados principales**:

1. Ganancias drásticas en escalas pequeñas: En tamaños Small y Base, ByT5 supera consistentemente a mT5 en benchmarks de clasificación general como GLUE (+4.9 puntos en Small) y SuperGLUE (+7.6 puntos en Small), demostrando el beneficio de reasignar los embeddings a capas activas del Transformer.

2. Dominio en tareas generativas e informales: ByT5 supera a mT5 en GEM-XSum, TweetQA y DROP en todas las escalas (ej. en DROP-Small obtiene F1 de 66.6 vs. 40.0 de mT5).

3. Resistencia inigualable al ruido: ByT5 demuestra ser masivamente robusto al ruido ortográfico. En la condición de ruido extremo "rANdOm CaSE" en XNLI, mT5 sufre una catastrófica caída de -25.7 puntos de exactitud, mientras que ByT5 solo se degrada en -1.5 puntos.

4. Desempeño estelar en morfología y fonología: ByT5 reduce a más de la mitad la tasa de error (PER) en Grapheme-to-Phoneme (1.8 vs. 10.6 de mT5-Small) y eleva la precisión de morfología en SIGMORPHON de 66.5% a 88.3%.

5. Eficiencia de datos: ByT5 alcanza la paridad o supera a mT5 habiendo sido preentrenado con 4 veces menos texto (gracias a la longitud expandida de su secuencia), sugiriendo que es un aprendiz más eficiente.

6. Penalización de velocidad: ByT5 requiere un 1.2x de FLOPs adicionales por secuencia en preentrenamiento (~0.75x de velocidad en secuencias/seg). En inferencia, es competitivo en tareas de palabra, pero llega a ser de 3.7x a 9.5x veces más lento en tareas de contexto largo y clasificación debido al coste de decodificar autorregresivamente byte por byte.

**¿Mide costo real o solamente longitud?**: Mide costo real físico y de hardware. Reporta de manera explícita las operaciones teóricas de multiplicación (FLOPs de einsum) combinadas con la velocidad física de procesamiento de secuencias en hardware TPU de preentrenamiento y ejemplos reales de inferencia por segundo procesados en test.

**¿Evalúa razonamiento?**: Sí, evalúa indirectamente razonamiento lógico complejo e inferencia en benchmarks como SuperGLUE y, específicamente, razonamiento numérico multietapa sobre texto en el benchmark DROP.

**Fortalezas**:

- Simplifica drásticamente el pipeline de ingeniería al deshacerse de analizadores morfológicos, normalizaciones complejas o tokenizadores específicos por idioma.

- Habilidad nativa para operar de forma robusta ante textos altamente informales o ruidosos de redes sociales.

- Alta eficiencia de parámetros y generalización para morfologías ricas e idiomas de baja representación sin tokens dedicados.

**Limitaciones**:

- El enorme sobrecoste computacional en inferencia de generación libre autoregresiva, llegando a ser hasta 10 veces más lento en el peor escenario de oraciones largas.

- Menor rendimiento que mT5 en tareas de clasificación en inglés en escalas muy grandes (>1B parámetros).

- Limitado por el tamaño de la ventana de contexto efectiva (1024 bytes cubren considerablemente menos texto que 1024 tokens de subpalabras).

**Relación con nuestro proyecto**: ByT5 representa el extremo conceptual de "cero tokenización" en la taxonomía de granularidad. Nos sirve como punto de comparación fundamental frente a los tokenizadores tradicionales de subpalabras (BPE/SentencePiece) y los enfoques de parches (como Megabyte o Byte Latent Transformer - BLT). Nos ilustra el balance entre robustez morfológica/ruido y la alta penalización en latencia de inferencia autoregresiva byte a byte, ayudando a justificar la transición de la literatura hacia modelos que agrupan bytes dinámicamente en parches latentes (como BLT) para evadir dicho cuello de botella.

**Ideas o experimentos derivados**:

- Ensamble híbrido mediante Lossless Vocabulary Reduction (LVR): Utilizar el framework de reducción de vocabulario sin pérdidas (K-LVR) para hacer cooperar un modelo basado en tokens (como Llama 3) y ByT5 reduciendo ambos a un espacio común de bytes (o sub-vocabulario común) para combinar la robustez ortográfica de ByT5 con el conocimiento estructurado de Llama en tareas con ruido ortográfico.

- Inferencia de prefijo dinámico (Prefilling en ByT5, scoring en BPE): Siguiendo las metodologías de retroalimentación de tokenización dinámica, evaluar si procesar el pre-llenado de contexto (prefilling) ruidoso usando ByT5 y decodificar las respuestas semánticas con un decodificador BPE as asistido por un hiperred disminuye la degradación temporal de ByT5 mientras conserva su robustez.

---
## Paper 10: [CANINE: Pre-training an Efficient Tokenization-Free Encoder For Language Representation](https://arxiv.org/pdf/2103.06874)

**Referencia**: Jonathan H. Clark, Dan Garrette, Iulia Turc, John Wieting. (2021). CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation. Publicado en Transactions of the Association for Computational Linguistics (TACL), 2022.

**Familia**: Modelos de lenguaje basados en caracteres / Libres de tokenización (tokenization-free) / Modelos de representación tipo codificador (Encoder-only).

**Problema**: La tokenización tradicional basada en subpalabras (como BPE o WordPiece) es el último reducto de ingeniería manual en el pipeline de NLP. Esto introduce múltiples problemas:

1. Fragilidad ante el ruido: Los modelos son muy sensibles a errores ortográficos, variaciones de escritura, mayúsculas y manipulaciones adversarias debido a la pérdida de vocabulario.
    
2. Obstáculos morfológicos: Los tokenizadores por división de cadenas sufren para modelar lenguas aglutinantes o con morfología no concatenativa (como el árabe) donde las raíces e infijos se intercalan de manera no contigua.
    
3. Deuda técnica y skews: Los modelos entrenados se atan de por vida al vocabulario fijo inicial, dificultando adaptaciones a dominios técnicos o médicos sin fragmentaciones masivas y destructivas. Por otro lado, los enfoques puros de caracteres sin procesar sufren de una complejidad computacional cuadrática prohibitiva ante secuencias muy largas y rinden de manera deficiente.

**Hipótesis**: Es posible construir un codificador de lenguaje profundo que opere directamente sobre caracteres Unicode en bruto sin ningún vocabulario de subpalabras fijos o tokenización. Al combinar un mecanismo eficiente de reducción de resolución (downsampling) convolucional y atención local, se puede lograr un rendimiento comparable en velocidad a BERT pero con mayor robustez y capacidades superiores de generalización lingüística.

**Método**: CANINE se compone de tres elementos arquitectónicos y un proceso de preentrenamiento modular:

1. Representación libre de vocabulario por Hashing paramétrico: El texto se procesa a nivel de codepoints Unicode. Para representarlos sin un vocabulario inmenso, se aplican $K=8$ funciones de hash que mapean a $B=16k$ buckets de embeddings aprendidos, cuyos vectores de salida de tamaño $d'=96$ se concatenan en un embedding final de $d=768$ dimensiones, reduciendo drásticamente las colisiones.

2. Atención local y Downsampling: Para evitar el costo cuadrático de la atención de caracteres, aplica primero un Transformer local de una capa que solo atiende dentro de bloques locales (ventanas de 128 caracteres). Luego, una convolución con zancada (strided convolution) de factor $r=4$ reduce la longitud de la secuencia.

3. Deep Transformer Stack: Las posiciones reducidas (ahora de longitud $m=512$, idéntica a mBERT) se envían a través de un Transformer convencional de $L=12$ capas, que asume el grueso del cómputo y los parámetros.

4. Upsampling: Para tareas que requieren predicciones por posición (tagging o extracción de respuestas), un módulo de upsampling proyecta las posiciones ocultas de vuelta a la longitud de caracteres original mediante concatenaciones y una capa final de Transformer estándar.

5. Estrategia MLM Modular: Preentrenan con Masked Language Modeling (MLM) de dos maneras (descartando la tokenización tras el preentrenamiento para que funcione solo como un sesgo inductivo blando):

- CANINE-C: Pérdida autoregresiva en la que se enmascaran tramos de caracteres delimitados por espacios y un Transformer autoregresivo auxiliar predice los caracteres uno a uno de forma desordenada.

- CANINE-S: Predice identidades de tokens de subpalabras enmascarados de un vocabulario temporal, que se descarta por completo al finalizar el preentrenamiento.

**Modelos y datos**:

- Modelos: CANINE-S y CANINE-C de ~127 millones de parámetros en tiempo de fine-tuning (frente a los 171M de mBERT por la remoción del diccionario estático).

- Datos: Preentrenados con el corpus de Wikipedia multilingüe de mBERT que abarca 104 idiomas.

- Evaluación: Tareas de QA multilingüe de dominio complejo en TYDI QA (SELECTP y MINSPAN) y reconocimiento de entidades nombradas en CoNLL y MasakhaNER (esta última abarcando idiomas africanos ruidosos y de bajo recurso).

**Baselines**:

- Un mBERT multilingüe reimplementado y entrenado bajo condiciones idénticas de cómputo y corpus para un control riguroso.

- Modelos a nivel de caracteres ingenuos (sin convoluciones ni pooling) que operan sobre caracteres directos (que resultaron ser 10 veces más lentos y de baja calidad).

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara de manera directa caracteres (codepoints Unicode) contra tokens (subpalabras mBERT) como granularidad de entrada/salida. Analiza la eficiencia temporal midiendo los ejemplos de preentrenamiento procesados por segundo en hardware y cuantifica la velocidad del Transformer en términos de su secuencia.

**Métricas de compresión**: No se enfoca en métricas clásicas de compresión como Bits Per Character (BPC), sino en el balance geométrico que da el factor de downsampling de resolución ($r=4$) para equiparar la secuencia de caracteres con la secuencia compacta de subpalabras.

**Métricas de costo**:

- Tiempos físicos en Hardware: Evaluado en ejemplos procesados por segundo (ej. ~6000-6400 ejemplos/seg para CANINE-S/C frente a ~9000-9250 de mBERT en la misma infraestructura).

- Presupuesto de cómputo consumido: Tiempo total de Cloud TPUs v3 ocupadas (ej. ~28k TPU-hours para el preentrenamiento total de las variantes).

- Número de parámetros: Parámetros en fine-tuning, donde se demuestra que CANINE ahorra un 30% de parámetros al eliminar las matrices densas de embeddings de vocabulario multilingüe.

**Métricas de capacidad**:

- Puntuación F1 macro-promedio en TYDI QA para las tareas de Selección de Pasaje (SELECTP) y Spans de Respuesta Mínima (MINSPAN).

- Puntuación F1 para NER en CoNLL y MasakhaNER para medir capacidades de generalización léxica frente a memorización pura.

**Resultados principales**:

1. Mejora consistente frente a BERT: CANINE-S supera a mBERT en TYDI QA SELECTP por +2.8 F1 y CANINE-C lo hace por +2.5 F1. CANINE-C asistido con rasgos ligeros de n-gramas alcanza +4.9 F1 en SELECTP y +5.7 F1 en MINSPAN.

2. Eficiencia arquitectónica: CANINE supera el cuello de botella temporal de los caracteres puros, logrando una aceleración del 700% de velocidad respecto a un baseline directo char-to-char gracias a su estrategia de downsampling convolucional.

3. Generalización robusta ante caracteres ausentes: mBERT obtiene un F1 catastrófico de 0.0 en MasakhaNER para el idioma amhárico, ya que su script no estaba en el vocabulario fijo y solo ve tokens [UNK]. En contraste, CANINE, al dar soporte nativo a todo el espacio Unicode gracias al hashing paramétrico, obtiene un 50 F1 en transferencia zero-shot sin haber visto jamás amhárico en el preentrenamiento.

4. La debilidad de la memorización: En NER clásico (CoNLL), CANINE-C cae un -13.8 F1 respecto a mBERT porque carece de tokens de subpalabras fijos para memorizar nombres específicos. Sin embargo, al inyectar n-gramas libres de tokenización, la capacidad se recupera prácticamente por completo (-1.1 F1 en CoNLL y superando a mBERT en +4.3 F1 en MasakhaNER).

**¿Mide costo real o solamente longitud?**: Mide costo real físico. Reporta de manera explícita la velocidad real de procesamiento en hardware físico (ejemplos por segundo en Cloud TPUs v3) y los tiempos totales de cómputo consumidos (ej. ~29k TPU-hours en total para replicar los experimentos), además de analizar matemáticamente la complejidad del Transformer frente a la longitud de la secuencia.

**¿Evalúa razonamiento?**: Sí, evalúa el razonamiento de comprensión lectora multilingüe y de búsqueda de información en TYDI QA, donde se requiere extraer y seleccionar pasajes de respuesta correctos que carecen de solapamiento morfolexical directo con la pregunta.

**Fortalezas**:

- Primer codificador profundo preentrenado completamente libre de vocabulario y tokenización que supera de manera regular a los modelos basados en subpalabras.

- Diseño sumamente elegante de downsampling (atención local más convolución strided) que solventa el obstáculo del costo de atención cuadrática.

- Alta robustez inherente ante errores ortográficos y ruido de texto informal, y enorme paridad multilingüe para lenguas morfológicamente ricas o con alfabetos mal representados.

**Limitaciones**:

- Está restringido a tareas de codificación (Encoder-only, tareas de etiquetado de secuencias y clasificación), por lo que no es aplicable directamente a tareas generativas autoregresivas complejas de decodificación.

- Muestra un rendimiento disminuido en tareas donde la memorización de entidades y palabras raras (NER) es la estrategia dominante, requiriendo asistencia de n-gramas externos para compensar.

**Relación con nuestro proyecto**: Representa el hito fundacional de los codificadores tokenization-free. Es el precursor directo de los enfoques de procesamiento de bytes multiescala (como ByT5 y Megabyte). Sus ideas sobre el procesamiento local inicial y el downsampling convolucional asientan las bases teóricas de cómo procesar caracteres y bytes de forma eficiente, un concepto que evoluciona hacia agrupamientos adaptativos basados en entropía en modelos de parches latentes posteriores como BLT.

**Ideas o experimentos derivados**:

- Retrofitting de CANINE mediante parches de entropía dinámica (BLT-Encoder): Evaluar si reemplazar el downsampling convolucional rígido de factor fijo ($r=4$) de CANINE por un agrupamiento basado en la entropía del siguiente caracter (como en BLT) mejora el rendimiento en NER al agrupar dinámicamente caracteres en morfemas semánticamente significativos antes de las capas globales.

- Análisis de Robustez ante Perturbaciones de Escritura en Español: Someter a CANINE frente a mBERT a pruebas de clasificación de texto ruidoso en español (omisión sistemática de tildes, duplicación de letras o sustitución de caracteres homófonos como 'b'/'v' o 's'/'c') para cuantificar exactamente cuánta pérdida en F1 experimenta cada modelo debido a fallos de vocabulario.

---
## Paper 11: [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/pdf/2305.07185)

**Referencia**: Lili Yu, Dániel Simig, Colin Flaherty, Armen Aghajanyan, Luke Zettlemoyer, Mike Lewis. (2024). MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers. Publicado en Advances in Neural Information Processing Systems (NeurIPS 2023).

**Familia**: Arquitecturas de Modelos de Lenguaje Autorregresivos libres de tokenizadores (token-free) / de procesamiento de bytes multiescala.

**Problema**: Los modelos Transformers autorregresivos tradicionales escalan de forma muy deficiente ante secuencias largas de texto, imágenes de alta resolución o audio en bruto. Esta ineficiencia se debe a dos grandes factores: el coste de complejidad cuadrática del mecanismo de autoatención, y de forma mucho más crítica, el elevado gasto computacional de las capas de red feed-forward (FFN) por cada posición (que representan más del 98% de los FLOPs en modelos de gran escala como GPT-3). Esto restringe severamente la longitud de contexto que los LLMs pueden procesar de manera viable.

**Hipótesis**: Es posible entrenar modelos autorregresivos eficientes a nivel de bytes sin recurrir a tokenizadores si se segmenta la secuencia en parches de tamaño fijo (patches) utilizando una arquitectura multiescala. Al procesar los parches mediante un modelo global grande (entre parches) y un modelo local pequeño (dentro del parche), se puede reducir la atención a una complejidad subcuadrática, ejecutar las capas feed-forward pesadas solo por parche en lugar de por byte para expandir la capacidad del modelo, y posibilitar un paralelismo superior durante la decodificación autoregresiva.

**Método**: La arquitectura de MEGABYTE desacopla el modelado secuencial en tres componentes principales:

1. Patch Embedder: Agrupa la secuencia discreta de bytes de entrada en parches de longitud fija $P$ sin pérdidas de información, concatenando sus embeddings.

2. Global Model: Un Transformer autoregresivo de gran tamaño que opera sobre las representaciones de los parches generadas por el Patch Embedder, realizando autoatención autoregresiva para capturar dependencias de largo alcance.

3. Local Model: Un Transformer autoregresivo pequeño que recibe la proyección contextualizada del modelo global y predice de manera autoregresiva los bytes individuales dentro del parche, condicionándose en los caracteres previos. Variaciones adicionales: Los autores experimentan implementando capas de convolución causales en el Patch Embedder para dotarlo de invarianza de traslación y atención cruzada entre parches (cross-patch attention) diferenciable de manera exacta.

**Modelos y datos**:

- Modelos: Variantes escaladas de MEGABYTE que abarcan desde 125M, 350M, 760M, 1.3B, 2.7B hasta 6.7B de parámetros de procesamiento. Para las comparaciones controladas en texto, se utiliza un MEGABYTE de 758M (global) / 262M (local). Para ImageNet64 se entrena un modelo gigante con 2.7B global y 350M local.
- Datos:

    - Texto: PG-19 (10.1GB), Books (79.7GB), Stories (21.3GB), arXiv (91.5GB) y Código (353.7GB). Evaluados bajo presupuestos idénticos de computación en 80B bytes y escalado a 400B bytes.
    - Imágenes: Autorregresión de pixeles en ImageNet en resoluciones de 64x64, 256x256 y 640x640 (secuencias de hasta 1.2M de bytes).
    - Audio: Librilight-L (2 terabytes, ~18,000 horas de audio a 16 kHz).

**Baselines**: 

1. Un Transformer autoregresivo estándar a nivel de bytes.

2. La arquitectura PerceiverAR en configuraciones idénticas de datos y cómputo.

3. Modelos con tokenización por subpalabras clásicos de la literatura para la tarea PG-19 (TransformerXL, Compressive Transformer y Block-Recurrent Transformer).

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara principalmente bytes en bruto frente a tokens (subpalabras). El costo computacional de entrenamiento e inferencia se calcula y equipara estrictamente midiendo FLOPs teóricos físicos de paso forward/backward y el rendimiento real en tiempo de generación física en segundos sobre hardware de GPU.

**Métricas de compresión**:

- Bits-Per-Byte (BPB): La métrica estándar de evaluación de densidad de probabilidad, completamente independiente del tokenizador.

- No realiza compresión léxica discreta; el acortamiento de la secuencia se logra de manera analítica mediante el factor del tamaño de parche $P$.

**Métricas de costo**:

- FLOPs por byte/token: Operaciones de multiplicación estimadas teóricamente a partir de los componentes FFN, QKVO de atención y desembeddings.

- Generation Time (Tiempo de generación): Latencia física medida en segundos para generar secuencias autoregresivas de tamaño fijo en hardware (TPUv3).

**Métricas de capacidad**:

- Desempeño predictivo evaluado en BPB en modelado de lenguaje multitemático, modelado secuencial de imágenes de diversas resoluciones, y modelado de audio raw.

- Uso efectivo de dependencias de largo alcance evaluando el promedio de la log-probabilidad asignada en diferentes posiciones del contexto expandido (hasta 8,192 bytes).

**Resultados principales**:

1. Ganancia en modelado de lenguaje: En experimentos controlados de 80B bytes, MEGABYTE supera consistentemente al Transformer de bytes tradicional y a PerceiverAR en todos los corpus de texto (ej. bpb de 1.000 en PG-19 frente al 1.057 y 1.104 de los baselines).

2. Competitividad frente a subpalabras: Entrenado con 400B bytes en PG-19, MEGABYTE supera por un amplio margen a los modelos de bytes tradicionales y alcanza un rendimiento (36.4 perplexity equivalente a nivel de palabra) competitivo con los mejores modelos basados en tokenizadores de subpalabras (como Compressive Transformer con 33.6).

3. Aceleración real de inferencia: Un modelo de MEGABYTE de 1.5B de parámetros (1.3B global / 218M local) genera secuencias de 8,192 bytes un 40% más rápido en hardware real que un Transformer de bytes tradicional de tan solo 350M, a pesar de tener 4 veces más parámetros, ya que el modelo global grande se ejecuta en paralelo solo una vez por cada parche de 8 bytes.

4. Modelado a escala extrema: Es capaz de procesar y modelar de forma diferenciable secuencias de más de 1 millón de bytes (en imágenes de resolución 640x640) bajo pases únicos, donde los Transformers convencionales sufren de cuellos de botella de memoria insalvables.

5. Ablación: Quitar el modelo global o local causa una degradación masiva de la calidad (el bpb en arXiv sube de 0.6871 a 1.373 y 1.263 respectivamente), confirmando que ambos componentes son estrictamente indispensables para la capacidad de representación.

**¿Mide costo real o solamente longitud?**: Mide costo real físico y de hardware. No se limita al conteo analítico de longitud de secuencia en tokens; estima rigurosamente las operaciones teóricas de FLOPs (especificando los costos de multiplicación en embeddings, proyecciones de atención y capas FFN) y reporta tiempos físicos reales de ejecución y decodificación autoregresiva en segundos medidos en infraestructura de hardware GPU de entrenamiento e inferencia.

**¿Evalúa razonamiento?**: No. La investigación está estrictamente enfocada en la evaluación de la capacidad predictiva generativa autorregresiva de la distribución de probabilidad probabilística (texto, audio y pixeles) y la longitud del contexto largo, sin reportar benchmarks simbólicos o lógicos específicos de opción múltiple downstream.

**Fortalezas**:

- Soluciona de forma directa el verdadero obstáculo de cómputo en LLMs grandes al desacoplar y reasignar las capas feed-forward pesadas por cada parche de bytes en lugar de por posición individual.

- Reduce el coste geométrico de la autoatención a una complejidad subcuadrática de $O(T^{4/3})$ para secuencias largas.

- Su diseño es unificado y agnóstico a la modalidad, procesando nativamente imágenes, audio y texto en bruto de manera end-to-end, evitando las pérdidas de información inherentes a los preprocesadores discretos o tokenizadores.

- Ofrece una decodificación autoregresiva de alta paralelización en despliegue real en GPU.

**Limitaciones**:

- Se documenta que el modelo rinde de manera ligeramente deficiente en las posiciones finales dentro de cada parche de tamaño fijo (la precisión de predicción disminuye progresivamente hacia el final de cada parche). Esto obliga a los autores a introducir técnicas complejas en inferencia como Strided Inference (que requiere duplicar el cómputo con dos pasadas offset para compensar este sesgo local).

- Los experimentos del estudio se encuentran acotados a un presupuesto computacional intermedio en comparación con los LLMs de frontera comerciales.

**Relación con nuestro proyecto**: Representa el eslabón arquitectónico fundamental que resuelve el obstáculo de lentitud temporal e ineficiencia de los modelos puros de bytes (como ByT5) mediante el uso de la multiescala (parches). Proporciona la justificación teórica de que procesar a nivel de parches de bytes es viable, pero también nos demuestra que el uso de parches rígidos de tamaño fijo (strided patching) tiene problemas semánticos de frontera. Esto actúa como el disparador directo en el desarrollo del posterior Byte Latent Transformer (BLT), el cual supera a MEGABYTE al transicionar de la segmentación de parches fijos hacia una segmentación adaptativa y dinámica determinada por la entropía del siguiente byte.

**Ideas o experimentos derivados**:

- MEGABYTE con parches léxicos sintácticos en Código: Evaluar si reemplazar la segmentación rígida de tamaño fijo ($P=8$) de MEGABYTE en código fuente por parches delimitados sintácticamente por palabras clave, operadores o tabulaciones de indentación mejora la precisión local, evaluando si esto mitiga la degradación predictiva que experimenta el modelo al final de cada parche rígido.

- Módulo de parches de entropía como Encoder de MEGABYTE (BLT-Megabyte): Diseñar un experimento que combine el encoder de parches dinámicos basados en la entropía de bytes (como en BLT) con el decodificador multiescala de MEGABYTE para resolver la distorsión del offset de los límites rígidos en texto multilingüe y de dominios técnicos, evaluando su eficiencia en bits-per-byte de largo alcance.

---
## Paper 12: [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/pdf/2412.09871)

**Referencia**: Artidoro Pagnoni, Ram Pasunuru, Pedro Rodriguez, John Nguyen, Benjamin Muller, Margaret Li, Chunting Zhou, Lili Yu, Jason Weston, Luke Zettlemoyer, Gargi Ghosh, Mike Lewis, Ari Holtzman, Srinivasan Iyer. (2024). Byte Latent Transformer: Patches Scale Better Than Tokens. FAIR at Meta, University of Washington, University of Chicago.

**Familia**: Modelos de lenguaje autorregresivos (decoder-only) libres de tokenizadores (token-free) basados en el agrupamiento de bytes en parches dinámicos latentes regulados por entropía (multiscale byte-level models).

**Problema**: La tokenización estática convencional (como BPE) es un paso heurístico de preprocesamiento desacoplado del aprendizaje del modelo que introduce múltiples limitaciones: sesgos en la compresión, ineficiencia y asimetría de costos entre idiomas (inequidad multilingüe), extrema vulnerabilidad al ruido ortográfico y una incapacidad nativa para manipular caracteres o deletrear. Por otro lado, operar directamente a nivel de bytes (byte-level modeling) a gran escala es computacionalmente prohibitivo debido a la enorme longitud de las secuencias resultantes, ya que el Transformer gasta la gran mayoría de sus FLOPs procesando sus pesadas capas feed-forward (FFN) secuencialmente en cada posición de la secuencia.

**Hipótesis**: Es posible prescindir completamente de un vocabulario estático de tokens y modelar secuencias directamente a partir de bytes crudos a gran escala con un rendimiento equivalente a los modelos basados en tokenizadores. Esto se logra agrupando bytes de manera dinámica en parches latentes de tamaño variable basados en la complejidad de los datos (estimada mediante la entropía del siguiente byte), ejecutando la mayor parte de la capacidad computacional (el Transformer global) solo sobre las representaciones de estos parches latentes. Esta asignación adaptativa de cómputo permite que los parches de bytes escalen sustancialmente mejor que los tokens ante un presupuesto de FLOPs fijo.

**Método**:

- Byte Latent Transformer (BLT): Una arquitectura multiescala compuesta por tres módulos principales:

    - Local Encoder: Un Transformer ligero que procesa bytes individuales y sus n-gramas (usando embeddings hash de n-gramas de tamaño 3 a 8). Aplica capas de atención cruzada (multi-headed cross-attention) para agrupar (pool) representaciones de bytes en parches dinámicos sin vocabulario fijo.
    - Latent Global Transformer (Latent Transformer): Un Transformer autorregresivo causal pesado (donde reside el grueso de los parámetros) que procesa las representaciones de parches latentes para modelar dependencias de largo alcance.
    - Local Decoder: Un Transformer ligero que recibe las proyecciones contextualizadas del modelo global y decodifica autoregresivamente las representaciones de parches de vuelta a bytes individuales utilizando atención cruzada.

- Segmentación Dinámica por Entropía (Entropy Patching): Los límites de los parches se deciden en un paso ligero de dactacargador midiendo la entropía de predicción del siguiente byte mediante un modelo autorregresivo auxiliar de bytes de 100M parámetros preentrenado. Cuando la entropía cruza un umbral dinámico (indicando incertidumbre, como el inicio de una nueva palabra), se abre un nuevo parche. Emplea restricciones de monotonicidad aproximada (approximate monotonicity constraint) y el reseteo del contexto de entropía en saltos de línea para evitar derivas de entropía en patrones repetitivos.

**Modelos y datos**:

- Modelos: Variantes escaladas de BLT en tamaños de 400M, 1B, 2B, 4B y 8B de parámetros (el modelo global de 8B cuenta con 6.4B y sus modelos locales encoder/decoder con 20M y 120M parámetros, respectivamente).
- Datos: Entrenamientos experimentales utilizando el corpus de Llama 2 (2 billones de tokens) para el ajuste de leyes de escala y preentrenamiento masivo desde cero utilizando el dataset de alta calidad BLT-1T (1 billón de tokens) que incorpora datos de Datacomp-LM.
- Contexto: Ventanas de contexto promedio de 8k bytes (Llama 2) y 16k bytes (BLT-1T) manteniendo el tamaño de lote constante en bytes.

**Baselines**:
- LLaMA 3 (BPE): Con un tokenizador BPE convencional de 128k de vocabulario.
- LLaMA 2 (BPE): Con su tokenizador estándar de 32k.
- MegaByte++: Recreación optimizada de MegaByte (parches rígidos de tamaño fijo 4 y 6 bytes con un local model).
- SpaceByte: Recreación optimizada de la propuesta de Slagle (2024) (segmentación basada en espacios/caracteres en blanco con local encoder).
- Modelos BLT sin embeddings de n-gramas o sin cross-attention para ablaciones.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara unidades de bytes (UTF-8) contra tokens BPE. El costo computacional de entrenamiento e inferencia se calcula y equipara estrictamente midiendo FLOPs teóricos físicos de paso forward/backward (desglosando capas FFN, embeddings lookup como 0-flop, proyecciones QKVO y FlexAttention).

**Métricas de compresión**:

- Bits-Per-Byte (BPB): Métrica fundamental e independiente del tokenizador para evaluar la densidad de probabilidad asignada al corpus de texto.

- Bytes por parche promedio (patch size): Cuantifica la compresión de parches variable (por ejemplo, parches promedio de 4.5, 6.1 y 8.0 bytes en los corpora).

**Métricas de costo**:

- Inference FLOPs / byte: Cuantificación teórica del costo computacional de inferencia por byte generado.

- Inference Speed / Latency: Mapeada de forma indirecta mediante la reducción del número de pasos autoregresivos requeridos para generar (por ejemplo, un parche promedio de 8 bytes reduce casi al 50% los pasos de inferencia sobre el Latent Transformer pesado).

- Training FLOPs: El presupuesto total de computación consumido durante el entrenamiento.

**Métricas de capacidad**:

- Capacidad de razonamiento y conocimiento downstream: Exactitud promedio (%) zero-shot y few-shot en MMLU, ARC-Challenge, ARC-Easy, HellaSwag y PIQA.
- Generación de código: Pass@1 en MBPP (3-shot) y HumanEval (0-shot).
- Robustez frente al ruido: Exactitud en HellaSwag bajo 5 tipos de ruido de caracteres inyectados en test (AntSpeak, Drop, RandomCase, Repeat, UpperCase).
- Familiaridad con caracteres y fonología: El benchmark G2P (Grapheme-to-Phoneme) de 5-shot en Phonology Bench y el benchmark CUTE de manipulación de caracteres, deletreo y sustitución de palabras.
- Traducción automática de bajo recurso: SentencePiece BLEU en traducción hacia y desde el inglés de 6 idiomas de alta representación y 21 idiomas de bajo recurso de FLORES-101.

**Resultados principales**:

- Paridad en Scaling Laws: BLT-Entropy es el primer modelo autorregresivo a nivel de bytes que de manera consistente iguala el rendimiento en Scaling Laws de modelos basados en subpalabras (como Llama 3) bajo presupuestos controlados de FLOPs de preentrenamiento (demostrado de 1B a 8B de parámetros).
- Superioridad Downstream: Entrenado con 1T tokens (4T bytes), BLT-Entropy 8B supera a Llama 3 (BPE) en el promedio general de tareas downstream (61.1% vs. 60.0%), brillando especialmente en HumanEval (35.4% vs. 31.1% pass@1) y HellaSwag (80.6% vs. 79.1%).
- Eficiencia de inferencia inaudita: Al desligarse de los límites de un vocabulario estático, se puede expandir la longitud promedio de los parches (a 6 u 8 bytes) sin alterar la arquitectura. Esto permite un ahorro de hasta el 50% de FLOPs en inferencia con degradaciones de rendimiento downstream insignificantes, superando con creces la frontera de trade-off de BPE.
- Robustez al ruido y ortografía excelente: BLT es masivamente más robusto frente al ruido de caracteres (obtiene 64.3% en HellaSwag con ruido frente al 56.9% de Llama 3). En el exigente benchmark de caracter CUTE, supera a Llama 3 por más de 25 puntos (54.1% vs. 27.5%), alcanzando una exactitud de 99.9% en tareas de deletreo ortográfico, lo que indica que esta información a bajo nivel es sumamente difícil de capturar para los tokenizadores BPE convencionales.
- Generalización a lenguas de bajo recurso: Supera a Llama 3 por un promedio de +2 BLEU en traducción automática multilingüe hacia el inglés en lenguas de bajo recurso de FLORES-101.
- Escalamiento del parche óptimo: BLT desbloquea una nueva dimensión de leyes de escala: a mayor escala de cómputo y modelo, los parches de mayor tamaño (ej. 8 bytes) muestran una pendiente de escala más pronunciada y se vuelven óptimos antes.

**¿Mide costo real o solamente longitud?**: Mide costo real teórico y de hardware. Reporta detalladamente las estimaciones analíticas de FLOPs teóricos y computacionales por byte, y detalla tiempos de entrenamiento físicos en H100s. Sin embargo, los autores declaran explícitamente como limitación que su implementación aún carece de kernels de GPU altamente optimizados y personalizados a bajo nivel de la misma manera que los Transformers de BPE tradicionales en el software industrial moderno, por lo que el wall-clock time real requiere un mayor refinamiento.

**¿Evalúa razonamiento?**: Sí, evalúa el razonamiento matemático, de sentido común e inferencia lógica mediante benchmarks académicos exigentes (MMLU, ARC-Challenge, HellaSwag), así como la comprensión semántica y lógica de código fuente con HumanEval y MBPP.

**Fortalezas**:

- Destruye la barrera heurística y el cuello de botella conceptual que representaba la tokenización estática pre-Transformer, unificando el procesamiento de texto.
- Ofrece una resiliencia sin parangón frente a ruidos ortográficos y faltas de ortografía, conservando un conocimiento morfo-ortográfico preciso del lenguaje.
- Consigue por primera vez un balance computacional óptimo que iguala o supera a los LLMs tradicionales a escala de 8B parámetros.
- Permite modular y ajustar la velocidad de inferencia dinámicamente en producción alterando el umbral de entropía sin necesidad de reentrenar.

**Limitaciones**:

- La necesidad de un modelo de entropía auxiliar: Requiere ejecutar un Transformer autorregresivo ligero de bytes de 100M parámetros en paralelo durante la carga de datos para determinar los límites de los parches.
- Optimización de software inmadura: Al usar pases no estándar (atenciones cruzadas de parches dinámicos basadas en FlexAttention), la velocidad en wall-clock time real en hardware GPU todavía no saca el máximo provecho teórico de los aceleradores comparado con implementaciones de Llama.
- Dependencia de mezclas de datos optimizadas para BPE: Los coeficientes e hiperparámetros de mezcla se adoptaron de Llama 3, lo cual podría no ser óptimo para un modelo que aprende a nivel de bytes.

**Relación con nuestro proyecto**: Representa el hito tecnológico final de la línea de investigación sobre tokenización y compresión de nuestro proyecto. Nos demuestra que el descarte definitivo del vocabulario y la tokenización tradicional mediante la "byte-ificación" de modelos autorregresivos grandes es viable, ofreciendo una fundamentación teórica de vanguardia sobre por qué los parches dinámicos basados en entropía superan el trade-off clásico de compresión de BPE y resuelven el cuello de botella multilingüe en in-context learning.

**Ideas o experimentos derivados**:

- "Byte-ificación" por inicialización y transferencia de modelos tradicionales: Experimentar con la transferencia de pesos de un modelo de subpalabras masivamente preentrenado (como LLaMA 3.1 8B de 15T tokens) para inicializar el Latent Global Transformer de BLT, entrenando solo el Local Encoder/Decoder con un factor de aprendizaje más bajo (0.1x), para evaluar si se conserva la exactitud semántica del modelo base en MMLU al tiempo que se habilita un ahorro de inferencia del 50% y robustez ante el ruido ortográfico.
- Fusión híbrida de BLT y LVR: Estudiar si el uso de técnicas de Reducción de Vocabulario sin Pérdidas (K-LVR) nos permite mapear dinámicamente distribuciones de tokens de un modelo BPE tradicional a la distribución de bytes de BLT en tiempo de inferencia, evaluando si un ensamble híbrido de PoE (Product of Experts) en el espacio de bytes común optimiza el rendimiento final en dialectos locales de bajo recurso.

---
## Paper 13: [SuperBPE: Space Travel for Language Models](https://arxiv.org/pdf/2503.13423)

**Referencia**: Alisa Liu, Jonathan Hayase, Valentin Hofmann, Sewoong Oh, Noah A. Smith, Yejin Choi. (2025). SuperBPE: Space Travel for Language Models. arXiv:2503.13423.

**Familia**: Algoritmos de segmentación de texto y tokenización por subpalabras y superpalabras (extensión de Byte Pair Encoding - BPE con currículo de pretokenización).

**Problema**: La asunción dogmática en el procesamiento del lenguaje natural (NLP) de que los tokens de los modelos de lenguaje (LMs) deben limitarse estrictamente a subpalabras que no cruzan fronteras de palabras ni espacios en blanco. Esto genera ineficiencias graves en la compresión de texto (BPE se estanca rápidamente al agotar palabras delimitadas por espacios, agregando subpalabras raras e inútiles en el tail de la distribución), introduce asimetrías de representación (la delimitación por espacios es lingüísticamente inconsistente para expresiones compuestas u otros scripts) y provoca un desperdicio masivo de cómputo autoregresivo durante la inferencia.

**Hipótesis**: Es posible romper la barrera heurística de las subpalabras permitiendo tokens que crucen espacios en blanco ("superwords"). Al introducir un currículo sencillo que primero aprende subpalabras (con pretokenización activa) y luego superpalabras (desactivando la pretokenización), se puede mejorar simultáneamente la eficiencia de codificación y la capacidad de razonamiento cognitivo downstream de los modelos de lenguaje. Esto se fundamenta en que las superpalabras capturan de manera natural las expresiones multipalabra del lenguaje que funcionan semánticamente como unidades únicas.

**Método**: introduce un currículo de pretokenización en dos fases discretas dentro del entrenamiento del algoritmo BPE convencional:

1. Fase 1 (Aprender subpalabras): Se entrena BPE con pretokenización activa (división estricta por espacios en blanco) hasta alcanzar un tamaño de vocabulario de transición $t$ (donde $t < T$), garantizando que el modelo consolide las unidades base de significado morfosemántico.

2. Fase 2 (Aprender superpalabras): Se desactiva la pretokenización por espacios y se continúa el entrenamiento del vocabulario desde $t$ hasta el tamaño final $T$. Esto permite que el algoritmo considere fusiones de caracteres que cruzan espacios en blanco, dando origen a tokens de superpalabras. Restricción de duplicación: Para evitar que el tokenizador memorice fragmentos gigantescos de código o texto repetitivo (boilerplate), se aplica una restricción que limita la longitud máxima de superpalabras a un tope de 4 palabras por token.

**Modelos y datos**:

- Modelos: Decodificadores Transformer autoregresivos basados en la arquitectura y configuración de OLMo2 7B (escalados a 8B parámetros debido al tamaño de vocabulario de 200k, y una variante de 11B que empareja el costo de inferencia del baseline). También se entrenaron modelos más pequeños de 680M y 1.9B parámetros para leyes de escala.

- Datos: Preentrenados desde cero en el corpus olmo-mix procesando un total de 330 mil millones de tokens (330B) equivalentes en bytes. El entrenamiento del tokenizador se realizó sobre un subconjunto de 10 GB.

**Baselines**:

- El algoritmo estándar BPE (con pretokenización activa durante todo el entrenamiento).
- Una variante ingenua de BPE entrenada sin pretokenización por espacios desde el inicio (t = 0).
- Modelos entrenados con distintos tamaños de vocabulario y escalas tradicionales de parámetros.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara de forma directa bytes de entrada (UTF-8), tokens (subpalabras frente a superpalabras), e iguala estrictamente el presupuesto de FLOPs de preentrenamiento y FLOPs de inferencia por byte de los modelos.

**Métricas de compresión**:

- Bytes-per-token: Número promedio de bytes codificados por cada token de vocabulario sobre un corpus de validación retenido.
- Superword density & length distribution: Cantidad de superpalabras en el vocabulario final y su longitud en número de palabras (limitadas a un máximo de 4 palabras).
- Data coverage: Proporción mínima de tokens del vocabulario requerida para cubrir el 99% de un corpus de texto (mide la uniformidad y aprovechamiento útil del vocabulario).

**Métricas de costo**:

- Inference Compute (FLOPs/byte): Costo computacional teórico de generación por byte en inferencia, derivado como función polinómica de las dimensiones del modelo (d_model, d_ff, capas).
- Training FLOPs: El presupuesto total de preentrenamiento, fijado equitativamente para todas las configuraciones.
- System Memory y tiempo de CPU: Evaluado cualitativamente para el entrenamiento del tokenizador (sin pretokenización por espacios, se requiere mapear documentos enteros en lugar de palabras, lo que eleva el uso de memoria de CPU, aunque se resuelve en pocas horas con 100 CPUs).

**Métricas de capacidad**:

- Bits-Per-Byte (BPB): Evaluación del modelado de lenguaje autorregresivo libre de sesgos de vocabulario.
- Rendimiento downstream en 30 benchmarks divididos en:

    - Conocimiento (Knowledge): ARC-Easy, ARC-Challenge, Jeopardy, MMLU, OpenbookQA, TriviaQA, WikidataQA.
    - Matemáticas y Razonamiento: GSM8K, LSAT-AR, Operators, Repeat-Copy-Logic.
    - Programación (Coding): HumanEval (pass@10), MBPP (pass@10).
    - Comprensión Lectora: BoolQ, CoQA, DROP, HotpotQA, SQuAD.
    - Sentido Común (Commonsense): CommonsenseQA, COPA, PIQA, Winograd, Winogrande.
    - Comprensión Lingüística: HellaSwag, LAMBADA, Language Identification.
    - Manipulación de Cadenas: CS Algorithms, CUTE, Dyck-Languages.

**Resultados principales**:

1. Eficiencia de compresión sin precedentes: A un tamaño de vocabulario de 200k, SuperBPE alcanza 6.63 bytes-per-token frente a los 4.46 de BPE tradicional (un incremento del 48.6% en eficiencia de empaquetado), superando el límite teórico absoluto de BPE con vocabulario infinito (4.68 bytes-per-token).

2. Ganancia masiva downstream: Fijando el tamaño de modelo, vocabulario y costo de entrenamiento, el modelo SuperBPE 8B (con transición t = 180k) supera al baseline BPE por un +4.0% absoluto promedio a lo largo de las 30 tareas, logrando una mejora masiva de +8.2% en MMLU (44.7% vs. 36.5%) y ganando en 25 de las 30 tareas.

3. Reducción de costes de inferencia: Debido a la alta compresión, SuperBPE 8B requiere entre un 27% y un 33% menos de pases/FLOPs de inferencia para procesar la misma cantidad de texto en comparación con BPE.

4. Mejor uso de vocabulario y mitigación de glitch tokens: SuperBPE hace un uso mucho más uniforme del vocabulario (el 70-90% de sus tokens cubre el 99% de los textos, en comparación con solo el 57% de BPE) y aplana la distribución de frecuencias Zipfiana de tokens, reduciendo la presencia de glitch tokens.

5. Mejor distribución del error (Uniformidad de pérdida): En lugar de gastar capacidad en predecir caracteres triviales dentro de expresiones altamente predecibles (como "the", "of", "to"), SuperBPE empaqueta estas expresiones en superwords estables y redistribuye la pérdida de manera más uniforme en tokens de alta dificultad conceptual.

6. Escalamiento óptimo: En escenarios de inferencia controlada, el modelo SuperBPE 11B (que usa el mismo costo de inferencia por byte que BPE 8B) supera consistentemente al baseline en todos los presupuestos de FLOPs analizados.

**¿Mide costo real o solamente longitud?**: Mide ambos de manera rigurosa. No se limita al conteo analítico de tokens; modela matemáticamente los FLOPs de paso de entrenamiento y de inferencia utilizando funciones polinomiales y de regresión afín basadas en los parámetros dimensionales del Transformer (MLP hidden dim, d_model, capas) para equiparar exactamente las comparaciones a nivel físico de hardware, al tiempo que mide la velocidad física de compresión en bytes/token.

**¿Evalúa razonamiento?**: Sí, evalúa de forma extensa razonamiento matemático y lógica de programación en GSM8K, MATH, HumanEval y MBPP, razonamiento causal en COPA, y razonamiento científico general complejo en benchmarks como MMLU, ARC-Challenge y OpenbookQA.

**Fortalezas**:

- Es una modificación local, sencilla y completamente transparente que no requiere alterar la arquitectura del Transformer, los pipelines de entrenamiento o las estrategias de muestreo y decodificación.
- Rompe de forma limpia el límite superior teórico de la tokenización de subpalabras convencional.
- Logra de manera simultánea una mejora masiva en capacidades cognitivas downstream y un ahorro drástico del ~30% en el cómputo de inferencia.
- Proporciona un análisis lingüístico profundo (alineación con expresiones multipalabra) y matemático (distribución uniforme de pérdidas) que justifica el éxito del algoritmo.

**Limitaciones**:

- El entrenamiento del tokenizador en la segunda fase (sin dividir por espacios) tiene un alto costo de memoria y tiempo de CPU en comparación con BPE clásico (aunque se mitiga al ejecutarse una sola vez en pocas horas con 100 CPUs).
- El rendimiento en tareas de generación abierta de secuencias muy específicas y dependientes del formato como LAMBADA experimentó una leve degradación hacia el final de la curva de preentrenamiento.
- Está actualmente enfocado en su gran mayoría en el inglés (olmo-mix), requiriendo de futuras evaluaciones sistemáticas multilingües.

**Relación con nuestro proyecto**: Es el eslabón de tokenización más avanzado de nuestro proyecto. Nos enseña cómo optimizar de manera drástica el trade-off clásico de compresión de BPE sin perder el alineamiento y la estructura semántica de las palabras (a diferencia de lo que ocurría en PATHPIECE o Identity al prescindir de pre-tokenización), proporcionando un método directo y de bajo costo para acelerar inferencia y potenciar el rendimiento general de los LLMs entrenados en nuestro proyecto.

**Ideas o experimentos derivados**:

- Curriculum SuperBPE Multilingüe: Diseñar un experimento para evaluar si SuperBPE puede mitigar la brecha de fragmentación y el costo inequitativo de API de idiomas no ingleses (como el telugu o el amhárico, analizados en Do All Languages Cost the Same?) aprendiendo superpalabras multilingües, midiendo si la densidad de superpalabras por idioma disminuye la fertilidad multilingüe y equilibra el costo.

- Dynamic Token Healing en SuperBPE: Investigar si integrar esquemas de token healing (retroceder el contexto de tokenización en la frontera del prompt para evitar cortes de palabras en superwords) en LMs entrenados con SuperBPE disminuye aún más las distorsiones de distribución que ocurren en los prompts del usuario en comparación con BPE tradicional.

---
## Paper 14: [Retrofitting Large Language Models with Dynamic Tokenization](https://arxiv.org/pdf/2411.18553)

**Referencia**: Darius Feher, Ivan Vulić, Benjamin Minixhofer. (2024). Retrofitting Large Language Models with Dynamic Tokenization. University of Cambridge.

**Familia**: Algoritmos de tokenización y segmentación dinámica / Adaptación y retrofitting de modelos de lenguaje mediante hiperredes (hypernetwork-based dynamic tokenization).

**Problema**: La mayoría de los modelos de lenguaje (LMs) contemporáneos dependen de tokenizadores de subpalabras que son inherentemente estáticos, ya que sus vocabularios quedan fijos de por vida tras la etapa de entrenamiento. Esta rigidez de diseño limita severamente la adaptabilidad de los modelos (requiriendo entrenamientos sumamente costosos para actualizar vocabularios y embeddings ante nuevos dominios), provoca una sobresegmentación catastrófica en idiomas distintos al inglés (elevando de manera desproporcionada la longitud de las secuencias, la latencia de inferencia y los costos de consumo de APIs), e introduce asimetrías de rendimiento que perjudican la equidad multilingüe de las tecnologías de NLP.

**Hipótesis**: Es posible desafiar el paradigma del diseño estático y adaptar de manera dinámica los límites de los tokens (dynamic tokenization) de un modelo de lenguaje preentrenado utilizando un algoritmo iterativo de fusión de subpalabras basado en frecuencia y una hiperred (hypernetwork) entrenada para predecir embeddings sobre la marcha (on-the-fly). Este método de retrofitting permitirá contraer sustancialmente la longitud de las secuencias de texto con una pérdida de precisión marginal, acelerando el procesamiento en hardware, reduciendo el tamaño de la caché KV y promoviendo la equidad de costos entre lenguas sin alterar los parámetros base del modelo.

**Método**:

- Segmentación Dinámica por Fusiones (BPE-Style): En lugar de segmentar el texto de forma rígida, se toma la secuencia de subpalabras inicial del tokenizador estático de la red y, a nivel de lote (batch), se identifican y fusionan recursivamente los pares de subpalabras adyacentes más frecuentes hasta alcanzar un límite $m$ de fusiones.

- Hiperred Predictora de Embeddings: Reutilizan la hiperred (HN) del framework Zero-Shot Tokenizer Transfer (ZeTT). Dado que la HN amortiza las predicciones de forma independiente para cada bloque de texto, se puede aplicar para generar los embeddings de entrada y salida de los nuevos tokens fusionados de forma dinámica, habilitando efectivamente un vocabulario ilimitado.

- Implementación en Encoders (e.g., XLM-R): Se entrena un adaptador LoRA para que el modelo aprenda conjuntamente a ejecutar la tarea downstream (NLI o NER) y a operar con granularidades de tokens más gruesas1418. Experimentan fijando la reducción a un porcentaje constante o muestreando estocásticamente el número de fusiones $m$ de una distribución uniforme durante el entrenamiento para inducir robustez ante variaciones de granularidad.

- Implementación en Decoders (e.g., Mistral-7B) para Prefilling y Scoring: Para tareas donde la secuencia completa es conocida de antemano (puntuación condicional de opciones o pre-llenado de contexto), se aplica la tokenización dinámica únicamente sobre el prefijo (la pregunta o prompt), calculando sus estados de caché KV con los embeddings de la HN, mientras que la decodificación del sufijo (la respuesta) se puntúa con el tokenizador estático original.

- Aproximación para Generación Autorregresiva: Dado que normalizar un Softmax sobre un vocabulario dinámico infinito es intratable, proponen expandir el vocabulario inicial a 1 millón de tokens ($V_{1M}$). Utilizan una segmentación basada en prefijo más largo (Longest-Prefix tokenization) y construyen un índice de vecinos más cercanos aproximados (ScaNN ANN) poblado con embeddings de la HN para realizar la recuperación eficiente de tokens de salida durante la decodificación.

**Modelos y datos**:

- Modelos: XLM-R como codificador multilingüe de representación y Mistral-7B (versiones base e instruct) como modelos decodificadores autorregresivos.
- Datos:

    - XLM-R: Evaluado en XNLI (comprende 13 idiomas) para tareas a nivel de oración y en UNER (4 idiomas) para etiquetado fino a nivel de token.
    - Mistral-7B: Evaluado en la versión simplificada de Global-MMLU (abarcando inglés, francés, alemán, español y portugués), y en el benchmark de diálogo MT-Bench (inglés).
    - Entrenamiento de Vocabulario: Se utilizó el corpus masivo MADLAD-400 (clean English split) para extraer la lista de tokens del vocabulario extendido de 1 millón ($V_{1M}$).

**Baselines**:

- Modelos que utilizan la tokenización de subpalabras original y embeddings estáticos de referencia.
- Especialización monolingüe usando la heurística de inicialización Fast Vocabulary Transfer (FVT).
- El comportamiento del modelo procesando la tokenización estática original pero usando embeddings pasados por la hiperred (para aislar la pérdida de rendimiento atribuible puramente al generador de embeddings).

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara la eficiencia a nivel de tokens mediante el porcentaje de reducción en la longitud de secuencia generada (∆Length %) y computa el costo físico de inferencia cuantificado en FLOPs teóricos por muestra (segmentando el costo del modelo base frente al cómputo de la hiperred).

**Métricas de compresión**: 
- Relative Sequence Length Reduction (∆Length %): Porcentaje de reducción en la cantidad de tokens necesarios para codificar el corpus de evaluación en comparación con el tokenizador base, tomando el nivel de palabra como cota superior de compresión.

**Métricas de costo**:
- FLOPs por muestra: Cómputo matemático estimado del paso forward del modelo base y de la hiperred.
- Proporción de FLOPs de la hiperred (HN FLOPs / total %): Fracción de cómputo adicional requerida por la HN para proyectar embeddings dinámicos sobre la marcha en relación al total de la inferencia.

**Métricas de capacidad**:
- Exactitud (Accuracy %) por idioma y promedio global en XNLI.
Puntuación F1 promedio y por idioma para etiquetado de entidades nombradas en UNER.
- Exactitud promedio (%) en formato de opción múltiple zero-shot y 5-shot en Global-MMLU.
- Puntuación de primer turno (First Turn Score) en escala de 1 a 10 evaluada de forma automática en MT-Bench.

**Resultados principales**:

1. Reducción de secuencia masiva en Encoders: Integrando los adaptadores LoRA entrenados conjuntamente con fusiones dinámicas de tokens, se reduce la longitud de las secuencias de tokens en un 22.5% promedio en XNLI (con apenas un 1.9% de caída en precisión global) y en un 26.4% promedio en UNER (con solo 1.7% de caída en F1-score).
2. El beneficio del entrenamiento estocástico: Los adaptadores entrenados muestreando el número de fusiones estocásticamente ($m \sim U(0, m_{max})$) superan consistentemente a los adaptadores de fusión fija y logran cerrar casi por completo la brecha de rendimiento con el baseline original en inglés (ej., 84.3% frente al 84.8% del baseline en XNLI.
3. Optimización de caché KV out-of-the-box en Decoders: En Mistral-7B, aplicar tokenización dinámica con reducciones de secuencia del 40-50% respecto al nivel de palabra (lo que equivale a un 17% de reducción de tokens absolutos en MMLU y ~6% en MT-Bench) y usar los embeddings proyectados por la hiperred logra mantener una precisión casi idéntica a la original, superando drásticamente a FVT.
4. Viabilidad de generación autorregresiva: Al expandir el vocabulario a 1M de tokens ($V_{1M}$) usando búsqueda ScaNN, se reduce la longitud de secuencia de prompts de MMLU en un 13.6% con una degradación de precisión aceptable (55.9% frente a 61.8% de baseline original), permitiendo operar con un vocabulario gigante sin la necesidad de reentrenar embeddings y sin incrementar la huella de parámetros del modelo original en memoria.
5. Costo computacional insignificante de la HN: El análisis de FLOPs demuestra que la reducción de longitud de secuencia se traduce en un ahorro de FLOPs casi lineal en el modelo principal (en francés, por ejemplo, los FLOPs de Mistral-7B caen un ~32.6%, de 14.4T a 9.7T). En contraste, el sobrecoste computacional introducido por la hiperred es minúsculo, manteniéndose por debajo del 3.1% de los FLOPs totales.

**¿Mide costo real o solamente longitud?**: Mide costo real teórico y de hardware. Estima rigurosamente los FLOPs de inferencia consumidos por muestra combinando los módulos del codificador, decodificador y capas de atención cruzada. Asimismo, reporta el uso de hardware físico de GPU (RTX 4090 con 24 GB de VRAM) y propone estrategias prácticas de optimización de wall-clock time real, como la implementación de una caché LRU de embeddings de la hiperred para evitar tener que recalcular representaciones de subpalabras altamente repetitivas (como el token "the").

**¿Evalúa razonamiento?**: Sí, evalúa de forma directa capacidades de razonamiento lógico, comprensión científica y sentido común en múltiples dominios lingüísticos mediante el benchmark de opción múltiple MMLU, y evalúa razonamiento instruccional complejo de dos turnos utilizando MT-Bench.

**Fortalezas**:
- Solución altamente no invasiva: Permite dotar de tokenización dinámica a modelos preentrenados de gran escala (como Mistral-7B) congelando sus pesos y modificando únicamente el paso de pre-llenado de contexto y embeddings de entrada.
- Mitigación directa de la asimetría multilingüe: Proporciona una ruta matemática para balancear las disparidades de tokens por oración en idiomas distintos al inglés, reduciendo sustancialmente los costos de inferencia y facilitando ventanas de contexto más justas.
- Costo de hiperred despreciable: Demuestra que la generación de embeddings bajo demanda es una operación barata en términos de FLOPs totales.

**Limitaciones**:
- Dependencia de artefactos de transferencia: Requiere la existencia o el entrenamiento previo de una hiperred de alta calidad compatible con la arquitectura del modelo de lenguaje objetivo (entrenar una HN para un modelo de 7B toma aproximadamente 3 días en un TPUv4-32 pod).
- Limitación en la decodificación dinámica pura: El cuello de botella intratable de calcular probabilidades sobre un vocabulario ilimitado obliga a recurrir a aproximaciones estáticas grandes (1M de tokens) y ScaNN para autoregresión, lo que incrementa la brecha de rendimiento downstream en comparación con la pureza de la segmentación dinámica en prefilling.
- Degradación por calidad de embeddings: La calidad de los embeddings de la hiperred sigue induciendo una penalización de rendimiento downstream, requiriendo de técnicas de ajuste como penalizaciones de repetición y muestreos restrictivos para mitigar fallos sintácticos en generación creativa.

**Relación con nuestro proyecto**: Se sitúa como la frontera técnica de adaptabilidad en nuestra taxonomía. Demuestra que no tenemos por qué limitarnos de por vida a los embeddings de subpalabras estáticas del modelo base si contamos con una hiperred para proyectarlos dinámicamente. Nos enseña cómo contraer de forma flexible la secuencia durante el llenado de contexto (prefilling) para aliviar la memoria de la caché KV y acelerar el cómputo, resultando de gran interés para nuestros experimentos multilingües y de dominios técnicos especializados.

**Ideas o experimentos derivados**:

- Evaluación de Retrofitting dinámico con SuperBPE: Analizar si aplicar el algoritmo de SuperBPE (que supera la frontera de espacios) como el tokenizador estático inicial dentro del framework de retrofitting dinámico de Feher et al. estabiliza y simplifica las predicciones de embeddings de la hiperred, evaluando si esto reduce la brecha de rendimiento en MT-Bench en comparación con BPE.
- Análisis de Impacto de Caché LRU en Mezclas de Código y Español: Diseñar un experimento que mida la tasa de aciertos (hit rate) de la caché de embeddings de la hiperred al procesar lotes híbridos de español y código fuente (que poseen alta redundancia estructural como palabras clave u operadores), para determinar si se reduce de manera apreciable el wall-clock time real en inferencia de GPU.

---
## Paper 15: [LOSSLESS VOCABULARY REDUCTION FOR AUTO-REGRESSIVE LANGUAGE MODELS](https://arxiv.org/pdf/2510.08102)

**Referencia**: Daiki Chijiwa, Taku Hasegawa, Kyosuke Nishida, Shin’ya Yamaguchi, Tomoya Ohba, Tamao Sakao, Susumu Takeuchi. (2025). Lossless Vocabulary Reduction for Auto-Regressive Language Models.

**Familia**: Algoritmos de segmentación, conversión y reducción de vocabulario en tiempo de inferencia (inference-time vocabulary reduction / conversion).

**Problema**: El desajuste de vocabularios (vocabulary mismatch) entre diferentes modelos de lenguaje (LMs) que han sido entrenados de manera independiente. Debido a que cada tokenizador genera un conjunto de tokens distinto, los LMs no pueden cooperar directamente a nivel de sus distribuciones de probabilidad del siguiente token (lo que bloquea o dificulta enormemente técnicas como el ensamble de modelos, la destilación de conocimiento o la decodificación especulativa). Aunque existen métodos para proyectar las probabilidades de tokens a nivel de bytes, esto es sumamente ineficiente en inferencia, ya que obliga a los modelos a decodificar secuencialmente byte por byte en lugar de procesar unidades de subpalabras más grandes.

**Hipótesis**: Es posible establecer un marco matemático robusto de Reducción de Vocabulario Sin Pérdidas (K-LVR) que permita proyectar de forma exacta la distribución de probabilidad de tokens de un modelo autorregresivo a un sub-vocabulario arbitrario más pequeño (incluyendo el vocabulario común máximo entre diferentes modelos) sin alterar en absoluto la distribución probabilística de generación de texto original, conservando el 100% de la precisión del modelo original.

**Método**: 
- Tokenización Anidada (Nested Tokenization): Formalizan matemáticamente el proceso de mapear un vocabulario original $V$ hacia un sub-vocabulario $V_{sub}$ usando descomposiciones de tokens válidas (coberturas relativas).
- Reducción de Vocabulario Sin Pérdidas (LVR): Desarrollan un marco inductivo para calcular de manera exacta la distribución del siguiente token en $V_{sub}$ condicionado a las probabilidades del vocabulario $V$.
- Algoritmo K-LVR (Aproximación Top-K): Diseñan una versión aproximada del algoritmo exacto (el cual sufre de costo computacional exponencial por el cálculo de coberturas) que se enfoca únicamente en los top-K tokens más probables, reduciendo el sobrecoste a un nivel insignificante en tiempo de ejecución.
- Ensamble sobre el Vocabulario Común Máximo (MCV): Para cooperar modelos con diferentes tokenizadores, proponen construir un tokenizador para el MCV (basado en intersecciones de reglas de fusión BPE o Unigram) y reducir las distribuciones individuales a este MCV común antes de aplicar Producto de Expertos (PoE) o Mezcla de Expertos (MoE).

**Modelos y datos**:
- Modelos: Evaluación y validación empleando Qwen 2.5 (0.5B y 3B), OLMo 2 (1B y 13B), Llama 3.1 (8B), Llama 3.2 (3B), Falcon 3 (7B), Phi 2 (3B) y Yi 1.5 (6B).
- Datos y Benchmarks: Evaluado en GSM8K (matemáticas de primaria), MATH (problemas matemáticos complejos), ACPBench (razonamiento sobre acción, cambio y planificación), MMLU-Pro (comprensión multiversada de alta dificultad), y tareas de traducción automática inglés-francés (WMT14) e inglés-alemán (WMT16).

**Baselines**:
- Para reducción de vocabulario:
    1. Naive Restriction: Enfoque heurístico directo que pone a cero las probabilidades de los tokens excluidos de $V \\setminus V_{sub}$ y renormaliza de forma directa.
    2. El modelo original de referencia sin reducción (Full / original).
    3. Byte-Level Reduction: Reducción exacta al espacio de 1 byte (Phan et al., 2025; Vieira et al., 2025).
- Para ensamble de modelos:
    1. Union Vocabulary (Yao et al., 2025): Extender las distribuciones asignando probabilidad cero a los tokens fuera de vocabulario.
    2. Ensamble por Naive Restriction sobre el MCV.
    3. Ensamble a nivel de bytes (1-Bytes).

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** El estudio analiza secuencias representadas en bytes (UTF-8), operando y mapeando entre tokens de vocabularios dispares $V$ y $V_{sub}$. Evalúa la eficiencia física midiendo la velocidad en bytes generados por segundo (bytes/sec).

**Métricas de compresión**: Se analiza la reducción de vocabulario limitando la longitud máxima de los tokens permitidos en bytes (evaluando sub-vocabularios restrictivos de $N = 1, 2, 4, 8$ bytes)2032.

**Métricas de costo**: Eficiencia de inferencia medida de manera directa a través de la velocidad física de generación (bytes/segundo) en hardware de GPU.

**Métricas de capacidad**: Exactitud general (% de respuestas correctas en benchmarks de razonamiento como GSM8K, MATH, ACPBench, MMLU-Pro) y calidad de traducción bilingüe medida mediante BLEU.

**Resultados principales**: 
1. Preservación matemática de la capacidad: K-LVR logra emular de manera casi perfecta el rendimiento del modelo original ("Full") sin pérdidas, incluso en sub-vocabularios sumamente pequeños (ej., en Qwen 2.5-3B, GSM8K se mantiene en ~71.19% con K-LVR reduciendo a 1, 2, 4 u 8 bytes, en contraste con el colapso absoluto a 0.00% que sufre Naive Restriction en 1 y 2 bytes).
2. Ensamble multimodelo altamente robusto: El ensamble PoE de modelos independientes con diferentes tokenizadores (Qwen 2.5-3B y Falcon 3-7B) sobre el MCV con K-LVR alcanza un 81.12% en GSM8K (superando al 71.27% y 76.65% de los modelos individuales, e impidiendo el fallo catastrófico de baselines como Union PoE que cae al 27.60% o Naive MCV PoE al 24.94%).
3. Inferencia acelerada frente a bytes: Debido a que el MCV tiene un tamaño de token promedio mayor que 1 byte, el ensamble sobre el MCV es sustancialmente más rápido que el de bytes (ej., Qwen 2.5-3B + Falcon 3-7B alcanza 33.50 bytes/seg con MCV frente a 17.03 bytes/seg del ensamble de bytes, duplicando la throughput).
4. La suficiencia de K=1: Demuestra que configurar el hiperparámetro $K=1$ en el Algoritmo 2 aproximado es suficiente para replicar con alta precisión las capacidades del modelo base, lo que minimiza el overhead de cómputo en inferencia a un nivel insignificante.

**¿Mide costo real o solamente longitud?**: Mide costo real físico. No se limita a aproximaciones analíticas de la longitud; reporta tiempos físicos reales de generación de texto medidos en bytes/segundo sobre una GPU de pruebas2631, y analiza detalladamente el número de sumandos de probabilidad y la latencia computacional agregada en función de $K$11.

**¿Evalúa razonamiento?**: Sí, evalúa el razonamiento matemático, lógico y de planificación de cadena de pensamiento (chain-of-thought) a través de los exigentes benchmarks GSM8K, MATH, ACPBench y MMLU-Pro.

**Fortalezas**:
- Establece el primer marco teórico matemáticamente exacto para reducir el vocabulario de modelos autoregresivos a sub-vocabularios arbitrarios.
- El algoritmo aproximado K-LVR es sumamente eficiente y soluciona el sobrecoste de búsqueda de coberturas.
- Permite la cooperación directa y de alta velocidad de LLMs con tokenizadores incompatibles a través del MCV, duplicando la velocidad de los ensambles de bytes.

**Limitaciones**:
- Aunque la distribución probabilística global se preserva, la decodificación codiciosa (greedy decoding) puede inducir ligeras divergencias de secuencia en la práctica si existen empates de probabilidad en la frontera de selección de tokens.
- La construcción del vocabulario común máximo (MCV) depende críticamente de la compatibilidad de normalizaciones iniciales de caracteres Unicode de los tokenizadores de origen.

**Relación con nuestro proyecto**: Se conecta estrechamente con el análisis de disparidades lingüísticas (Do All Languages Cost the Same?) y la especialización de tokenizadores (Getting the most out of your tokenizer). Nos dota de la herramienta matemática definitiva para que modelos con tokenizadores incompatibles (por ejemplo, un LLM especializado en código mediante la regex de GPT-4 frente a uno con BPE estático de Llama) colaboren de forma exacta en tiempo de inferencia mediante ensamble o destilación sin penalizar la velocidad gracias al MCV, y sin sufrir degradaciones por asimetría de tokens.

**Ideas o experimentos derivados**:
- Ensamble de SuperBPE y BPE Tradicional vía K-LVR: Diseñar un experimento de ensamble PoE entre un modelo entrenado con SuperBPE (que cruza espacios) y uno con BPE convencional, reduciendo ambos a su MCV, para evaluar si se combinan de forma sinérgica la consistencia sintáctica de las superwords y la granularidad fina de las subpalabras en benchmarks de razonamiento como MMLU.
- K-LVR para destilación multilingüe hacia un tokenizador adaptado: Utilizar K-LVR para destilar las distribuciones de probabilidad de un LLM base gigante (con vocabulario general de 128k) hacia un modelo más pequeño con un tokenizador multilingüe altamente comprimido, reduciendo temporalmente al MCV en cada paso de pérdida de Kullback-Leibler, para evaluar si se acelera la convergencia de alineación del vocabulario del alumno.

---
## Paper 16: [Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models](https://aclanthology.org/2023.emnlp-main.614.pdf)

**Referencia**: Orevaoghene Ahia, Sachin Kumar, Hila Gonen, Jungo Kasai, David R. Mortensen, Noah A. Smith, Yulia Tsvetkov. (2023). Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023), pages 9904–9923.

**Familia**: Auditoría de equidad multilingüe, análisis de disparidad socioeconómica y evaluación de tokenizadores comerciales en LLMs.

**Problema**: La falta de uniformidad en los tokenizadores de subpalabras (como BBPE) de los modelos de lenguaje modernos. Estos algoritmos provocan una fragmentación excesiva de texto en idiomas con escrituras no latinas o de bajo recurso. Esto genera una severa asimetría en los costos de consumo de APIs (los usuarios pagan más para transmitir la misma información) y disminuye el espacio disponible en la ventana de contexto de los modelos, reduciendo su rendimiento.

**Hipótesis**: Los tokenizadores de subpalabras en modelos multilingües comerciales favorecen de manera desproporcionada al inglés y otros idiomas que utilizan el alfabeto latino. Esto provoca que los hablantes de lenguas de menor representación y escrituras no latinas sufran una "doble injusticia" (double unfairness): tarifas de API significativamente más caras y un rendimiento inferior de los modelos.

**Método**:
- Análisis cuantitativo de fragmentación: Utiliza oraciones paralelas del corpus FLORES-200 en 22 idiomas con diversos sistemas de escritura para medir la longitud de secuencia promedio (tokens por oración) y controlar el mismo contenido semántico.
- Aislamiento de factores por entrenamiento controlado: Entrena tokenizadores experimentales BBPE de control sobre corpus paralelos multilingües variando el tamaño del vocabulario para aislar el efecto de la distribución de datos frente a las propiedades lingüísticas del script.
- Evaluaciones de in-context learning: Evalúa el rendimiento de los modelos en formatos de prompt pocos-ejemplos ($k$-shot) para medir cómo la fragmentación afecta la capacidad del modelo.
- Análisis socioeconómico: Realiza correlaciones y regresiones estadísticas entre la fragmentación, el costo monetario real, el rendimiento de las tareas y el Índice de Desarrollo Humano (HDI) de los países con mayor cantidad de hablantes.

**Modelos y datos**:
- Modelos: ChatGPT (gpt-3.5-turbo) de OpenAI y BLOOMZ (175B, evaluado a través de la API de Hugging Face).
- Datos: Conjunto de validación de FLORES-200 para análisis de compresión. Benchmarks multilingües de texto largo y generación: XNLI (NLI), XFACT (verificación de hechos), XLSUM (resumen) y CROSSUM.

**Baselines**:
- Comparación con el inglés (lengua con script latino de alta representación que sirve de cota inferior de fragmentación y costo).
- Comparación entre la tokenización comercial de ChatGPT (tiktoken) y la de BLOOMZ (desarrollada equilibrando datos multilingües en el preentrenamiento mediante el corpus ROOTS).
- Evaluaciones zero-shot frente a pocas demostraciones (few-shot) para aislar el beneficio de in-context learning.

**Unidad de comparación: tokens / bytes / caracteres / FLOPs:** Compara principalmente tokens de subpalabras generados e introducidos, y el costo monetario equivalente en dólares ($USD) de las llamadas a la API comercial, controlado semánticamente mediante caracteres o paralelismo lingüístico.

**Métricas de compresión**:
- Número promedio de tokens por oración paralela.
- Fertilidad (tokens promedio por palabra) y "premium" de longitud relativo al inglés.

**Métricas de costo**:
- Tarifa fija de API facturada por volumen de tokens de entrada/salida.
- Costo de ejecución experimental relativo al inglés (y opcionalmente relativo al español) en llamadas reales de prompts y generación.

**Métricas de capacidad**:
- Métricas automáticas de tareas downstream: ROUGE-L (resúmenes en XLSUM), Exact Match (EM) y F1 (en XNLI/XFACT).
- Desempeño en in-context learning en función del número de demostraciones ($k$-shots).
- Tasa de truncamiento: Porcentaje de ejemplos de prueba que no caben en la ventana de contexto máxima de 4096 tokens de ChatGPT debido a la fragmentación excesiva.

**Resultados principales**:
1. Fragmentación asimétrica extrema: Los idiomas de escrituras no latinas como el telugu, tamil o amhárico requieren hasta 5 veces más tokens para expresar exactamente el mismo significado que el inglés en ChatGPT.
2. Costo financiero dispar: El costo financiero real de resumir o verificar información en Telugu o Amhárico es hasta 4 o 5 veces superior al del inglés para una misma cantidad de significado.
3. Pérdida de in-context learning (Doble Penalización): Los idiomas con alta fragmentación agotan de forma acelerada la ventana de contexto del modelo. Esto impide a los usuarios de lenguas como el telugu incluir demostraciones few-shot ($k \ge 1$) o trunca los textos de entrada, reduciendo drásticamente la utilidad final del modelo.
4. Fuerte correlación con el subdesarrollo (HDI): Existe una correlación negativa de -0.5 entre la tasa de fragmentación de un idioma y el Índice de Desarrollo Humano (HDI) del país con mayor número de hablantes de esa lengua. Los usuarios con menor capacidad económica en países de bajos recursos pagan tarifas de API considerablemente más caras por un servicio deficiente.
5. Causas inherentes al script: Al aislar las variables entrenando tokenizadores experimentales controlados, se demuestra que la fragmentación excesiva no se debe únicamente a la disparidad de volumen de datos de preentrenamiento; las propiedades de los caracteres Unicode y la naturaleza estructural del script juegan un papel ineludible en el comportamiento de los tokenizadores BBPE.

**¿Mide costo real o solamente longitud?**: Mide coste real financiero monetario ($USD) a partir de las tarifas cobradas por volumen de tokens de las APIs comerciales, infiriendo el impacto de asequibilidad económica. No calcula consumo de energía de hardware ni FLOPs teóricos de GPU en preentrenamiento.

**¿Evalúa razonamiento?**: Sí, evalúa el razonamiento de inferencia lógica multilingüe en XNLI y la verificación de afirmaciones en XFACT.

**Fortalezas**:
- Pone de manifiesto de manera sumamente clara y con un fuerte respaldo cuantitativo un problema ético, lingüístico y económico de gran repercusión en la democratización de la IA.
- El diseño experimental con oraciones paralelas de FLORES-200 aísla de manera impecable el contenido semántico, controlando variables de confusión.
- Conceptualiza de forma brillante la noción de "doble injusticia" en el acceso a la tecnología.

**Limitaciones**:
- Al ser modelos comerciales cerrados, se desconocen los detalles de la mezcla exacta del corpus de entrenamiento y vocabulario de ChatGPT, limitando el análisis de datos de control.
- El corpus FLORES-200 está compuesto por textos traducidos profesionalmente (translationese), lo que podría diferir del lenguaje natural escrito de origen.
- Propone alternativas de diseño de políticas de precios generales (como facturar por caracteres o equilibrar datos en el tokenizador) pero no ofrece un algoritmo de tokenización multilingüe óptimo concreto.

**Relación con nuestro proyecto**: Proporciona el pilar ético y la justificación pragmática más potente de nuestra investigación. Nos demuestra que los tokenizadores de subpalabras actuales penalizan a los idiomas no latinos, motivando directamente el desarrollo de métodos de empaquetado que superen las barreras tradicionales (como SuperBPE) o arquitecturas libres de vocabulario a nivel de bytes (ByT5) y parches dinámicos latentes (BLT).

**Ideas o experimentos derivados**:
- SuperBPE multilingüe contra la fragmentación: Entrenar un modelo SuperBPE (que aprende superpalabras cruzando espacios) en un corpus multilingüe y evaluar si disminuye la asimetría de tokens y el costo financiero de las lenguas romances o no latinas en comparación con BPE tradicional.
- Evaluación de Paridad de Inferencia con BLT: Utilizar un modelo BLT (que agrupa bytes dinámicamente mediante parches latentes de entropía) y comprobar si las diferencias en GFLOPs y número de parches por significado semántico entre idiomas se reducen, alcanzando una paridad de costo real que rompa con la correlación negativa con el HDI.

---

## Matriz de Síntesis Comparativa 

Esto te permitirá demostrar con rigor científico que los resultados de la literatura de NLP no siempre son directamente comparables, ya que lo que un estudio considera "óptimo" bajo un control de tokens puede ser ineficiente bajo un control de FLOPs o bytes reales.

| Paper (Fuente) | Método | Compresión | Costo real | Calidad | Razonamiento | Presupuesto controlado | Principal limitación |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Paper 1**: *Between words and characters*  | Revisión sistemática / Taxonomía histórica  | Analítica  | No  | No  | No  | **Ninguna** (Art. de revisión)  | Carece de experimentos empíricos propios o propuestas de algoritmos nuevos . |
| **Paper 2**: *Neural Machine Translation of Rare Words*  | Subwords (Byte Pair Encoding - BPE para NLP)  | Sí  | No  | Sí  | No  | **Datos observados** (Pares de oraciones WMT) y tamaño de vocabulario . | La segmentación estadística por frecuencia no garantiza coherencia morfo-semántica lingüística . |
| **Paper 3**: *SentencePiece*  | Subwords (BPE/Unigram) directo de raw text sin pre-tokenizar  | Parcial (Lossless/Reversible) (No es el objetivo principal)  | Solo tokenizador (Tiempo CPU de segmentación)  | Sí  | No  | **Vocabulario** (8k/16k) y **Datos observados** (KFTT) . | Normalizaciones Unicode severas (NFKC) pueden destruir sintaxis técnica o de programación . |
| **Paper 4**: *Tokenizer Choice For LLM Training*  | Ablación sistemática de librerías y algoritmos de subpalabras  | Sí  | Sí (GFLOPs teóricos por palabra)  | Sí  | Sí  | **Cantidad de parámetros** (2.6B), **Datos observados** (70B palabras/52B tokens) y arquitectura . | Limitado por costos de cómputo a evaluaciones zero-shot y no optimiza hiperparámetros individuales por run . |
| **Paper 5**: *Tokenization Is More Than Compression*  | PATHPIECE (PATHPIECE busca el camino mínimo sobre un DAG de posibles segmentaciones, no un "DAG de embeddings")  | Sí  | No  | Sí  | Sí  | **Tokens** (200B tokens preentrenados) y **Cantidad de parámetros** (350M a 2.4B) . | Restringido únicamente al idioma inglés y evaluaciones basadas en opción múltiple . |
| **Paper 6**: *Getting the most out of your tokenizer*  | Especialización y cambio de tokenizador en preentrenamiento continuo  | Sí  | Sí (Inference wall-clock time y KV cache en GPU)  | Sí  | Sí  | **Tokens** (500B tokens preentrenados) y **Cantidad de parámetros** (1.5B y 7B) . | Requiere un volumen muy grande de tokens (>50B) para reajustar embeddings sin mermar rendimiento . |
| **Paper 7**: *Scaling Laws with Vocabulary*  | Leyes de escala conjuntas de embeddings, datos e IsoFLOPs  | Sí  | Sí (FLOPs teóricos de cómputo y decodificación)  | Sí  | Sí  | **FLOPs** (Presupuestos de FLOPs físicos) y **Caracteres o bytes** (Datos normalizados H) . | El ajuste empírico se realiza en modelos pequeños (<1.1B) y se extrapola matemáticamente a gran escala . |
| **Paper 8**: *How Much is Enough?*  | Análisis de estabilidad de vocabularios escalando corpus de entrenamiento  | Sí  | No  | No  | No  | **Tamaño de vocabulario** (40k-256k) y **Datos observados** (Pile/RedPajama) . | Es una evaluación puramente intrínseca; no preentrena LLMs para validar la hipótesis extrínsecamente . |
| **Paper 9**: *ByT5*  | Bytes puros UTF-8 con codificador/decodificador asimétrico  | No  | Sí (Einsum FLOPs, secuencias/seg en TPUv3 y test)  | Sí  | Sí  | **Cantidad de parámetros** (emparejados) y **FLOPs** de preentrenamiento . | Inferencia autoregresiva extremadamente lenta (hasta 10 veces más lenta) y ventana de contexto útil reducida . |
| **Paper 10**: *CANINE*  | Hashing de caracteres, atención local y downsampling convolucional  | Parcial  | Sí (Ejemplos/seg en preentrenamiento Cloud TPUv3)  | Sí  | Sí  | **Cantidad de parámetros** (Fine-tuning matched) y **Tokens** (Secuencia downsampleada) . | Arquitectura estrictamente *Encoder-only*; incapaz de realizar generación autorregresiva de texto . |
| **Paper 11**: *MEGABYTE*  | Arquitectura de bytes multiescala (Global en parches fijos, Local en bytes)  | No  | Sí (FLOPs teóricos y wall-clock speed de autoregresión)  | Sí  | No  | **FLOPs** (Tiempo de actualización por paso) y **Caracteres o bytes** (80B/400B bytes) . | Los parches rígidos de tamaño fijo degradan la precisión al final del parche (exige costoso sliding window) . |
| **Paper 12**: *Byte Latent Transformer (BLT)*  | Parches latentes dinámicos de tamaño variable basados en entropía de bytes  | Sí  | Sí (Inference FLOPs/byte, FlexAttention, preentrenamiento)  | Sí  | Sí  | **FLOPs** (FLOPs de entrenamiento fijos) y **Cantidad de parámetros** del latent transformer . | Demanda un modelo de entropía auxiliar de 100M corriendo en paralelo; wall-clock en GPU requiere mayor optimización . |
| **Paper 13**: *SuperBPE*  | Currículo de pretokenización (Fase 1: subpalabras; Fase 2: superpalabras cruzando espacios)  | Sí  | Sí (FLOPs de entrenamiento e inferencia/byte)  | Sí  | Sí  | **FLOPs** (FLOPs de entrenamiento fijos), **Cantidad de parámetros** (8B/11B) y **Vocabulario** (200k) . | Alta huella de memoria/CPU al entrenar el tokenizador sin espacios; validado principalmente en inglés . |
| **Paper 14**: *Retrofitting LLMs*  | Hiperredes para embeddings dinámicos (prefilling/scoring) y ScaNN para decodificación  | Sí  | Sí (Inference FLOPs/muestra y sobrecoste HN% en GPU 4096)  | Sí  | Sí  | **Cantidad de parámetros** (Mistral-7B/XLM-R congelados) e inferencia . | Dependencia absoluta de la existencia de una hiperred preentrenada de alta calidad para la arquitectura base . |
| **Paper 15**: *Lossless Vocabulary Reduction*  | Reducción top-K (K-LVR) para mapear distribuciones a sub-vocabularios o MCV común  | Reducción/conversión del vocabulario  | Sí (Velocidad física de generación en GPU en bytes/segundo)  | Sí  | Sí  | **Distribución de probabilidad de salida** (preservada exactamente) y **Modelos de producción** . | Pequeñas inconsistencias en greedy decoding ante empates de probabilidad; sensible a diferencias de normalización . |
| **Paper 16**: *Do All Languages Cost the Same?*  | Auditoría de fragmentación de BBPE comercial en lenguas no latinas  | Sí  | Sí (Costo monetario real en \$USD cobrado por OpenAI API)  | Sí  | Sí  | **Caracteres o bytes** (Frases paralelas de FLORES-200 para el mismo contenido semántico) . | Modelo cerrado (ChatGPT) impide auditar los datos de preentrenamiento; usa corpus traducido (*translationese*) . |

