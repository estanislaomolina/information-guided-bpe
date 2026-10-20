## Título tentativo

**Tokenización costo-eficiente para modelos de lenguaje: reducción del costo computacional preservando capacidades lingüísticas y de razonamiento**

En inglés:

**Cost-Efficient Tokenization for Language Models: Reducing Computational Cost While Preserving Linguistic and Reasoning Capabilities**

## Objetivo general

Diseñar y evaluar un método de tokenización que reduzca el costo real de entrenamiento e inferencia de modelos de lenguaje, manteniendo un desempeño equivalente al de tokenizadores convencionales en tareas de comprensión, generación y razonamiento.

## Objetivos específicos

1. Analizar cómo el algoritmo de tokenización y el tamaño del vocabulario afectan:

   * longitud de secuencia;
   * cantidad de parámetros;
   * memoria;
   * latencia;
   * FLOPs;
   * calidad del modelo.

2. Construir baselines con tokenizadores convencionales:

   * BPE;
   * Unigram;
   * byte-level BPE;
   * opcionalmente caracteres o bytes.

3. Diseñar un tokenizador costo-eficiente que seleccione unidades según el ahorro computacional esperado y su utilidad para el aprendizaje.

4. Entrenar modelos pequeños equivalentes controlando arquitectura, datos y presupuesto computacional.

5. Evaluar si la reducción de costo mantiene las capacidades lingüísticas y de razonamiento dentro de un margen previamente definido.

6. Analizar qué tipos de texto y tareas se benefician o se perjudican con una mayor compresión.

## Pregunta de investigación principal

> ¿Es posible diseñar un método de tokenización que reduzca significativamente el costo real de entrenamiento e inferencia de un modelo de lenguaje sin degradar sustancialmente sus capacidades lingüísticas y de razonamiento?

### Preguntas secundarias

1. ¿Qué relación existe entre compresión del texto, tamaño del vocabulario y costo real de inferencia?
2. ¿Menos tokens siempre producen menor latencia y menor uso de memoria?
3. ¿Qué tipos de tokens permiten comprimir texto sin afectar el aprendizaje?
4. ¿Qué capacidades son más sensibles a la tokenización?
5. ¿Existe una configuración que domine a BPE y Unigram en la frontera costo-calidad?
6. ¿Los resultados se mantienen ante diferentes dominios, longitudes y niveles de ruido?

## Hipótesis principal

> Un tokenizador que optimice conjuntamente la longitud de las secuencias, el tamaño del vocabulario y la utilidad estadística de sus tokens puede reducir el costo real de inferencia respecto de BPE, manteniendo el desempeño del modelo dentro de un margen de equivalencia.

Formalmente:

$[
C(T_{\text{propuesto}},M)
<
C(T_{\text{baseline}},M)
]$

sujeto a:

$[
Q(T_{\text{propuesto}},M)
\geq
Q(T_{\text{baseline}},M)-\epsilon
]
$
donde:

* (T) es el tokenizador;
* (M) es el modelo;
* (C) representa el costo real;
* (Q) representa el desempeño agregado;
* (\epsilon) es el margen máximo de degradación aceptable.

Inicialmente, podría fijarse:

$[
\epsilon = 1% \text{ o } 2%
]$

y buscar una reducción de costo de al menos:

$[
15%-20%
]$

Estos valores podrán ajustarse después de los experimentos piloto.

### Hipótesis secundarias

* **H1:** Reducir la longitud de las secuencias disminuye el costo del Transformer, pero el beneficio presenta rendimientos decrecientes debido al crecimiento del vocabulario.
* **H2:** Los vocabularios construidos únicamente según frecuencia no producen la mejor relación entre costo y calidad.
* **H3:** Los tokens muy largos y poco frecuentes comprimen texto, pero son más difíciles de aprender y pueden perjudicar la generalización.
* **H4:** Una función de selección sensible al costo produce una mejor frontera costo-calidad que BPE y Unigram.
* **H5:** Las tareas de razonamiento simbólico y manipulación de caracteres son más sensibles a la tokenización que la clasificación semántica.
* **H6:** Una tokenización con fallback a bytes mejora la robustez ante palabras desconocidas, errores y texto fuera de distribución.

# Proceso de trabajo

## Fase 1: Survey y definición del problema

### Objetivo

Comprender el estado del arte y establecer qué significa “tokenización eficiente”.

### Temas del survey

* BPE, WordPiece y Unigram.
* Tokenización por caracteres y bytes.
* Modelos tokenizer-free.
* Tokenización estática y dinámica.
* Adaptación de vocabulario.
* Relación entre vocabulario y embeddings.
* Compresión y longitud de secuencia.
* Robustez multilingüe y fuera de distribución.
* Evaluación costo-calidad.
* Tokenización adaptativa y latent patches.

### Entregable

Una taxonomía como la siguiente:

| Familia        | Unidad básica                       | Ventaja                     | Desventaja                       |
| -------------- | ----------------------------------- | --------------------------- | -------------------------------- |
| BPE            | Subwords frecuentes                 | Simple y eficiente          | No optimiza costo real           |
| Unigram        | Subwords probabilísticos            | Segmentación flexible       | Mayor complejidad                |
| Byte-level BPE | Bytes y subwords                    | Cobertura completa          | Puede producir secuencias largas |
| Caracteres     | Caracteres Unicode                  | Sin vocabulario desconocido | Mucha longitud                   |
| Bytes          | 256 símbolos                        | Universal y robusto         | Secuencias muy largas            |
| Dinámicos      | Segmentos dependientes del contexto | Cómputo adaptable           | Implementación compleja          |

## Fase 2: Definir costo y equivalencia

Antes de implementar el método, deben fijarse las métricas.

### Métricas de costo

* Tokens por documento.
* Tokens por palabra.
* Bytes por token.
* Longitud media y percentiles de secuencia.
* Latencia de prefill.
* Latencia de generación.
* Tokens o bytes por segundo.
* Memoria máxima de GPU.
* FLOPs estimados.
* Cantidad total de parámetros.
* Parámetros de embeddings y salida.
* Tiempo de entrenamiento.
* Energía consumida, si puede medirse.

### Métricas de capacidad

* Perplexity o bits por byte.
* Comprensión de texto.
* Clasificación semántica.
* Preguntas y respuestas.
* Razonamiento aritmético.
* Razonamiento lógico.
* Robustez ante ruido.
* Generalización fuera de dominio.
* Calidad de generación.

Para comparar tokenizadores distintos, **bits por byte** puede ser más justo que perplexity por token, porque el significado de “un token” cambia entre métodos.

### Regla de equivalencia

El nuevo método será considerado equivalente si:

* ninguna familia crítica de tareas cae más de un margen ($\epsilon$);
* la diferencia promedio está dentro del intervalo de equivalencia;
* la reducción de costo es estadística y operacionalmente significativa.

No conviene compensar una gran pérdida en razonamiento con una pequeña mejora en clasificación.

## Fase 3: Preparar el corpus

El corpus debe contener:

* texto formal;
* texto conversacional;
* documentos largos;
* números y operaciones;
* nombres propios;
* código, si forma parte del alcance;
* errores y caracteres inusuales;
* diferentes variedades lingüísticas.

Divisiones:

* entrenamiento;
* validación;
* prueba in-domain;
* prueba out-of-domain;
* prueba con perturbaciones.

Todos los tokenizadores y modelos deben usar exactamente las mismas divisiones.

## Fase 4: Construir los baselines

Entrenar, como mínimo:

* BPE;
* Unigram;
* byte-level BPE.

Configuraciones recomendadas:

| Tokenizador      | Vocabularios              |
| ---------------- | ------------------------- |
| BPE              | 8K, 16K y 32K             |
| Unigram          | 8K, 16K y 32K             |
| Byte-level BPE   | 8K, 16K y 32K             |
| Método propuesto | Presupuestos equivalentes |

Esto permite separar el efecto del algoritmo del efecto del tamaño del vocabulario.

## Fase 5: Desarrollar el método propuesto

Una primera versión viable sería modificar el criterio de selección de tokens.

En vez de seleccionar una unión solamente por frecuencia, asignar una utilidad:

$
U(t)=
\alpha R(t)
+\beta F(t)
+\delta G(t)
-\gamma P(t)
-\lambda V(t)
$

donde:

* $(R(t))$: reducción esperada de longitud;
* $(F(t))$: frecuencia;
* $(G(t))$: diversidad de contextos;
* $(P(t))$: penalización por rareza o sobreespecialización;
* $(V(t))$: costo de agregar el token al vocabulario;
* $(\alpha,\beta,\delta,\gamma,\lambda)$: hiperparámetros.

Un token se incorpora si su ahorro esperado compensa su costo.

### Primera implementación

Comenzaría por una variante estática:

1. Generar candidatos con BPE.
2. Calcular frecuencia y reducción de secuencia.
3. Medir diversidad contextual.
4. Penalizar tokens raros o demasiado específicos.
5. Estimar el costo adicional en embeddings y softmax.
6. Seleccionar el vocabulario con mayor utilidad total.
7. Mantener fallback a bytes para cobertura completa.

La tokenización dinámica puede quedar como extensión si hay tiempo.

## Fase 6: Experimentos piloto

Antes del entrenamiento principal:

* usar un corpus reducido;
* entrenar modelos de 10M–50M parámetros;
* ejecutar pocas configuraciones;
* comprobar que el pipeline completo funciona;
* estimar tiempos y memoria;
* descartar configuraciones claramente inferiores.

El piloto debería responder:

* ¿El método realmente reduce secuencias?
* ¿El vocabulario crece demasiado?
* ¿Existe ahorro real de latencia?
* ¿El modelo aprende normalmente?
* ¿Las métricas elegidas son comparables?

## Fase 7: Entrenamiento controlado

Entrenar modelos idénticos cambiando únicamente el tokenizador.

Variables controladas:

* arquitectura;
* dimensión oculta;
* cantidad de capas;
* datos;
* optimizador;
* learning rate;
* hardware;
* precisión numérica;
* semillas;
* presupuesto computacional.

La comparación principal debería fijar FLOPs o cantidad de bytes observados. Fijar únicamente la cantidad de tokens favorecería artificialmente a algunos tokenizadores.

Si el presupuesto lo permite:

* modelo pequeño: aproximadamente 50M;
* modelo mediano: aproximadamente 150M–300M;
* tres semillas para las configuraciones principales.

## Fase 8: Evaluación

### Evaluación intrínseca

* Compresión.
* Fertility.
* Bits por byte.
* Fragmentación.
* Cobertura.
* Velocidad del tokenizador.

### Evaluación de capacidades

Usar conjuntos separados para:

* semántica;
* conocimiento;
* razonamiento;
* generación;
* robustez;
* contexto largo.

### Evaluación de eficiencia

Medir por separado:

* prefill;
* decode;
* batch pequeño;
* batch grande;
* secuencias cortas;
* secuencias largas;
* CPU y GPU, si es posible.

## Fase 9: Ablations

Como mínimo:

1. Sin penalización por tokens raros.
2. Sin diversidad contextual.
3. Sin costo de vocabulario.
4. Sin fallback a bytes.
5. Distintos tamaños de vocabulario.
6. Distintos pesos de la función de utilidad.
7. Distintos tamaños de corpus para entrenar el tokenizador.

Estas pruebas mostrarán cuál es la causa real de la mejora.

## Fase 10: Análisis estadístico

* Reportar media y desviación entre semillas.
* Usar intervalos de confianza.
* Realizar pruebas de equivalencia, no solo buscar diferencias no significativas.
* Mostrar resultados por familia de tareas.
* Construir una frontera de Pareto costo-calidad.

El gráfico principal tendría:

* eje X: costo real;
* eje Y: desempeño agregado;
* cada punto: algoritmo y tamaño de vocabulario.

El método será exitoso si aparece por encima y a la izquierda de los baselines.

## Fase 11: Limitaciones

El paper debería reconocer:

* experimentos realizados a escala pequeña;
* posible falta de transferencia a modelos con miles de millones de parámetros;
* dependencia del corpus y del idioma;
* dificultad para definir una medida universal de capacidad;
* diferencias entre costo teórico y velocidad real en hardware;
* costo de migrar modelos ya entrenados;
* imposibilidad de concluir que se preserva toda forma de “inteligencia”.

## Fase 12: Entregables

### Survey temprano

* Taxonomía de métodos.
* Estado del arte.
* Métricas utilizadas.
* Problemas abiertos.
* Posición del proyecto dentro de la literatura.

### Paper ACL

1. Abstract.
2. Introduction.
3. Related Work.
4. Method.
5. Experimental Setup.
6. Results.
7. Analysis and Ablations.
8. Limitations.
9. Conclusion.

### Repositorio

* Código del tokenizador.
* Configuraciones.
* Scripts de entrenamiento.
* Scripts de evaluación.
* Datos o instrucciones para reproducirlos.
* Seeds y dependencias.
* Resultados sin procesar.
* README.
* Licencia.
* Instrucciones para reproducir tablas y gráficos.

## Cronograma sugerido de 12 semanas

| Semana | Actividad                                 |
| -----: | ----------------------------------------- |
|    1–2 | Survey y formulación definitiva           |
|      3 | Corpus, métricas y baselines              |
|      4 | Implementación del pipeline               |
|      5 | Desarrollo del método                     |
|      6 | Experimentos piloto                       |
|    7–8 | Entrenamientos principales                |
|      9 | Evaluaciones y benchmarks                 |
|     10 | Ablations y análisis estadístico          |
|     11 | Escritura del paper                       |
|     12 | Reproducibilidad, revisión y presentación |

El alcance mínimo exitoso sería demostrar una mejora sobre BPE y Unigram con un modelo pequeño, medición de costo real, varias familias de capacidades y al menos tres ablations. La aplicación a APIs comerciales debe presentarse como motivación y trabajo futuro, salvo que puedan demostrar transferencia sobre un modelo preentrenado.
La entrada codificada más lo que ya se generó

idea luciano:

ir a los viejos papers de tokenizacion y compapara embeddings con esa tokeniazcion y compaprar las tareas. 