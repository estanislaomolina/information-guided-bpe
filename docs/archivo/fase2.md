# Fase 2: Definición de costo y equivalencia

## Objetivo de la fase

Fijar, antes de implementar el método propuesto o entrenar cualquier baseline, qué se entiende por "costo real" y por "equivalencia de desempeño", con reglas operacionales verificables y un alcance realizable en 12 semanas part-time con acceso variable a una sola RTX 4090. Esta versión corrige los puntos pendientes de la v5: la regla de selección del método propuesto (que exigía equivalencia en una capacidad no evaluada durante la exploración), el límite de GiB-épocas necesario para que el benchmark de la semana 1 sea numéricamente verificable, la circularidad en la habilitación de 150M, y el pareo temporal de las mediciones de latencia.

## Pregunta que debe responder el experimento principal

> ¿El método propuesto reduce al menos un 10% el costo de prefill por byte respecto de BPE, sin exceder los márgenes predefinidos de no inferioridad en modelado de lenguaje, sintaxis y reversión de strings?

(Se reemplaza "sin degradar significativamente" por "sin exceder los márgenes predefinidos de no inferioridad": "significativamente" sugiere un test de diferencia convencional, precisamente lo que este protocolo evita al usar no inferioridad unilateral.)

## Recursos de cómputo disponibles y su rol

| Recurso | Especificación | Rol en el proyecto |
| --- | --- | --- |
| NVIDIA RTX 4090 (facultad) | 24 GB VRAM, acceso por turnos variables con posibilidad de sobreturnos | Entrenamiento de baselines y método propuesto, medición de latencia real y GPU-horas |
| Google Cloud (créditos) | USD 50 otorgados por la universidad | Pruebas breves puntuales; no se asume que resuelva una carencia importante de horas |
| Laptop Lenovo (sin GPU dedicada) | CPU i7-13620H, 16 GB RAM | Desarrollo y debugging del pipeline, entrenamiento de tokenizadores (CPU), pruebas de scripts de evaluación |

## 0. Comprobación de throughput y presupuesto de GPU-horas (semana 1)

### 0.1. Benchmarks de throughput por escala candidata

| Escala | Pasos de prueba |
| --- | --- |
| 50M | 300–500 |
| 100M | 300–500 |

150M no se mide en esta etapa como candidata por defecto (ver 0.3 para la condición que la habilita).

### 0.2. Límite de GiB-épocas por configuración (necesario para que el presupuesto sea calculable)

El presupuesto total depende de $(B_{\text{corpus}} \cdot N_{\text{épocas}})$, que todavía no están fijados en valores exactos. Sin un límite explícito, el benchmark de la semana 1 no puede estimar el tiempo total con precisión. Se fija un tope, no el corpus exacto:

> El experimento principal tiene un presupuesto máximo de \(B_{\max}\) GiB-épocas por configuración. El tamaño definitivo del corpus y el número de épocas se eligen de modo que su producto no exceda ese presupuesto:
> $$B_{\text{train}} \times E \le B_{\max}$$

\(B_{\max}\) se deriva del benchmark de throughput y de las horas de GPU disponibles para pretraining:

$$
B_{\max} = \frac{T_{\text{disponible para pretraining}} \cdot \text{throughput}}{N_{\text{corridas}}}
$$

Se prefiere **más bytes y menos épocas** frente a repetir muchas veces un corpus pequeño, salvo que la disponibilidad de datos imponga lo contrario. Este cálculo se completa al finalizar la semana 1, junto con el resto del benchmark de throughput — no antes, pero tampoco después.

### 0.3. Presupuesto total en GPU-horas (cubre todo el trabajo, no solo pretraining)

$$
T_{\text{proyecto}} = T_{\text{pretraining}} + T_{\text{simbólico}} + T_{\text{evaluación}} + T_{\text{pilotos}}
\qquad
T_{\text{reservado}} = 1.3 \cdot T_{\text{proyecto}}
$$

| Categoría | Horas reservadas (ilustrativo) |
| --- | --- |
| Benchmark y depuración | 10 |
| Corridas exploratorias | 40–50 |
| Semillas adicionales de finalistas | 30–40 |
| Evaluación y tarea simbólica (solo finalistas) | 15 |
| Reserva ante fallos | 25 |
| **Total** | **~120–150** |

### 0.4. Regla de escala (150M sin circularidad)

> - Menos de 80 GPU-horas: 50M, cuatro candidatos exploratorios, sin Unigram.
> - 80–140 GPU-horas: 100M, cuatro candidatos exploratorios.
> - **Más de 140 GPU-horas**: se habilita primero un **benchmark adicional de 300–500 pasos con 150M**. Solo si esa medición confirma que el presupuesto completo (sección 0.3) cabe con un 30% de reserva, se habilita 150M como escala del experimento principal; de lo contrario, se usa 100M con Unigram incluido.

100M se mantiene como escala preferida en todos los casos; 150M nunca se adopta solo porque sea técnicamente posible, sino porque el benchmark condicional lo confirma numéricamente.

## 1. Configuraciones: presupuesto mínimo obligatorio + extensión condicional

**Núcleo obligatorio**: BPE (16K, 32K) y método propuesto (16K, 32K) — 4 configuraciones exploratorias, 1 semilla cada una, más 3 semillas completas para cada uno de los dos finalistas (reutilizando la semilla exploratoria):

$$
4 + 2 + 2 = 8 \text{ entrenamientos principales obligatorios}
$$

**Extensión condicional** (según la regla de la sección 0.4): Unigram en 16K, sumando 1 configuración exploratoria (9 entrenamientos totales con esa extensión). BBPE queda eliminado del entrenamiento principal en todos los escenarios.

## 2. Costo: normalizado por byte de texto (sin cambios)

| Métrica | Unidad | Medido / Teórico |
| --- | --- | --- |
| Costo de tokenización | ms/KiB de texto | Medido (CPU, laptop) |
| Bytes por token, tokens por documento | conteo directo | Medido |
| Longitud de secuencia (media y percentiles) | tokens | Medido |
| FLOPs del modelo | FLOPs/byte | Teórico |
| Parámetros totales, embeddings+softmax vs. cuerpo | conteo | Medido |
| Latencia de prefill | ms/KiB | Medido (4090) |
| Throughput de prefill | bytes/s | Medido (4090) |
| Latencia de decode | bytes generados/s | Medido (4090) |
| GPU-horas de entrenamiento | GPU-horas por GiB de texto entrenado | Medido (4090) |
| Memoria GPU máxima | GiB, bajo escenarios de entrada predefinidos | Medido (4090) |

## 3. Métrica primaria de costo: umbral del 10% congelado

> **Objetivo mínimo (hipótesis primaria), congelado**: 10% de reducción en prefill (ms/KiB) respecto del baseline principal, condición primaria de 2 KiB y batch 1. No se modifica tras observar la compresión real del método en el piloto.
> **Objetivo fuerte**: 15%, reportado como resultado adicional.

La compresión observada en el corpus piloto (\(r_N\)) se usa exclusivamente para evaluar viabilidad mecánica (detener o rediseñar temprano si es demasiado baja), nunca para recalibrar el umbral del 10%.

$$
R_L = \frac{\operatorname{mediana}(L_{\text{propuesto}})}{\operatorname{mediana}(L_{\text{BPE}})}
$$

> **Regla de éxito de costo**: éxito si el límite superior del IC95% de \(R_L\) es menor que 0.90. Un límite superior menor que 0.85 se reporta como resultado fuerte adicional.

**Restricciones secundarias**: decode con límite inferior del IC95% de \(D_{\text{propuesto}}/D_{\text{BPE}}\) sobre 0.95; memoria máxima con mediciones repetidas y allocator controlado.

### Escenarios de medición de latencia (congelados, con pareo temporal)

- Condición primaria: 2 KiB, batch 1. Secundarias de sensibilidad: 512 B y 8 KiB.
- 20 warm-ups y 100 repeticiones por configuración; mediana, p5 y p95.
- **Las repeticiones se alternan entre configuraciones** en bloques (BPE, método, método, BPE, y así sucesivamente), en vez de medir primero toda una configuración y después la otra, para producir una comparación temporalmente pareada y evitar que temperatura, frecuencia de GPU o procesos externos favorezcan sistemáticamente a la configuración medida primero. Se registra el estado térmico/de frecuencia de la GPU y se evita medir mientras corren otros procesos.
- Precisión, compilación y versión de software fijadas y documentadas; sincronización CUDA explícita.
- Decode: generación determinista hasta alcanzar al menos 512 bytes UTF-8, con manejo explícito de EOS temprano y truncamiento por contexto.

## 4. Régimen de entrenamiento y selección de baseline/método propuesto

- `data-matched`: misma secuencia de bytes y mismos splits documentales; sin descarte dependiente del tokenizador; batch efectivo por número de secuencias; scheduler por fracción del corpus recorrido; sujeto al límite de GiB-épocas de la sección 0.2.
- Se congela: backbone, dimensión oculta y capas, longitud contextual, optimizador y scheduler, criterio de parada, precisión numérica, pesos compartidos (tied).
- *Compute-matched*: trabajo futuro, salvo presupuesto sobrante.
- **Baseline principal**: BPE con mejor BPB de validación entre 16K/32K.

**Selección del método propuesto (corregida)**: dado que reversión de strings solo se evalúa sobre los finalistas ya congelados (sección 5), no puede exigirse equivalencia en las tres capacidades críticas durante la selección. La regla correcta es:

> La configuración del método propuesto se selecciona mediante **BPB de validación**. **BLiMP se usa como condición de descarte**: Una configuración se descarta durante la exploración si su accuracy de BLiMP en validación cae más de 2 puntos porcentuales respecto del BPE candidato correspondiente. Esta regla funciona únicamente como filtro exploratorio; la prueba formal de no inferioridad se realiza sobre test entre los finalistas.

Es decir: BPB selecciona, BLiMP evita seleccionar una configuración claramente degradada, y reversión permanece completamente fuera del proceso de selección. El conjunto de test se abre una sola vez, para los dos finalistas ya congelados.

## 5. Capacidades: tres condiciones críticas, evaluación completa solo en finalistas

> **Tarea simbólica primaria (fija): reversión de strings.** Depende directamente de la segmentación y el orden de caracteres, tiene respuesta exacta inequívoca, permite controlar longitud y alfabeto, permite evaluar generalización a secuencias más largas, y no introduce semántica ni conocimiento externo (a diferencia de la suma, que mezcla representación numérica, aprendizaje algorítmico y tokenización).

**Capacidades críticas** (ninguna se compensa con otra; evaluadas con su margen formal solo en la comparación final entre finalistas):

| Familia | Estadístico | Margen |
| --- | --- | --- |
| Modelado de lenguaje | BPB | 1% relativo |
| BLiMP | accuracy sobre minimal pairs | 2 pp |
| Reversión de strings | exact match | 3 pp |

**Capacidades secundarias** (opcionales, no bloqueantes): conteo de caracteres, SST-2 (linear probe).

**Eliminadas del proyecto**: suma y comparación de longitudes.

### Alcance de la evaluación: exploración vs. finalistas

- **Exploración** (los 4–5 candidatos): solo BPB (selección) y BLiMP (descarte). Sin linear probes ni tareas supervisadas.
- **Finalistas únicamente** (los 2 candidatos congelados, con sus 3 semillas): evaluación completa — BPB, BLiMP, reversión de strings con margen formal de no inferioridad, y las secundarias opcionales si el tiempo lo permite. Máximo predefinido de horas de GPU por modelo para el entrenamiento supervisado de reversión, fijado con el presupuesto real de la sección 0.3.

## 6. Operacionalización de tareas (sin cambios)

- **BPB**: corpus exacto fijado, manejo explícito de BOS/EOS, agregación del NLL documentada.
- **BLiMP**: comparación zero-shot de log-probabilidad entre los dos miembros de cada minimal pair.
- **Reversión de strings**: entrenamiento supervisado dedicado, mismo número de ejemplos y actualizaciones para los dos finalistas; se reporta generalización dentro y fuera de rango.
- **SST-2** (si se conserva): linear probe sobre el estado oculto del último token de la capa final.

## 7. Estadística: no inferioridad unilateral

$$
H_0: \Delta Q \le -\epsilon \qquad H_1: \Delta Q > -\epsilon
$$

Mismas tres semillas para baseline y método propuesto, formando pares; bootstrap pareado por documento (BPB) o por ejemplo (BLiMP, reversión) dentro de cada semilla; intervalo de confianza del 95% sobre la diferencia o razón; prueba de no inferioridad unilateral con el margen de cada familia crítica.

> **Regla de conjunción**: éxito de la hipótesis principal solo si (a) la condición primaria de costo (sección 3) se cumple, y (b) las tres capacidades críticas (sección 5) pasan su prueba de no inferioridad, evaluadas exclusivamente sobre los finalistas. Ninguna capacidad crítica se compensa con otra ni con las secundarias.

Análisis de potencia tras el piloto (Fase 6). Si tres semillas son insuficientes: aumentar semillas, ampliar el conjunto de evaluación, o reconocer potencia insuficiente — nunca ampliar ε.

## Escala final y cronograma

- Escala preferida: 100M, con fallback automático a 50M o habilitación condicional de 150M según la regla de la sección 0.4.
- Piloto de pipeline: 10M–50M parámetros, 1 semilla exploratoria.
- Idioma: inglés.

## Limitaciones de las decisiones de esta fase

- El núcleo obligatorio compara solo contra BPE; Unigram es extensión condicional al presupuesto y BBPE queda eliminado del entrenamiento principal.
- La escala final depende de un presupuesto de GPU-horas y un límite de GiB-épocas estimados con cifras ilustrativas hasta contar con datos reales de la semana 1.
- Solo una tarea simbólica (reversión) es crítica; conteo y SST-2 quedan como evidencia secundaria, y suma/comparación de longitudes se eliminan del alcance.
- BLiMP actúa como filtro de descarte durante la selección, no como prueba formal de no inferioridad en esa etapa; el margen formal de BLiMP solo se aplica en la comparación final entre finalistas.
- *Compute-matched* queda como trabajo futuro.
- Con tres semillas, la potencia estadística puede seguir siendo limitada; se evalúa formalmente tras el piloto.
- El umbral de costo del 10% es fijo por diseño; el piloto solo puede indicar que el método carece de viabilidad mecánica suficiente, no ajustar el criterio de éxito.
- No se mide energía consumida ni costo comercial de API; FLOPs/byte es analítico, no medido por hardware.