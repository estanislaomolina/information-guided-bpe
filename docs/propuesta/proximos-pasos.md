# Próximos pasos

Lista operativa derivada del PDF. Ninguna casilla representa trabajo ya realizado.

## 1. Especificar el piloto

- [ ] Fijar versión y fuentes de Dolma, disponibilidad y condiciones de uso; documentar las fuentes retenidas.
- [ ] Fijar tamaño de muestra, particiones, agrupación documental, deduplicación y semillas. Revisar las ideas reutilizables de `docs/archivo/fase3.md` sin asumir sus cuotas ni exclusiones como vigentes.
- [ ] Definir pretokenización, representación en bytes, tokens especiales, codificación, desempates y política de solapamientos, idénticos entre las variantes controladas de BPE.
- [ ] Definir el modelo de n-gramas de bytes: orden, suavizado, tratamiento de fronteras, herramienta y partición en dos mitades sin fuga entre grupos documentales.
- [ ] Precisar el promedio por tipo y el manejo de tipos o posiciones sin observaciones en alguna mitad.
- [ ] Definir métrica de dispersión, grupos documentales y actualización eficiente de estadísticas.
- [ ] Fijar candidatos de α y criterio de selección usando solo entrenamiento y desarrollo.
- [ ] Definir el cálculo de información en textos no vistos y la comparación con sorpresa por ocurrencia.

## 2. Implementar y validar tokenizadores

- [ ] Preparar entorno y dependencias reproducibles junto con el primer código.
- [ ] Implementar BPE y BPE-A con trazas de fusiones.
- [ ] Verificar ahorro sin superposición con casos como `aaaa`.
- [ ] Verificar que el objetivo incremental coincide con recalcular el coeficiente de variación completo sobre ejemplos pequeños.
- [ ] Verificar reversibilidad de la codificación, determinismo y ausencia de cruces de fronteras de pretokenización.
- [ ] Agregar información, dispersión y control aleatorio; integrar ByteSpan para el piloto.
- [ ] Medir tiempo y memoria en una muestra pequeña antes de escalar.
- [ ] Comparar los seis métodos en 16K y 32K; registrar compresión, uniformidad, costo y error de aproximación por tipo.

## 3. Congelar el experimento principal

- [ ] Fijar α y configuración definitiva del tokenizador sin consultar test.
- [ ] Especificar arquitectura de unos 100M, contexto, packing, fronteras documentales, optimizador, scheduler y exposición a bytes.
- [ ] Estimar presupuesto completo en la RTX 4090, incluyendo las ocho corridas principales, evaluación y ajuste para reversión.
- [ ] Definir cálculo de BPB, tratamiento de BOS/EOS, estimación de FLOPs y guardado de checkpoints para la comparación con igual cómputo.
- [ ] Fijar BLiMP y la tarea de reversión: particiones, alfabeto, longitudes, ajuste y criterio piloto de rendimiento sobre azar.
- [ ] Especificar bootstrap, agregación entre semillas y pruebas de no inferioridad para cada restricción.
- [ ] Fijar reconocedor de entidades, umbral de rareza y clasificador de idioma de los análisis secundarios.
- [ ] Registrar configuración congelada y comandos reproducibles antes de evaluar test.
