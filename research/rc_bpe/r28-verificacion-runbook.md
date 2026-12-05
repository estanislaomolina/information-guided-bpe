# Verificación de RC-BPE

RC-BPE (*Recency-Copy BPE*) es el nombre provisional del método. `R28` es el identificador histórico de la ronda y se conserva en recibos, scripts y respaldos para poder reproducir las corridas.

El resultado de partida es una reducción de 21,891 % en BPB de la secuencia canónica a igual cómputo estimado en el modelo de 101M y 2.048 piezas. La reevaluación desde los seis pesos reprodujo el recibo. Los controles siguientes miden aspectos distintos y se ejecutan por etapas.

## 1. Limitar las copias a la ventana

Paquete listo para lanzar en el laboratorio: `r28-ablacion-ventana-v2.zip`.

- Brazos: BPE, recencia de documento y recencia que solo emite una copia si la aparición anterior completa empieza dentro de la ventana de atención. El tercer brazo conserva el sistema de rangos del documento. Es un control de alcance de la copia.
- Configuración: `xs`, 2.048 piezas, semillas 0/1/2, 1.166 grupos de la ablación y el presupuesto común de la prueba anterior a igual cómputo.
- Salida: `equal_compute` de `outputs/r28-ventana-*/result.json`. Revisar `window/bpe`, `recency/window`, `recency/bpe` y el presupuesto final de cada semilla.
- Estado: diagnóstico CPU completado sobre los 4.001 documentos XL. La restricción redujo el ahorro de tokens frente a BPE de 7,92 % a 5,34 %. En CUDA, RC-BPE de documento redujo el BPB 8,244 % frente a BPE y RC-BPE restringido lo redujo 3,010 %. RC-BPE de documento redujo el BPB 5,397 % frente a RC-BPE restringido.

Desde PowerShell, con VPN:

```powershell
scp -o SetEnv=LAB_SLOT=2 "C:\Users\Gabriela\Documents\chino\entregas\r28-ablacion-ventana-v2.zip" "emolinaabeniacar@labs004.udesa.edu.ar:/scratch/emolinaabeniacar/work/"
```

Desde SSH:

```bash
(
  set -e
  WORK="/scratch/$USER/work"
  PYTHON="$WORK/venvs/igbpe/bin/python"
  cd "$WORK"
  printf '%s  %s\n' '0fb39c5b1eeea9f491550c2fcbd072bfc859a1081d15a8ccc0fe85dd4de4de7f' 'r28-ablacion-ventana-v2.zip' | sha256sum -c -
  unzip -n -q r28-ablacion-ventana-v2.zip
  cd r28-ablacion-ventana
  mkdir -p outputs
  RUN="outputs/r28-ventana-$(date -u +%Y%m%dT%H%M%SZ)"
  ARGS=(
    --data "$WORK/information-guided-bpe-main-20261123/data/dolma_scale_main_v1"
    --gpu-excluded-groups receipts/piloto-grupos-excluidos.json
    --quick receipts/r28-development.json
    --stage verification
    --development receipts/r28-xs2048-development/result.json
    --prior receipts/r28-xs2048-verification/result.json
    --previous-cuda "$WORK/replica-cuda-r28-v2/outputs/r28-cuda-20261201T230650Z/result.json"
    --ablation "$WORK/ablacion-cuda-r28/outputs/r28-ablacion-20261201T231425Z/result.json"
    --out "$RUN"
  )
  "$PYTHON" scripts/run_r28_cuda.py "${ARGS[@]}" --plan-only
  nohup "$PYTHON" -u scripts/run_r28_cuda.py "${ARGS[@]}" > "$RUN.log" 2>&1 < /dev/null &
  printf 'PID: %s\nLog: %s/%s.log\n' "$!" "$PWD" "$RUN"
)
```

## 2. BPE con una cabeza de copia

Implementado y probado en los tres pilotos CUDA. Con 99 grupos, historial equiparado e igual cómputo estimado, la cabeza de copia redujo el BPB 3,765 % frente a BPE y RC-BPE lo redujo 2,455 %. RC-BPE tardó 0,44 s por semilla frente a 2,02 s de la cabeza en esta implementación.

- Mantener el flujo de entrada BPE y agregar una distribución de salida sobre acciones literales y acciones de copia. Una acción de copia emite la secuencia de piezas BPE de una palabra anterior. Usar el mismo criterio de admisión, conjunto de referencias y alcance de historial que RC-BPE en el brazo comparado.
- La probabilidad literal y la de copia deben sumar uno. Para puntuar un texto, sumar las probabilidades de las rutas que producen la misma secuencia BPE cuando la siguiente distribución se determina por el prefijo expandido. Una programación dinámica permite sumar rutas literales y de copia sin contarlas dos veces.
- Antes de CUDA, comparar por enumeración un ejemplo pequeño donde una palabra se puede emitir por dos rutas. Verificar causalidad, reinicio por documento, máscara de copias inválidas y conservación del texto.
- Ejecutar primero con `xs` y tres semillas emparejadas. Reportar BPB a igual exposición y a igual cómputo estimado, incluyendo el costo de la cabeza de copia y el historial. La prueba compara la representación con copia en la entrada y la salida de RC-BPE con una salida BPE que también puede copiar.

## 3. Codificación probabilística reversible

El auditor `auditar-r28-xl.py` reprodujo los seis BPB canónicos. El códec `verificar-codec-r28-v2.py` recuperó byte por byte 16 documentos cortos con los seis pesos. RC-BPE redujo 18,069 % los bits del flujo enmarcado en esa muestra.

- Usar las probabilidades de los seis checkpoints XL para construir tablas enteras deterministas y codificar la secuencia canónica con un codificador por rangos. El decodificador debe reconstruir esas tablas solo a partir de los tokens ya decodificados. Empaquetar el encuadre de documentos y fin de flujo y contabilizarlo.
- Primero probar con un ejemplo sintético. Luego fijar por hash una muestra pequeña de la cohorte XL antes de ejecutar. Comparar bytes recuperados, bits del flujo completo por byte original y BPB canónico de los mismos documentos. Registrar sobrecosto de cuantización, encuadre, tiempo de codificación y decodificación, y memoria del historial.
- El tamaño de ese flujo mide el costo de una codificación concreta. Si se quiere informar probabilidad marginal del texto, hace falta sumar las representaciones válidas que decodifican a esos mismos bytes. El códec canónico permite verificar el resultado de compresión sin hacer esa afirmación.

## 4. Evaluación de 32K en una cohorte independiente

Paquete de entrenamiento disponible: `r28-32k-runner.zip`. El preflight CUDA y la reanudación pasaron con un pico reservado de 6,65 GiB. Los tres checkpoints BPE del TP están verificados. La tanda de recencia terminó y sus tres semillas mejoraron frente a BPE en FineWeb. El [recibo resumido](r28-32k-fineweb-summary.json) registra una reducción de BPB de 1,213 % a igual exposición, con IC 95 % conservador de 0,847 % a 1,580 %.

- Fijar una muestra externa en inglés con procedencia/versionado y auditar grupos, duplicados normalizados y coincidencias parciales frente al entrenamiento y las cohortes anteriores. Guardar los bytes originales, IDs, grupos y SHA-256 antes de evaluar. La reserva principal del TP queda fuera.
- Reutilizar las tres semillas BPE del TP y entrenar tres semillas de recencia en el mismo orden de documentos, arquitectura de 110,5M, batch 8 y una época. Guardar y reanudar cada 300 s. Comparar primero al final de época, a igual exposición. Un contraste a igual FLOPs requiere fijar por separado cómo guardar el corte si recencia termina antes del presupuesto BPE.
- Evaluar los seis pesos sobre la cohorte externa. Reportar BPB, intervalos emparejados por grupo y semilla, tokens por byte y tiempos de codificación, reconstrucción y generación en bytes/s. Distinguir memoria GPU del modelo de memoria del historial del tokenizador.

## Síntesis para el manuscrito

RC-BPE reserva IDs de vocabulario para referencias de copia por recencia. A 2K y 101M parámetros redujo el BPB canónico 21,891 % a igual cómputo estimado. La reevaluación reprodujo el BPB de los seis checkpoints y el códec usó 18,069 % menos bits con encabezados en 16 documentos cortos. En el piloto con historial equiparado, la cabeza de copia logró menor BPB y RC-BPE tardó menos en entrenar con las implementaciones probadas.

En el régimen del TP, RC-BPE redujo el BPB 1,213 % a igual exposición en 256 hosts externos de FineWeb. Ganó en las tres semillas y usó 2,37 % menos FLOPs estimados de entrenamiento. Las pruebas de 2K y 32K también cambian el régimen de entrenamiento y la cohorte. Quedan como trabajo futuro el corte a igual cómputo a 32K, la generación y compresión en documentos largos, y la revisión exhaustiva de prioridad.

[Respaldos y SHA-256](https://github.com/estanislaomolina/information-guided-bpe/pull/84#issuecomment-7443207272).
