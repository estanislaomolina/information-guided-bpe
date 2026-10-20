# Tokenización guiada por información

Proyecto de investigación sobre calidad predictiva y eficiencia computacional de modelos de lenguaje. La propuesta estudia si modificar la selección de fusiones de BPE para uniformar la información por token facilita el aprendizaje.

**Estado:** propuesta definida; implementación y experimentos pendientes. No hay resultados experimentales todavía.

La referencia vigente es el [survey en formato ACL](docs/propuesta/Survey_NLP_formato_ACL.pdf). El [protocolo de trabajo](docs/propuesta/protocolo.md) resume sus decisiones y distingue los detalles todavía pendientes.

## Pregunta de investigación

¿La regla de información mejora los bits por byte (BPB) respecto de BPE con igual exposición a bytes, sin aumentar los tokens por byte más allá del margen predefinido ni degradar la sintaxis o la manipulación de cadenas?

El método conserva la pretokenización y la codificación de BPE. Entre pares cuyo ahorro de tokens está cerca del máximo, selecciona el que minimiza el coeficiente de variación de la información por token. La señal proviene de la sorpresa estimada por un modelo de n-gramas de bytes.

## Organización

| Ruta | Contenido |
| --- | --- |
| `docs/propuesta/` | PDF vigente, protocolo y próximos pasos |
| `docs/bibliografia/` | Fichas de lectura anteriores al survey final |
| `docs/archivo/` | Borradores históricos; no definen el experimento vigente |
| `src/` | Código del proyecto, pendiente de implementar |
| `scripts/` | Comandos reproducibles de preparación y ejecución, pendientes |
| `configs/` | Configuraciones de datos, tokenizadores y experimentos |
| `data/` | Datos locales y manifiestos; los corpus no se versionan |
| `outputs/` | Artefactos locales de ejecución; no se versionan |

## Por dónde empezar

1. Resolver y registrar las decisiones del [piloto](docs/propuesta/proximos-pasos.md).
2. Preparar una muestra reproducible de entrenamiento y desarrollo.
3. Implementar y verificar BPE, BPE-A y el criterio de información sobre ejemplos pequeños.
4. Ejecutar el piloto de tokenizadores antes de iniciar el entrenamiento de Transformers.

Las dependencias, el entorno y los comandos de ejecución se incorporarán con la primera implementación. No se fijan paquetes ni versiones sin haberlos probado.

## Versionado

Se versionan código, configuraciones, documentación y reportes pequeños seleccionados. No se suben corpus, checkpoints, credenciales ni artefactos voluminosos. La licencia del código y las condiciones de redistribución de cada fuente de datos están pendientes de definir y verificar.
