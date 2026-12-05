# Bibliografía de trabajo

[fichas-literatura.md](fichas-literatura.md) conserva íntegro el antiguo `fase1.md`: fichas de 16 trabajos, síntesis y posibles experimentos del planteo inicial.

Es material de consulta, no una lista exhaustiva de referencias del survey final ni una validación independiente de sus afirmaciones. Para la bibliografía de la propuesta vigente, consultar las referencias del [PDF](../propuesta/Survey_NLP_formato_ACL.pdf). Las ideas de experimentos de las fichas no se incorporan automáticamente al alcance actual.

## Antecedentes cercanos de RC-BPE

| Trabajo | Relación con RC-BPE |
| --- | --- |
| Lempel y Ziv (1977), [A Universal Algorithm for Sequential Data Compression](https://courses.cs.duke.edu/spring03/cps296.5/papers/ziv_lempel_1977_universal_algorithm.pdf) | Reemplaza secuencias repetidas mediante referencias a texto anterior. Es un antecedente de compresión causal y reversible. |
| Bentley, Sleator, Tarjan y Wei (1986), [A Locally Adaptive Data Compression Scheme](https://www.cs.cmu.edu/~sleator/papers/Adaptive-data-compression.htm) | Codifica palabras repetidas por su posición en una lista que se reorganiza por recencia. Es el antecedente más directo del rango de copia. |
| Merity y colaboradores (2016), [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843) | Combina una distribución sobre el vocabulario con un puntero al contexto reciente. La copia se realiza en la salida del modelo. |
| Grave, Joulin y Usunier (2017), [Improving Neural Language Models with a Continuous Cache](https://arxiv.org/abs/1612.04426) | Usa representaciones previas para aumentar la probabilidad de tokens recientes mediante una caché neuronal de salida. |
| [Retrofitting Large Language Models with Dynamic Tokenization](https://aclanthology.org/2025.acl-long.1444/) | Adapta las fronteras con fusiones de subpalabras dependientes del texto y compone representaciones para las piezas resultantes. |
| [zip2zip, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/def682d57535b9e778508b4b1a911034-Abstract-Conference.html) | Aplica LZW a la secuencia para crear hipertokens y calcula sus embeddings y proyecciones de salida dinámicamente. |

El aporte experimental de RC-BPE combina una base BPE literal con un número fijo de IDs reservados. Cada referencia codifica longitud en bytes y rango de recencia. El tokenizador mantiene y reconstruye el historial del documento y el Transformer usa embeddings ordinarios. La compresión por rango de recencia y la copia contextual ya tienen antecedentes. La búsqueda dirigida por tokenización adaptable, Lempel–Ziv, recency rank, move-to-front, caché y punteros no identifica una implementación equivalente entre las fuentes revisadas. Queda abierta la prioridad histórica de la combinación exacta. [Implementación y evidencia de RC-BPE](../../research/rc_bpe/r28-verificacion-runbook.md)
