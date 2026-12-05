# Inventario de respaldos

Descargar el TAR y su archivo `.sha256` en el mismo directorio. Usar `sha256sum -c NOMBRE.tar.sha256` antes de extraer. Los pesos y los corpus quedan fuera de Git.

| Entrega | Archivo | SHA-256 | Contenido |
| --- | --- | --- | --- |
| R28 a 2K y 101M | `r28-2k-101m-respaldo-20261205.tar` | `dd1937434e5c4b432e65c1eb749c5232493c20b54f4709e0eb77ca76fb42389d` | Seis pesos, vocabularios, recibo y log |
| R28 a 32K | `r28-32k-fineweb-respaldo-20261205.tar` | `6861fcf0f796124d36c1142486f934b07623d73612f9c645ba0f15326b1f3743` | Tres pesos de recencia, cohorte FineWeb, evaluación y log |
| Evaluación final del TP | [`evaluacion_final_20261201.tar`](https://drive.google.com/file/d/1pYHWlKcwkMhsS2pe1mRpj3GdS0s-3FOT/view) | `126164673f6d0755d442eac98733a6545a681c10b3d3301c91c3b15a78399584` | Pérdidas, capacidades, recibo de apertura y logs |

Los respaldos R28 están en el [Drive del equipo](https://drive.google.com/drive/folders/1JSQLIb0DiNxYFZGjCDSyI8a3SSpHXknx). Los tres controles BPE de 32K proceden de los pesos originales del TP. Consultar [las entregas de entrenamiento #17](https://github.com/estanislaomolina/information-guided-bpe/issues/17), el [traspaso de la evaluación final](https://github.com/estanislaomolina/information-guided-bpe/issues/18#issuecomment-7299836524) y el [registro R28](https://github.com/estanislaomolina/information-guided-bpe/pull/84#issuecomment-7443207272) para reconstrucción y archivos complementarios.
