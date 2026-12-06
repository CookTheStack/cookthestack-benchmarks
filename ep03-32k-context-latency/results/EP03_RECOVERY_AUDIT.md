# CookTheStack EP03 — Auditoría de recuperación

**RECOVERY_VERIFIED · 60/60 primeros JSON con los tres códigos exactos · 180/180 códigos exactos en esa métrica.**

La evaluación original conserva **0/180** aciertos estrictos. Hubo 0/60 respuestas formadas exclusivamente por un objeto JSON válido. El primer objeto fue válidGo en 60/60 respuestas.

## Correspondencia con la evidencia

Se revisaron 60 registros del CSV original. Matriz de cuatro tramos × tres variantes × cinco casos: verificada. Identificadores de evidencia únicos: sí.

El cotejo usa tramo, variante y caso, semilla, SHA-256 del prompt y del original completo, longitud de los IDs y literalidad y unicidad de los tres hechos en cada prompt. El CSV nuevo enlaza cada fila al log por evidence_id y contiene la respuesta íntegra.

El análisis usa JSONDecoder.raw_decode() desde el primer carácter sin espacios. Se exigen las claves start, mid y end sin duplicados y valores de tipo cadena. Para la validez estricta se permiten solo espacios después del objeto. trailing_chars cuenta caracteres del sufijo tras quitar espacios en sus extremos.

## Resultados por configuración

| Tramo | Variante | JSON exclusivo | Primer JSON válido | Inicio exacto | Centro exacto | Final exacto | Tres exactos | Límite y texto extra | Indeterminados |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K | full | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 2K | pruned_same_ctx | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 2K | pruned_fit_ctx | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 8K | full | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 8K | pruned_same_ctx | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 8K | pruned_fit_ctx | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 16K | full | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 16K | pruned_same_ctx | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 16K | pruned_fit_ctx | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 32K | full | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 32K | pruned_same_ctx | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 32K | pruned_fit_ctx | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |

## Ejemplos literales

- Códigos correctos con formato inválido, [ctx-2048-full-1](../logs/ctx-2048-full-1.log).

~~~text
 {"start": "P6J5TZ9P3Q", "mid": "TNCPKDTG5G", "end": "9BR7E8PUNZ"}
Okay, let me try to figure this out. The user provided a bunch of archive blocks with some lines labeled RECORD. My task is to read through them and copy the three RECORD codes exactly. 

First, I'll scan through each archive block to find where the RECORD labels are. Starting with Archive block 00, I see lines like "RECORD start: P6J5TZ9P3Q". That's the first code
~~~

Cada primer JSON contenía los tres hechos exactos. El cero estricto se explica por texto posterior al objeto.

## Interpretación y métricas de rendimiento

En 60 corridas, el backend registró el límite de generación de 128 tokens y el texto contiene material posterior al primer objeto. TRUNCATED describe ese límite de salida. El contador de tokens procesados puede cotejarse por separado con los IDs de entrada.

La recuperación del primer JSON y el cumplimiento del formato exclusivo miden cosas distintas. TTFT, rendimiento y VRAM se conservan como mediciones de las solicitudes originales. El rendimiento de generación corresponde a la salida completa hasta su parada.

- 32K, TTFT mediano: 19.21 s con prompt completo y 7.78 s con poda a contexto fijo. Reducción de 59.5 %.
- 32K, mediana del pico muestreado de VRAM: 9 355 MiB con prompt completo y 9 355 MiB al podar con el mismo -c de 33 280.
- Con poda y -c reducido a 17 152, la mediana del pico muestreado fue de 7 083 MiB. Son 2 272 MiB (2.22 GiB) menos que con el prompt completo.

Cada configuración tiene cinco casos para un solo Qwen3-8B Q4_K_M, llama.cpp b12868 y una RTX 3080 Laptop GPU. Los resultados describen esta matriz y no establecen un límite universal para GPU de 16 GiB.

La evidencia offline resolvió la auditoría. Se omitió la validación opcional con GPU y no se repitió inferencia alguna.

## Integridad de los originales

SHA-256 de los archivos de entrada y del informe histórico, comprobados antes y después de la auditoría:

- benchmark_results.csv · 5636efb0fb55d0fa10ab7be0c22654b939922afa70aeff1040684b2604094bc8
- benchmark_results.json · a661414b7e70888320d491113c5e971ddb574c39f66477194252cd8dabc194a8
- EP03_BENCHMARK_REPORT.md · 1f934e1e872e466cc32d6697ec3581d95121d33ba2a20756f814a6bd5cbfdfe8
- ground_truth_2048.json · 40cba30a8d50b7e481ad98d4d1e841bcd36a8c1e416f907b4d08016142e2c109
- ground_truth_8192.json · afe11cfd629a7f0b014d08fd784b79dd14a301b1fdd2dd7342195077e0c5e723
- ground_truth_16384.json · 58db3583d7f66e07c35e54a06beca8f00a2787aef5fa464fef65e671ddf9b9c0
- ground_truth_32768.json · 23302779ddcf5aff3556df4f66e46cf6f3f894de5af05fe1515065674bd71f65


Pruebas del analizador: EP03_RECOVERY_AUDIT_TESTS.txt.
