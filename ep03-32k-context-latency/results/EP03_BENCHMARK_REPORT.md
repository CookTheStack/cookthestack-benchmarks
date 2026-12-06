# CookTheStack EP03 — Benchmark de contexto útil

**READY_BENCHMARK · 60 corridas con generación de 60 planificadas · 1239.9 s de ejecución.**

Tramos con inferencia: 2048, 8192, 16384, 32768. Estados: 60 TRUNCATED.

## Equipo, modelo y preflight

- Windows, Python 3.12.10, RTX 3080 Laptop GPU con 16 384 MiB según nvidia-smi, driver 621.14.
- Servidor aislado llama.cpp b12868 (3e23348af), CUDA 12.4. La prueba corta confirmó 37/37 capas en CUDA0. La VRAM utilizada fue de 0 MiB antes de la carga, 4797 MiB tras cargar y 0 MiB al terminar el proceso propio.
- Qwen3-8B Q4_K_M, el GGUF local disponible, SHA-256 D98CDCBD03E17CE47681435B5150E34C1417F50B5C0019DD560E4882C5745785. Los metadatos y logs de carga declaran 40 960 tokens de contexto. El objetivo de 32 768 de entrada más 512 de margen cabe en una ventana configurada de 33 280 tokens.
- Smoke test: 32 tokens generados en 0.515 s de cliente. La salida literal contiene un carácter U+FFFD emitido durante el streaming. Esto no afectó a la prueba de offload.

## Recuperación y condiciones por tramo

| Objetivo | Variante | -c | Tokens enviados | Mediana de posición real (%) inicio/medio/final | Inicio | Medio | Final | Total | Estados |
|---:|---|---:|---:|---|---:|---:|---:|---:|---|
| 2048 | full | 2560 | 2047–2048 | 10.45 / 49.37 / 87.79 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 2048 | pruned_same_ctx | 2560 | 1061–1092 | 10.64 / 48.46 / 86.09 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 2048 | pruned_fit_ctx | 1792 | 1061–1092 | 10.64 / 48.46 / 86.09 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 8192 | full | 8704 | 8192 | 10.02 / 49.61 / 89.23 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 8192 | pruned_same_ctx | 8704 | 4128–4162 | 10.17 / 49.34 / 88.53 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 8192 | pruned_fit_ctx | 4864 | 4128–4162 | 10.17 / 49.34 / 88.53 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 16384 | full | 16896 | 16384 | 10.14 / 49.87 / 89.65 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 16384 | pruned_same_ctx | 16896 | 8242–8286 | 10.16 / 49.86 / 89.36 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 16384 | pruned_fit_ctx | 8960 | 8242–8286 | 10.16 / 49.86 / 89.36 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 32768 | full | 33280 | 32768 | 10.01 / 49.88 / 89.84 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 32768 | pruned_same_ctx | 33280 | 16411–16475 | 10.05 / 49.87 / 89.63 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |
| 32768 | pruned_fit_ctx | 17152 | 16411–16475 | 10.05 / 49.87 / 89.63 | 0/5 | 0/5 | 0/5 | 0/15 | 5 TRUNCATED |

Los denominadores reflejan los cinco casos planificados. Un fallo sin respuesta evaluable queda identificado en Estados. Los aciertos se puntúan por códigos completos en un objeto JSON con las tres claves válidas.

## Tiempos y memoria

Medianas de corridas con inferencia verificada, incluidas las TRUNCATED y las salidas inválidas con tiempos válidos. TTFT se mide hasta el primer fragmento con texto del streaming. El pico de VRAM es el mayor valor observado por muestreo de nvidia-smi, con una espera de 200 ms más el coste de cada consulta. La métrica es memoria total usada en la GPU.

| Objetivo | Variante | Reducción tokens (%) | TTFT (ms) | Prompt (tok/s) | Generación (tok/s) | Prompt backend (ms) | Carga (s) | VRAM cargada (MiB) | Pico VRAM (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | full | 0.0 | 812.43 | 2592.27 | 70.64 | 790.04 | 3.19 | 5013 | 5027 |
| 2048 | pruned_same_ctx | 47.71 | 450.69 | 2392.24 | 72.25 | 444.35 | 3.66 | 5013 | 5027 |
| 2048 | pruned_fit_ctx | 47.71 | 436.37 | 2465.8 | 73.53 | 431.1 | 3.06 | 4905 | 4919 |
| 8192 | full | 0.0 | 3364.08 | 2440.55 | 62.15 | 3356.62 | 2.88 | 5879 | 5893 |
| 8192 | pruned_same_ctx | 49.43 | 1612.9 | 2568.83 | 68.28 | 1606.96 | 3.02 | 5879 | 5893 |
| 8192 | pruned_fit_ctx | 49.43 | 1632.78 | 2547.23 | 68.23 | 1626.47 | 2.88 | 5337 | 5351 |
| 16384 | full | 0.0 | 7595.18 | 2159.93 | 53.02 | 7585.42 | 2.91 | 7033 | 7047 |
| 16384 | pruned_same_ctx | 49.63 | 3426.21 | 2423.34 | 62.23 | 3407.52 | 3.1 | 7033 | 7047 |
| 16384 | pruned_fit_ctx | 49.63 | 3423.94 | 2415.51 | 62.26 | 3415.67 | 2.93 | 5915 | 5929 |
| 32768 | full | 0.0 | 19210.53 | 1707.29 | 40.67 | 19193.04 | 3.65 | 9341 | 9355 |
| 32768 | pruned_same_ctx | 49.8 | 7780.11 | 2115.81 | 52.95 | 7770.6 | 3.37 | 9341 | 9355 |
| 32768 | pruned_fit_ctx | 49.8 | 7785.72 | 2116.0 | 52.94 | 7774.75 | 3.17 | 7069 | 7083 |

## Comparaciones emparejadas

- 2048 · pruned_same_ctx frente a full: TTFT -352.08 ms (mediana de 5 pares), pico muestreado +0.00 MiB (mediana de 5 pares), aciertos 0/15 frente a 0/15.
- 2048 · pruned_fit_ctx frente a full: TTFT -377.12 ms (mediana de 5 pares), pico muestreado -108.00 MiB (mediana de 5 pares), aciertos 0/15 frente a 0/15.
- 8192 · pruned_same_ctx frente a full: TTFT -1751.19 ms (mediana de 5 pares), pico muestreado +0.00 MiB (mediana de 5 pares), aciertos 0/15 frente a 0/15.
- 8192 · pruned_fit_ctx frente a full: TTFT -1726.01 ms (mediana de 5 pares), pico muestreado -542.00 MiB (mediana de 5 pares), aciertos 0/15 frente a 0/15.
- 16384 · pruned_same_ctx frente a full: TTFT -4189.77 ms (mediana de 5 pares), pico muestreado +0.00 MiB (mediana de 5 pares), aciertos 0/15 frente a 0/15.
- 16384 · pruned_fit_ctx frente a full: TTFT -4182.22 ms (mediana de 5 pares), pico muestreado -1118.00 MiB (mediana de 5 pares), aciertos 0/15 frente a 0/15.
- 32768 · pruned_same_ctx frente a full: TTFT -11415.50 ms (mediana de 5 pares), pico muestreado +0.00 MiB (mediana de 5 pares), aciertos 0/15 frente a 0/15.
- 32768 · pruned_fit_ctx frente a full: TTFT -11429.12 ms (mediana de 5 pares), pico muestreado -2272.00 MiB (mediana de 5 pares), aciertos 0/15 frente a 0/15.

La reducción se aplica a 20 de 40 bloques elegibles. Los tres registros y la pregunta permanecen íntegros. La poda cambia la longitud y las posiciones reales. pruned_fit_ctx también cambia la ventana asignada. La memoria reservada para la caché KV puede mantenerse en pruned_same_ctx.

## Casos representativos

- ctx-2048-full-1 · TRUNCATED · esperado {"start": "P6J5TZ9P3Q", "mid": "TNCPKDTG5G", "end": "9BR7E8PUNZ"}. Salida literal:

~~~text
 {"start": "P6J5TZ9P3Q", "mid": "TNCPKDTG5G", "end": "9BR7E8PUNZ"}
Okay, let me try to figure this out. The user provided a bunch of archive blocks with some lines labeled RECORD. My task is to read through them and copy the three RECORD codes exactly. 

First, I'll scan through each archive block to find where the RECORD labels are. Starting with Archive block 00, I see lines like "RECORD start: P6J5TZ9P3Q". That's the first code
~~~

Ninguna respuesta completa obtuvo los tres aciertos con la regla estricta.

En 60 respuestas truncadas, la salida empezó con un objeto JSON que contenía los tres códigos exactos y continuó con texto adicional. Se conserva la puntuación estricta de la salida completa.

## Incidencias y límites

- 60 × TRUNCATED: Salida inválida o límite de generación
- El primer intento sufrió reinicios WinError 10054 durante /tokenize en 8K, 16K y 32K. Se reintentó la preparación con el mismo tokenizador y se conservaron las corridas medidas de 2K; benchmark-initial-attempt.json conserva los estados y los logs originales documentan los fallos.
- El calentamiento de 32K se detuvo al detectar Adobe Acrobat en la GPU. Tras el cierre de Acrobat y una nueva comprobación de nvidia-smi, se reanudó únicamente ese tramo con los mismos casos y parámetros. Los resultados de 2K, 8K y 16K se conservaron.
- El runtime corrigió el tipo del token de control 128247 en la carga. El GGUF original se mantuvo como entrada de solo lectura.
- Cada configuración ejecutó un warm-up descartado. Cada corrida medida usó un PID nuevo y cache_prompt=false. La API registró el número de tokens reutilizados en timings.cache_n. Esto mide la inferencia con prefix cache vacío. La máquina puede conservar la caché de archivos y el driver puede conservar estado entre procesos.
- La prueba mide recuperación de códigos en cinco casos por condición. Las diferencias no permiten generalizar a comprensión ni a contextos mayores.

## Reproducción y evidencia

- Desde la carpeta EP03: python -B benchmark_context.py para la comprobación corta y python -B benchmark_context.py --benchmark para la matriz. Para repetir la matriz, usar una copia aislada sin salidas anteriores. El script protege los resultados ya existentes.
- benchmark_config.json contiene la configuración común. Flags: --device CUDA0 -ngl 99 --fit off -np 1 -ctk f16 -ctv f16 -fa on -b 128 -ub 128 -lv 5. La API usa /completion con IDs devueltos por /tokenize, sin plantilla de chat. Temperatura 0, semilla 42, máximo 128 tokens.
- ground_truth_*.json contiene texto, IDs, SHA-256, semillas, posiciones y bloques eliminados. benchmark_results.json y benchmark_results.csv contienen las respuestas literales, medidas y referencias de evidencia por caso.
- benchmark_chart_data.csv contiene las series para TTFT y velocidades por separado, la recuperación por posición y el pico de VRAM como indicador independiente.
- EP03/logs contiene los comandos y PID, logs de offload y series VRAM en CSV. Los logs brutos son evidencia local y contienen rutas del equipo.
