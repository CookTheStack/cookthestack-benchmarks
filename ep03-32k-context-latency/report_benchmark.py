import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
results = root / "results"
rows = json.loads((results / "benchmark_results.json").read_text(encoding="utf-8"))
run = json.loads((results / "benchmark_run.json").read_text(encoding="utf-8"))
smoke = json.loads((root / "logs/cuda-smoke-retry.json").read_text(encoding="utf-8"))
keys = ("start", "mid", "end")
groups = []
for target in (2048,8192,16384,32768):
    for variant in ("full","pruned_same_ctx","pruned_fit_ctx"):
        group = [r for r in rows if (r["target"],r["variant"])==(target,variant)]
        scored = [r for r in group if "correct" in r and r.get("cached_prefix_tokens")==0
                  and r.get("raw_backend_timings",{}).get("prompt_n")==r.get("tokens")]
        usable = scored
        def med(key):
            values = [r[key] for r in usable if r.get(key) is not None]
            return round(median(values),2) if values else None
        def med_position(key):
            values = [r["positions"][key] for r in scored]
            return round(median(values),2) if values else None
        tokens = [r["tokens"] for r in group if r.get("tokens") is not None]
        contexts = sorted({r["ctx"] for r in group if r.get("ctx") is not None})
        counts = {key:sum(r["correct"][key] for r in scored) for key in keys}
        status = Counter(r["status"] for r in group)
        groups.append(dict(target=target,variant=variant,ctx="/".join(map(str,contexts)),tokens_min=min(tokens,default=None),
                           tokens_max=max(tokens,default=None),scored=len(scored),planned=5,
                           **{"exact_"+key:counts[key] if scored else None for key in keys},
                           **{"position_"+key:med_position(key) for key in keys},
                           exact_total=sum(counts.values()) if scored else None,statuses=", ".join(f"{n} {s}" for s,n in sorted(status.items())),
                           ttft_ms=med("ttft_ms"),prompt_tps=med("prompt_tps"),generation_tps=med("generation_tps"),
                           prompt_ms=med("prompt_ms"),load_s=med("load_s"),vram_peak_mib=med("vram_peak_mib"),
                           vram_loaded_mib=med("vram_loaded_mib"),reduction_pct=med("reduction_pct")))

with (results/"benchmark_chart_data.csv").open("w",encoding="utf-8-sig",newline="") as file:
    writer=csv.DictWriter(file,fieldnames=list(groups[0]))
    writer.writeheader()
    writer.writerows(groups)

def show(value):
    return "—" if value is None or value=="" else str(value)

counts=Counter(r["status"] for r in rows)
generated=[r for r in rows if r.get("generation_tokens")]
state="BLOCKED" if not generated else ("READY_BENCHMARK" if len(rows)==60 and len(generated)==60 else "PARTIAL")
tested=sorted({r["target"] for r in generated})
lines=[
    "# CookTheStack EP03 — Benchmark de contexto útil",
    "",
    f"**{state} · {len(generated)} corridas con generación de 60 planificadas · {run['seconds']:.1f} s de ejecución.**",
    "",
    f"Tramos con inferencia: {', '.join(map(str,tested)) or 'ninguno'}. Estados: "+", ".join(f"{n} {s}" for s,n in sorted(counts.items()))+".",
    "",
    "## Equipo, modelo y preflight",
    "",
    "- Windows, Python 3.12.10, RTX 3080 Laptop GPU con 16 384 MiB según nvidia-smi, driver 621.14.",
    "- Servidor aislado llama.cpp b12868 (3e23348af), CUDA 12.4. La prueba corta confirmó 37/37 capas en CUDA0. La VRAM utilizada fue de 0 MiB antes de la carga, 4797 MiB tras cargar y 0 MiB al terminar el proceso propio.",
    "- Qwen3-8B Q4_K_M, el GGUF local disponible, SHA-256 D98CDCBD03E17CE47681435B5150E34C1417F50B5C0019DD560E4882C5745785. Los metadatos y logs de carga declaran 40 960 tokens de contexto. El objetivo de 32 768 de entrada más 512 de margen cabe en una ventana configurada de 33 280 tokens.",
    f"- Smoke test: {smoke['final']['tokens_predicted']} tokens generados en {smoke['elapsed_s']:.3f} s de cliente. La salida literal contiene un carácter U+FFFD emitido durante el streaming. Esto no afectó a la prueba de offload.",
    "",
    "## Recuperación y condiciones por tramo",
    "",
    "| Objetivo | Variante | -c | Tokens enviados | Mediana de posición real (%) inicio/medio/final | Inicio | Medio | Final | Total | Estados |",
    "|---:|---|---:|---:|---|---:|---:|---:|---:|---|",
]
for g in groups:
    tok=f"{show(g['tokens_min'])}–{show(g['tokens_max'])}" if g["tokens_min"]!=g["tokens_max"] else show(g["tokens_min"])
    positions=" / ".join(show(g["position_"+key]) for key in keys)
    exact=" | ".join(f"{g['exact_'+key]}/5" if g["scored"] else "—" for key in keys)
    total=f"{g['exact_total']}/15" if g["scored"] else "—"
    lines.append(f"| {g['target']} | {g['variant']} | {show(g['ctx'])} | {tok} | {positions} | {exact} | {total} | {g['statuses']} |")
lines.extend([
    "",
    "Los denominadores reflejan los cinco casos planificados. Un fallo sin respuesta evaluable queda identificado en Estados. Los aciertos se puntúan por códigos completos en un objeto JSON con las tres claves válidas.",
    "",
    "## Tiempos y memoria",
    "",
    "Medianas de corridas con inferencia verificada, incluidas las TRUNCATED y las salidas inválidas con tiempos válidos. TTFT se mide hasta el primer fragmento con texto del streaming. El pico de VRAM es el mayor valor observado por muestreo de nvidia-smi, con una espera de 200 ms más el coste de cada consulta. La métrica es memoria total usada en la GPU.",
    "",
    "| Objetivo | Variante | Reducción tokens (%) | TTFT (ms) | Prompt (tok/s) | Generación (tok/s) | Prompt backend (ms) | Carga (s) | VRAM cargada (MiB) | Pico VRAM (MiB) |",
    "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
])
for g in groups:
    fields=("target","variant","reduction_pct","ttft_ms","prompt_tps","generation_tps","prompt_ms","load_s","vram_loaded_mib","vram_peak_mib")
    lines.append("| "+" | ".join(show(g[key]) for key in fields)+" |")
lines += ["","## Comparaciones emparejadas",""]
for i in range(0,len(groups),3):
    full,same,fit=groups[i:i+3]
    for g in (same,fit):
        if not full["scored"] or not g["scored"]:
            continue
        measures=[]
        baseline={r["case"]:r for r in rows if r["target"]==full["target"] and r["variant"]=="full"}
        paired=[(baseline[r["case"]],r) for r in rows
                if r["target"]==g["target"] and r["variant"]==g["variant"] and r["case"] in baseline]
        for key,label,unit in (("ttft_ms","TTFT","ms"),("vram_peak_mib","pico muestreado","MiB")):
            deltas=[b[key]-a[key] for a,b in paired if a.get(key) is not None and b.get(key) is not None
                    and a.get("cached_prefix_tokens")==b.get("cached_prefix_tokens")==0
                    and a.get("raw_backend_timings",{}).get("prompt_n")==a.get("tokens")
                    and b.get("raw_backend_timings",{}).get("prompt_n")==b.get("tokens")]
            if deltas:
                measures.append(f"{label} {median(deltas):+.2f} {unit} (mediana de {len(deltas)} pares)")
        measures.append(f"aciertos {g['exact_total']}/15 frente a {full['exact_total']}/15")
        lines.append(f"- {full['target']} · {g['variant']} frente a full: "+", ".join(measures)+".")
lines += [
    "",
    "La reducción se aplica a 20 de 40 bloques elegibles. Los tres registros y la pregunta permanecen íntegros. La poda cambia la longitud y las posiciones reales. pruned_fit_ctx también cambia la ventana asignada. La memoria reservada para la caché KV puede mantenerse en pruned_same_ctx.",
    "",
    "## Casos representativos",
    "",
]
examples=[]
for predicate in (lambda r: r.get("correct") and all(r["correct"].values()),
                  lambda r: r.get("correct") and not all(r["correct"].values())):
    row=next((r for r in rows if predicate(r)),None)
    if row:
        examples.append(row)
        truth=json.loads((results/f"ground_truth_{row['target']}.json").read_text(encoding="utf-8"))[row["case"]-1]["facts"]
        lines.extend([f"- {row['evidence_id']} · {row['status']} · esperado {json.dumps(truth)}. Salida literal:", "",
                      "~~~text",row["text"],"~~~",""])
if not any(r.get("correct") and all(r["correct"].values()) for r in rows):
    lines += ["Ninguna respuesta completa obtuvo los tres aciertos con la regla estricta.",""]
leading = 0
for row in rows:
    if row.get("status") != "TRUNCATED":
        continue
    try:
        obj, end = json.JSONDecoder().raw_decode(row["text"].lstrip())
    except (KeyError, json.JSONDecodeError):
        continue
    manifest = results/f"ground_truth_{row['target']}.json"
    truth = json.loads(manifest.read_text(encoding="utf-8"))[row["case"]-1]["facts"]
    if obj == truth and row["text"].lstrip()[end:].strip():
        leading += 1
if leading:
    lines += [f"En {leading} respuestas truncadas, la salida empezó con un objeto JSON que contenía los tres códigos exactos y continuó con texto adicional. Se conserva la puntuación estricta de la salida completa.",""]
issues=Counter((r["status"],r.get("error","Salida inválida o límite de generación")) for r in rows if r["status"]!="OK")
lines += ["## Incidencias y límites",""]
lines.extend(f"- {n} × {status}: {error}" for (status,error),n in issues.items())
if (root/"logs/benchmark-initial-attempt.json").exists():
    lines.append("- El primer intento sufrió reinicios WinError 10054 durante /tokenize en 8K, 16K y 32K. Se reintentó la preparación con el mismo tokenizador y se conservaron las corridas medidas de 2K; benchmark-initial-attempt.json conserva los estados y los logs originales documentan los fallos.")
if any((root/"logs").glob("benchmark-before-resume-*.json")):
    lines.append("- El calentamiento de 32K se detuvo al detectar Adobe Acrobat en la GPU. Tras el cierre de Acrobat y una nueva comprobación de nvidia-smi, se reanudó únicamente ese tramo con los mismos casos y parámetros. Los resultados de 2K, 8K y 16K se conservaron.")
if run.get("blocked"):
    lines.append("- Parada: "+run["blocked"])
lines += [
    "- El runtime corrigió el tipo del token de control 128247 en la carga. El GGUF original se mantuvo como entrada de solo lectura.",
    "- Cada configuración ejecutó un warm-up descartado. Cada corrida medida usó un PID nuevo y cache_prompt=false. La API registró el número de tokens reutilizados en timings.cache_n. Esto mide la inferencia con prefix cache vacío. La máquina puede conservar la caché de archivos y el driver puede conservar estado entre procesos.",
    "- La prueba mide recuperación de códigos en cinco casos por condición. Las diferencias no permiten generalizar a comprensión ni a contextos mayores.",
    "",
    "## Reproducción y evidencia",
    "",
    "- Desde la carpeta EP03: python -B benchmark_context.py para la comprobación corta y python -B benchmark_context.py --benchmark para la matriz. Para repetir la matriz, usar una copia aislada sin salidas anteriores. El script protege los resultados ya existentes.",
    "- benchmark_config.json contiene la configuración común. Flags: --device CUDA0 -ngl 99 --fit off -np 1 -ctk f16 -ctv f16 -fa on -b 128 -ub 128 -lv 5. La API usa /completion con IDs devueltos por /tokenize, sin plantilla de chat. Temperatura 0, semilla 42, máximo 128 tokens.",
    "- ground_truth_*.json contiene texto, IDs, SHA-256, semillas, posiciones y bloques eliminados. benchmark_results.json y benchmark_results.csv contienen las respuestas literales, medidas y referencias de evidencia por caso.",
    "- benchmark_chart_data.csv contiene las series para TTFT y velocidades por separado, la recuperación por posición y el pico de VRAM como indicador independiente.",
    "- EP03/logs contiene los comandos y PID, logs de offload y series VRAM en CSV. Los logs brutos son evidencia local y contienen rutas del equipo.",
    "",
]
(results/"EP03_BENCHMARK_REPORT.md").write_text("\n".join(lines),encoding="utf-8")
print(state, dict(counts), "generated",len(generated))





