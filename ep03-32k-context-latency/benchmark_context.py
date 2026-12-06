import argparse
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import threading
import time
from datetime import datetime
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
EXE = ROOT / "runtime/llama-cuda/llama-server.exe"
MODEL = ROOT / "models/Qwen3-8B-Q4_K_M.gguf"
MODEL_HASH = "D98CDCBD03E17CE47681435B5150E34C1417F50B5C0019DD560E4882C5745785"
BUILD = "b12868 / 3e23348af"
SEED = 42
MARGIN = 512
SIZES = (2048, 8192, 16384, 32768)
VARIANTS = ("full", "pruned_same_ctx", "pruned_fit_ctx")
os.environ.pop("SSLKEYLOGFILE", None)
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
QUESTION = '\nCopy the three RECORD codes exactly. Reply only with JSON with keys "start", "mid", "end" in that order.\nJSON:'

class Blocked(RuntimeError):
    pass

def nv(query):
    return subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True, timeout=8).strip()

def gpu():
    row = nv("--query-gpu=memory.used,memory.free,utilization.gpu").splitlines()[0]
    return tuple(int(value.strip()) for value in row.split(","))

def assert_gpu(own_pid=None):
    rows = nv("--query-compute-apps=pid,process_name").splitlines()
    if any(row.split(",", 1)[0].strip() != str(own_pid) for row in rows):
        raise Blocked("Procesos GPU ajenos: " + " | ".join(rows))

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

class Server:
    def __init__(self, name, ctx):
        self.name, self.ctx = name, ctx
        self.log = LOGS / (name + ".log")
        self.vram = LOGS / (name + "-vram.csv")
        self.phase = "load"
        self.samples = []
        self.end = threading.Event()

    def sample(self):
        with self.vram.open("w", newline="", encoding="utf-8") as file:
            table = csv.writer(file)
            table.writerow(("time", "phase", "used_mib", "free_mib", "util_pct"))
            while not self.end.is_set():
                phase = self.phase
                try:
                    used, free, util = gpu()
                except (OSError, ValueError, subprocess.SubprocessError):
                    self.end.wait(0.20)
                    continue
                self.samples.append((phase, used))
                table.writerow((datetime.now().astimezone().isoformat(), phase, used, free, util))
                file.flush()
                self.end.wait(0.20)

    def request(self, route, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.url + route, data, {"Content-Type": "application/json"})
        return OPENER.open(request, timeout=180 if data else 2)

    def json(self, route, payload=None):
        with self.request(route, payload) as response:
            return json.load(response)

    @contextlib.contextmanager
    def run(self):
        assert_gpu()
        self.before = gpu()
        if self.before[1] < 8192:
            raise Blocked("VRAM libre inicial inferior a 8192 MiB")
        with socket.socket() as check:
            check.bind(("127.0.0.1", 0))
            port = check.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.args = [str(EXE), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
                     "-c", str(self.ctx), "-np", "1", "-ngl", "99", "--device", "CUDA0", "--fit", "off",
                     "-ctk", "f16", "-ctv", "f16", "-fa", "on", "-b", "128", "-ub", "128", "-lv", "5"]
        env = dict(os.environ, TEMP=str(LOGS), TMP=str(LOGS), CUDA_CACHE_PATH=str(ROOT / "runtime/cuda-cache"))
        with self.log.open("w", encoding="utf-8") as output:
            start = time.perf_counter()
            process = subprocess.Popen(self.args, cwd=EXE.parent, env=env, stdout=output, stderr=subprocess.STDOUT)
            self.pid = process.pid
            worker = threading.Thread(target=self.sample)
            worker.start()
            try:
                while process.poll() is None and time.perf_counter() - start < 100:
                    try:
                        if self.json("/health").get("status") == "ok":
                            break
                    except (urllib.error.URLError, TimeoutError):
                        time.sleep(0.15)
                else:
                    raise RuntimeError(f"Servidor sin /health (salida {process.poll()})")
                self.load_s = time.perf_counter() - start
                self.loaded = gpu()
                info = self.log.read_text(encoding="utf-8", errors="replace")
                if "offloaded 37/37 layers to GPU" not in info or "RTX 3080" not in info:
                    raise RuntimeError("No se verificó offload 37/37 en la RTX 3080")
                assert_gpu(process.pid)
                yield self
            finally:
                self.phase = "shutdown"
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=15)
                self.end.set()
                worker.join()
                self.after = gpu()
                write_json(LOGS / (self.name + "-process.json"), dict(pid=self.pid, args=self.args,
                    exit_code=process.returncode, teardown="Terminación del PID propio en Windows",
                    vram_before=self.before, vram_after=self.after))

    def tokens(self, text):
        for attempt in range(4):
            try:
                return self.json("/tokenize", {"content": text, "add_special": True})["tokens"]
            except (ConnectionResetError, TimeoutError) as error:
                if attempt == 3:
                    raise
                with (LOGS / "tokenize-retries.log").open("a", encoding="utf-8") as log:
                    print(self.name, attempt+1, str(error), file=log)
                time.sleep(0.35*(attempt+1))

    def complete(self, prompt, limit):
        payload = dict(prompt=prompt, n_predict=limit, temperature=0, seed=SEED, cache_prompt=False, stream=True)
        self.phase = "inference"
        start = time.perf_counter()
        first = None
        chunks = []
        final = {}
        try:
            with self.request("/completion", payload) as response:
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    data = raw[5:].strip()
                    if data == b"[DONE]":
                        break
                    event = json.loads(data)
                    if event.get("content"):
                        if first is None:
                            first = time.perf_counter()
                        chunks.append(event["content"])
                    if event.get("stop"):
                        final = event
        finally:
            self.phase = "post"
        assert_gpu(self.pid)
        if not final:
            raise RuntimeError("Streaming sin evento final")
        return dict(text="".join(chunks), ttft_ms=None if first is None else (first-start)*1000,
                    elapsed_s=time.perf_counter()-start, final=final,
                    vram_peak_mib=max((used for phase, used in self.samples if phase=="inference"), default=None),
                    vram_start_free_mib=self.before[1], vram_loaded_mib=self.loaded[0], load_s=self.load_s)

def smoke():
    server = Server("cuda-smoke-verified", 1024)
    with server.run():
        result = server.complete("The capital of France is", 32)
        count = result["final"].get("tokens_predicted", 0)
        if not result["text"].strip() or not 1 <= count <= 32 or server.loaded[0] <= server.before[0]:
            raise RuntimeError("Smoke test sin generación o sin aumento de VRAM")
    result["status"] = "PASS"
    result["vram_after_mib"] = server.after[0]
    write_json(LOGS / "cuda-smoke-retry.json", result)
    print("SMOKE PASS", result["text"], server.before, server.loaded, server.after, flush=True)


KEYS = ("start", "mid", "end")
HEADER = "Read the archive below. Only lines labeled RECORD contain codes to copy.\n"
WORDS = ("garden river library orchard bicycle station meadow kettle window forest "
         "copper paper morning lantern bridge cloud village stone valley pencil").split()

def context_size(tokens):
    return ((tokens + MARGIN + 255) // 256) * 256

def make_pair(server, target, case):
    rng = random.Random(SEED + target * 100 + case)
    facts = {key: "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=10)) for key in KEYS}
    if len(set(facts.values())) != 3:
        raise RuntimeError("Códigos no únicos")
    fact_lines = {key: f"\nRECORD {key}: {value}\n" for key, value in facts.items()}
    material = [rng.choices(WORDS,k=950) for _ in range(40)]
    removed = list(range(1,40,2))

    def compose(length, pruned, extra=0):
        chunks = [HEADER]
        for i, words in enumerate(material):
            if not pruned or i not in removed:
                chunks.append(f"\nArchive block {i:02d}: " + " ".join(words[:length+(extra if i==38 else 0)]) + "\n")
            if i in (3,19,35):
                chunks.append(fact_lines[KEYS[(3,19,35).index(i)]])
        return "".join(chunks) + QUESTION

    lo, hi = 0, 900
    while lo < hi:
        mid = (lo+hi+1)//2
        if len(server.tokens(compose(mid, False))) <= target:
            lo = mid
        else:
            hi = mid-1
    extra = 0
    while len(server.tokens(compose(lo, False, extra+1))) <= target and extra < 100:
        extra += 1
    variants = {}
    for variant, pruned in (("full",False),("pruned",True)):
        prompt = compose(lo, pruned, extra)
        ids = server.tokens(prompt)
        positions = {}
        for key in KEYS:
            code = facts[key]
            if prompt.count(code) != 1 or prompt.count(fact_lines[key]) != 1:
                raise RuntimeError("Hecho ausente o duplicado")
            prefix = server.tokens(prompt[:prompt.index(code)])
            # A trailing separator can merge with the next token.
            common = next((i for i,(a,b) in enumerate(zip(prefix,ids)) if a!=b),len(prefix))
            positions[key] = 100*common/len(ids)
        variants[variant] = dict(prompt=prompt, ids=ids, sha256=digest(prompt),
                                 positions=positions, removed_blocks=removed if pruned else [])
    return dict(case=case, seed=SEED+target*100+case, facts=facts,
                fact_lines=fact_lines, question=QUESTION, **variants)

def evaluate(server, label, tokens, facts):
    with server.run():
        row = server.complete(tokens, 128)
    final = row.pop("final")
    stats = final.get("timings", {})
    try:
        answer = json.loads(row["text"])
        parseable = isinstance(answer,dict) and set(answer)==set(KEYS)
    except json.JSONDecodeError:
        answer, parseable = {}, False
    correct = {key: bool(parseable and answer[key]==facts[key]) for key in KEYS}
    state = "TRUNCATED" if final.get("truncated") or final.get("stop_type")=="limit" else ("OK" if parseable else "ERROR")
    if stats.get("cache_n") != 0:
        state = "ERROR"
        row["error"] = "La API no confirmó cache_n=0"
    if stats.get("prompt_n") != len(tokens):
        state = "ERROR"
        row["error"] = "prompt_n no coincide con los IDs enviados"
    return dict(**row, status=state, parseable=parseable, correct=correct, raw_backend_timings=stats,
                prompt_tps=stats.get("prompt_per_second"), generation_tps=stats.get("predicted_per_second"),
                prompt_ms=stats.get("prompt_ms"), generation_tokens=final.get("tokens_predicted"),
                cached_prefix_tokens=stats.get("cache_n"), backend_stop=final.get("stop_type"),
                vram_after_mib=server.after[0], log=server.log.name, evidence_id=label)

def save_rows(rows):
    write_json(RESULTS / "benchmark_results.json", rows)
    condensed = []
    for row in rows:
        record = {key: json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                  for key,value in row.items()}
        for key in KEYS:
            record["position_"+key] = row.get("positions",{}).get(key)
            record["exact_"+key] = row.get("correct",{}).get(key)
        condensed.append(record)
    fields = list(dict.fromkeys(key for row in condensed for key in row))
    with (RESULTS / "benchmark_results.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(condensed)

def benchmark(resume=False):
    if json.loads((LOGS/"cuda-smoke-retry.json").read_text(encoding="utf-8"))["status"]!="PASS":
        raise RuntimeError("Falta smoke PASS")
    data_path = RESULTS/"benchmark_results.json"
    previous = json.loads(data_path.read_text(encoding="utf-8")) if resume else []
    if data_path.exists() and not resume:
        raise RuntimeError("Ya existen resultados; se conservan")
    recovered_targets = {row["target"] for row in previous if row.get("generation_tokens")}
    stamp = None
    if resume:
        archive = LOGS/"benchmark-initial-attempt.json"
        if archive.exists():
            stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
            archive = LOGS/f"benchmark-before-resume-{stamp}.json"
        write_json(archive, previous)
    config = dict(model=str(MODEL), quant="Q4_K_M", model_sha256=MODEL_HASH, build=BUILD,
                  seed=SEED, targets=SIZES, native_context=40960, margin=MARGIN, max_tokens=128,
                  cases=5, variants=VARIANTS, batch=128, ubatch=128, kv="f16/f16", flash_attention="on",
                  gpu_layers=99, gpu_device="CUDA0", slots=1, context_rounding=256,
                  cache="Proceso nuevo por corrida y cache_prompt=false; verificar timings.cache_n=0",
                  position="Longitud del prefijo de IDs compartido antes del código, dividido por IDs enviados",
                  template="Ninguna: endpoint /completion con IDs del tokenizador del servidor")
    write_json(ROOT/"benchmark_config.json",config)
    rows=[row for row in previous if row["target"] in recovered_targets]
    blocked=None
    started=time.perf_counter()
    prior_seconds = json.loads((RESULTS/"benchmark_run.json").read_text(encoding="utf-8"))["seconds"] if resume else 0
    for target in SIZES:
        if target in recovered_targets:
            continue
        full_ctx=context_size(target)
        suffix = ("-resume-"+stamp if stamp else "-retry") if resume else ""
        staging=Server(f"ctx-{target}-tokenize{suffix}", full_ctx)
        try:
            manifest = RESULTS/f"ground_truth_{target}.json"
            if resume and manifest.exists():
                pairs = json.loads(manifest.read_text(encoding="utf-8"))
                if len(pairs) != 5 or any(
                    part["sha256"] != digest(part["prompt"]) or len(part["ids"]) > target
                    for pair in pairs for part in (pair["full"], pair["pruned"])
                ):
                    raise RuntimeError("Manifest de reanudación inválido")
            else:
                with staging.run():
                    pairs=[make_pair(staging,target,i) for i in range(1,6)]
                write_json(manifest,pairs)
            fit_ctx=context_size(max(len(pair["pruned"]["ids"]) for pair in pairs))
        except Exception as error:
            log=staging.log.read_text(encoding="utf-8",errors="replace") if staging.log.exists() else ""
            status=classify(error,log)
            for variant in VARIANTS:
                for case in range(1,6):
                    rows.append(dict(target=target,variant=variant,case=case,status=status,error=str(error),
                                     log=staging.log.name,ctx=full_ctx if variant!="pruned_fit_ctx" else None))
            save_rows(rows)
            print(target,status,str(error),flush=True)
            if status=="BLOCKED":
                blocked=str(error)
                break
            continue
        for variant in VARIANTS:
            ctx=fit_ctx if variant=="pruned_fit_ctx" else full_ctx
            text_key="full" if variant=="full" else "pruned"
            warm=Server(f"ctx-{target}-{variant}-warm{suffix}",ctx)
            try:
                with warm.run():
                    warm.complete("A short warm-up: the sky is", 8)
            except Exception as error:
                log=warm.log.read_text(encoding="utf-8",errors="replace") if warm.log.exists() else ""
                status=classify(error,log)
                for case in range(1,6):
                    rows.append(dict(target=target,variant=variant,case=case,status=status,error=str(error),
                                     log=warm.log.name,ctx=ctx))
                save_rows(rows)
                print(target,variant,status,str(error),flush=True)
                if status=="BLOCKED":
                    blocked=str(error)
                    break
                continue
            for pair in pairs:
                part=pair[text_key]
                label=f"ctx-{target}-{variant}-{pair['case']}{suffix}"
                server=Server(label,ctx)
                row=dict(date=datetime.now().astimezone().isoformat(), target=target, variant=variant,
                         case=pair["case"], case_seed=pair["seed"], ctx=ctx, margin=MARGIN,
                         model=MODEL.name, quant="Q4_K_M", model_sha256=MODEL_HASH, build=BUILD,
                         kv_k="f16", kv_v="f16", tokens=len(part["ids"]), positions=part["positions"],
                         full_sha256=pair["full"]["sha256"], prompt_sha256=part["sha256"],
                         removed_blocks=part["removed_blocks"], prune_method="Eliminar índices impares de 0 a 39",
                         question=pair["question"], cache_method=config["cache"],
                         reduction_pct=100*(1-len(part["ids"])/len(pair["full"]["ids"])))
                try:
                    row.update(evaluate(server,label,part["ids"],pair["facts"]))
                except Exception as error:
                    log=server.log.read_text(encoding="utf-8",errors="replace") if server.log.exists() else ""
                    row.update(status=classify(error,log),error=str(error),log=server.log.name)
                row["flags"]=getattr(server,"args",None)
                rows.append(row)
                save_rows(rows)
                print(label,row["status"],row.get("ttft_ms"),row.get("error",""),flush=True)
                if row["status"]=="BLOCKED":
                    blocked=row["error"]
                    break
            if blocked:
                break
        if blocked:
            break
    if blocked:
        completed={(row["target"],row["variant"],row["case"]) for row in rows}
        rows.extend(dict(target=t,variant=v,case=i,status="BLOCKED",error=blocked)
                    for t in SIZES for v in VARIANTS for i in range(1,6) if (t,v,i) not in completed)
        save_rows(rows)
    write_json(RESULTS/"benchmark_run.json",dict(seconds=prior_seconds+time.perf_counter()-started,blocked=blocked))

def classify(error, log):
    if isinstance(error,Blocked):
        return "BLOCKED"
    if any(fragment in log.lower() for fragment in ("out of memory", "cudamalloc failed", "cuda error: 2")):
        return "OOM"
    if any(fragment in log.lower() for fragment in ("device lost", "driver shutting down", "driver reset")):
        return "BLOCKED"
    return "ERROR"

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    benchmark(args.resume) if args.benchmark else smoke()



