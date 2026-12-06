import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
KEYS = ("start", "mid", "end")
TARGETS = (2048, 8192, 16384, 32768)
VARIANTS = ("full", "pruned_same_ctx", "pruned_fit_ctx")

def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Claves JSON duplicadas")
    return result

DECODER = json.JSONDecoder(object_pairs_hook=unique_object)

def analyze(text, truth):
    source = text.lstrip()
    try:
        value, end = DECODER.raw_decode(source)
    except ValueError:
        value, end = None, None
    valid = isinstance(value, dict) and set(value) == set(KEYS) and all(
        type(item) is str for item in value.values()
    )
    trailing = source[end:].strip() if end is not None else ""
    exact = {key: None if truth is None else valid and value[key] == truth[key] for key in KEYS}
    return {
        "strict_json_valid": bool(valid and not trailing),
        "first_json_valid": bool(valid),
        **{f"first_json_exact_{key}": exact[key] for key in KEYS},
        "first_json_exact_all": None if truth is None else all(exact.values()),
        "trailing_text_present": bool(trailing),
        "trailing_chars": len(trailing),
    }

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verified_case(record, pair):
    if pair is None:
        return None, "Caso ausente del manifiesto"
    try:
        part = pair["full" if record["variant"] == "full" else "pruned"]
        full, pruned = pair["full"], pair["pruned"]
        facts = pair["facts"]
        fact_lines = pair["fact_lines"]
        assert set(facts) == set(fact_lines) == set(KEYS)
        assert all(isinstance(value, str) and value for value in facts.values())
        assert len(set(facts.values())) == 3
        assert int(record["case_seed"]) == pair["seed"]
        assert pair["seed"] == 42 + int(record["target"]) * 100 + int(record["case"])
        assert record["prompt_sha256"] == part["sha256"]
        assert record["full_sha256"] == full["sha256"]
        assert int(record["tokens"]) == len(part["ids"])
        assert record["question"] == pair["question"]
        for entry in (full, pruned):
            assert hashlib.sha256(entry["prompt"].encode()).hexdigest() == entry["sha256"]
            for key, code in facts.items():
                assert fact_lines[key] == f"\nRECORD {key}: {code}\n"
                assert entry["prompt"].count(code) == entry["prompt"].count(fact_lines[key]) == 1
        return facts, ""
    except (AssertionError, KeyError, TypeError, ValueError):
        return None, "No se verificó la cadena caso/semilla/hashes/hechos"

class AnalyzerTests(unittest.TestCase):
    truth = {"start": "ABC", "mid": "DEF", "end": "GHI"}

    def test_exclusive(self):
        row = analyze(json.dumps(self.truth), self.truth)
        self.assertTrue(row["strict_json_valid"] and row["first_json_exact_all"])

    def test_explanation(self):
        row = analyze(json.dumps(self.truth) + "\nExplanation", self.truth)
        self.assertTrue(row["first_json_exact_all"] and row["trailing_text_present"])
        self.assertFalse(row["strict_json_valid"])

    def test_incomplete(self):
        self.assertFalse(analyze('{"start":"ABC"', self.truth)["first_json_valid"])

    def test_wrong_keys(self):
        self.assertFalse(analyze('{"start":"ABC","mid":"DEF","last":"GHI"}', self.truth)["first_json_valid"])

    def test_wrong_values(self):
        row = analyze(json.dumps(dict(self.truth, mid="XYZ")), self.truth)
        self.assertTrue(row["strict_json_valid"] and row["first_json_exact_start"])
        self.assertFalse(row["first_json_exact_mid"] or row["first_json_exact_all"])

    def test_leading_whitespace(self):
        self.assertTrue(analyze(" \n\t" + json.dumps(self.truth) + " \n", self.truth)["strict_json_valid"])

    def test_trailing_garbage(self):
        row = analyze(json.dumps(self.truth) + "  @@@ \n", self.truth)
        self.assertEqual(row["trailing_chars"], 3)
        self.assertFalse(row["strict_json_valid"])

    def test_missing_ground_truth(self):
        row = analyze(json.dumps(self.truth), None)
        self.assertTrue(row["first_json_valid"])
        self.assertIsNone(row["first_json_exact_start"])
        self.assertIsNone(row["first_json_exact_all"])

    def test_duplicate_keys(self):
        self.assertFalse(analyze('{"start":"ABC","mid":"DEF","end":"GHI","end":"GHI"}', self.truth)["first_json_valid"])

    def test_wrong_types(self):
        self.assertFalse(analyze(json.dumps(dict(self.truth, end=3)), self.truth)["first_json_valid"])

    def test_no_search_past_prefix(self):
        self.assertFalse(analyze("JSON: " + json.dumps(self.truth), self.truth)["first_json_valid"])

def run_audit():
    inputs = [RESULTS / "benchmark_results.csv", RESULTS / "benchmark_results.json",
              RESULTS / "EP03_BENCHMARK_REPORT.md",
              *(RESULTS / f"ground_truth_{target}.json" for target in TARGETS)]
    hashes = {path.name: sha(path) for path in inputs if path.is_file()}
    with inputs[0].open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    manifests = {}
    manifest_issues = []
    for target, path in zip(TARGETS, inputs[3:]):
        try:
            cases = json.loads(path.read_text(encoding="utf-8"))
            indexed = {int(case["case"]): case for case in cases}
            if len(cases) != 5 or set(indexed) != set(range(1,6)):
                raise ValueError("Inventario de casos incorrecto")
            manifests[target] = indexed
        except (OSError, ValueError, TypeError, KeyError):
            manifest_issues.append(f"Manifiesto no verificable: {path.name}")
    expected = {(target, variant, case) for target in TARGETS for variant in VARIANTS for case in range(1,6)}
    identities = [(int(r["target"]), r["variant"], int(r["case"])) for r in records]
    matrix_ok = len(records) == 60 and set(identities) == expected
    ids = [row["evidence_id"] for row in records]
    evidence_unique = all(ids) and len(ids) == len(set(ids))
    audited = []
    for raw, (target, variant, case) in zip(records, identities):
        truth, issue = verified_case(raw, manifests.get(target, {}).get(case))
        tokens = int(raw["generation_tokens"])
        log = ROOT / "logs" / Path(raw["log"]).name
        evidence_ok = log.is_file() and log.stem == raw["evidence_id"]
        fields = analyze(raw["text"], truth if matrix_ok and evidence_unique and evidence_ok else None)
        audited.append(dict(target=target, variant=variant, case=case, case_seed=raw["case_seed"],
            prompt_sha256=raw["prompt_sha256"], full_sha256=raw["full_sha256"],
            ground_truth_ref=f"ground_truth_{target}.json#case-{case}", evidence_id=raw["evidence_id"],
            evidence_log=f"../logs/{log.name}", status_original=raw["status"], backend_stop=raw["backend_stop"],
            generation_tokens=tokens, **fields, original_generation_limit_hit=raw["backend_stop"]=="limit" and tokens==128,
            exact_original_start=raw["exact_start"], exact_original_mid=raw["exact_mid"],
            exact_original_end=raw["exact_end"], validation_issue=issue or (
                "" if matrix_ok and evidence_unique and evidence_ok else "Matriz o referencia de evidencia inválida"),
            text=raw["text"]))

    def encode(value):
        if value is None:
            return "indeterminado"
        if isinstance(value, bool):
            return str(value).lower()
        return value

    with (RESULTS / "EP03_RECOVERY_AUDIT.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(audited[0]))
        writer.writeheader()
        writer.writerows({key: encode(value) for key, value in row.items()} for row in audited)

    def totals(rows):
        return (
            sum(row["strict_json_valid"] for row in rows),
            sum(row["first_json_valid"] for row in rows),
            *(sum(row[f"first_json_exact_{key}"] is True for row in rows) for key in KEYS),
            sum(row["first_json_exact_all"] is True for row in rows),
            sum(row["original_generation_limit_hit"] and row["trailing_text_present"] for row in rows),
            sum(row["first_json_exact_all"] is None for row in rows),
        )

    aggregate = totals(audited)
    n = len(audited)
    strict_original = sum(row[f"exact_original_{key}"].lower()=="true" for row in audited for key in KEYS)
    if not matrix_ok or not evidence_unique or aggregate[-1] == n:
        verdict = "RECOVERY_INDETERMINATE"
    elif aggregate[5] == n:
        verdict = "RECOVERY_VERIFIED"
    else:
        verdict = "RECOVERY_PARTIAL"

    lines = [
        "# CookTheStack EP03 — Auditoría de recuperación",
        "",
        f"**{verdict} · {aggregate[5]}/{n} primeros JSON con los tres códigos exactos · {sum(aggregate[2:5])}/{n*3} códigos exactos en esa métrica.**",
        "",
        f"La evaluación original conserva **{strict_original}/{n*3}** aciertos estrictos. Hubo {aggregate[0]}/{n} respuestas formadas exclusivamente por un objeto JSON válido. El primer objeto fue válido en {aggregate[1]}/{n} respuestas.",
        "",
        "## Correspondencia con la evidencia",
        "",
        f"Se revisaron {n} registros del CSV original. Matriz de cuatro tramos × tres variantes × cinco casos: {'verificada' if matrix_ok else 'no verificada'}. Identificadores de evidencia únicos: {'sí' if evidence_unique else 'no'}.",
        "",
        "El cotejo usa tramo, variante y caso, semilla, SHA-256 del prompt y del original completo, longitud de los IDs y literalidad y unicidad de los tres hechos en cada prompt. El CSV nuevo enlaza cada fila al log por evidence_id y contiene la respuesta íntegra.",
        "",
        "El análisis usa JSONDecoder.raw_decode() desde el primer carácter sin espacios. Se exigen las claves start, mid y end sin duplicados y valores de tipo cadena. Para la validez estricta se permiten solo espacios después del objeto. trailing_chars cuenta caracteres del sufijo tras quitar espacios en sus extremos.",
        "",
        "## Resultados por configuración",
        "",
        "| Tramo | Variante | JSON exclusivo | Primer JSON válido | Inicio exacto | Centro exacto | Final exacto | Tres exactos | Límite y texto extra | Indeterminados |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for target in TARGETS:
        for variant in VARIANTS:
            subset = [row for row in audited if (row["target"],row["variant"]) == (target,variant)]
            cells = " | ".join(f"{value}/{len(subset)}" for value in totals(subset))
            lines.append(f"| {target//1024}K | {variant} | {cells} |")
    lines += ["", "## Ejemplos literales", ""]
    correct_bad_format = next((r for r in audited if r["first_json_exact_all"] and not r["strict_json_valid"]), None)
    if correct_bad_format:
        row = correct_bad_format
        lines += [f"- Códigos correctos con formato inválido, [{row['evidence_id']}]({row['evidence_log']}).",
                  "", "~~~text", row["text"], "~~~", ""]
    wrong = [r for r in audited if r["first_json_valid"] and r["first_json_exact_all"] is False]
    if wrong:
        for row in wrong:
            expected_codes = manifests[row["target"]][row["case"]]["facts"]
            lines += [f"- Error de recuperación, [{row['evidence_id']}]({row['evidence_log']}). Esperado: {json.dumps(expected_codes)}.",
                      "", "~~~text", row["text"], "~~~", ""]
    elif aggregate[5] == n:
        lines += ["Cada primer JSON contenía los tres hechos exactos. El cero estricto se explica por texto posterior al objeto.", ""]
    lines += [
        "## Interpretación y métricas de rendimiento",
        "",
        f"En {aggregate[6]} corridas, el backend registró el límite de generación de 128 tokens y el texto contiene material posterior al primer objeto. TRUNCATED describe ese límite de salida. El contador de tokens procesados puede cotejarse por separado con los IDs de entrada.",
        "",
        "La recuperación del primer JSON y el cumplimiento del formato exclusivo miden cosas distintas. TTFT, rendimiento y VRAM se conservan como mediciones de las solicitudes originales. El rendimiento de generación corresponde a la salida completa hasta su parada.",
        "",
    ]
    long_rows = {variant: [r for r in records if r["target"]=="32768" and r["variant"]==variant] for variant in VARIANTS}
    if all(len(group)==5 and all(r["ttft_ms"] and r["vram_peak_mib"] for r in group) for group in long_rows.values()):
        full, same, fit = (long_rows[v] for v in VARIANTS)
        full_ttft, same_ttft = (median(float(r["ttft_ms"]) for r in group) for group in (full,same))
        full_peak, same_peak, fit_peak = (median(int(r["vram_peak_mib"]) for r in group) for group in (full,same,fit))
        savings = full_peak-fit_peak
        es = lambda number: f"{number:,}".replace(",", " ")
        lines += [
            f"- 32K, TTFT mediano: {full_ttft/1000:.2f} s con prompt completo y {same_ttft/1000:.2f} s con poda a contexto fijo. Reducción de {(1-same_ttft/full_ttft)*100:.1f} %.",
            f"- 32K, mediana del pico muestreado de VRAM: {es(full_peak)} MiB con prompt completo y {es(same_peak)} MiB al podar con el mismo -c de {es(int(full[0]['ctx']))}.",
            f"- Con poda y -c reducido a {es(int(fit[0]['ctx']))}, la mediana del pico muestreado fue de {es(fit_peak)} MiB. Son {es(savings)} MiB ({savings/1024:.2f} GiB) menos que con el prompt completo.",
            "",
        ]
    lines += [
        "Cada configuración tiene cinco casos para un solo Qwen3-8B Q4_K_M, llama.cpp b12868 y una RTX 3080 Laptop GPU. Los resultados describen esta matriz y no establecen un límite universal para GPU de 16 GiB.",
        "",
        "La evidencia offline resolvió la auditoría. Se omitió la validación opcional con GPU y no se repitió inferencia alguna.",
        "",
        "## Integridad de los originales",
        "",
        "SHA-256 de los archivos de entrada y del informe histórico, comprobados antes y después de la auditoría:",
        "",
    ]
    for name, value in hashes.items():
        if sha(RESULTS/name) != value:
            raise RuntimeError(f"El original cambió durante la auditoría: {name}")
        lines.append(f"- {name} · {value}")
    lines.extend(["", *manifest_issues, "", "Pruebas del analizador: EP03_RECOVERY_AUDIT_TESTS.txt.", ""])
    with (RESULTS / "EP03_RECOVERY_AUDIT.md").open("x", encoding="utf-8") as file:
        file.write("\n".join(lines))
    print(verdict, aggregate, "n=", n, "strict_original=", strict_original)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        with (RESULTS / "EP03_RECOVERY_AUDIT_TESTS.txt").open("x", encoding="utf-8") as file:
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(AnalyzerTests)
            result = unittest.TextTestRunner(stream=file, verbosity=2).run(suite)
        print(f"{result.testsRun} tests; {len(result.failures)} fallos; {len(result.errors)} errores")
        raise SystemExit(0 if result.wasSuccessful() else 1)
    run_audit()
