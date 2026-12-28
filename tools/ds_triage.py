#!/usr/bin/env python3
"""Stage B of the field-survey: staged, question-driven paper reading with DeepSeek flash.

B1 abstract triage -> B2 heading triage (local) -> B3 targeted read of chosen sections (quotes verified against source text).
Resumable: one JSON per paper in reference/literature/triage_cache/. Notes per Q-id in reference/literature/notes/.
Usage (from the project root):
  python3 tools/ds_triage.py --papers reference/literature/stageB_queue.tsv --limit 5 --workers 8   # dry run
  python3 tools/ds_triage.py --papers reference/literature/stageB_queue.tsv --workers 16            # full
queue TSV columns: doi, title, [why], [q_ids]. Needs DEEPSEEK key (same loader as ~/.claude/tools/deepseek_delegate.py).
Only public paper text is sent. No project/company data.
"""
import argparse, csv, hashlib, importlib.util, json, re, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QFILE = ROOT / "reference/golden_standard/SURVEY_QUESTIONS.md"
CACHE = ROOT / "reference/literature/triage_cache"
NOTES = ROOT / "reference/literature/notes"
LOG = ROOT / "reference/literature/triage_log.tsv"
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"

spec = importlib.util.spec_from_file_location("dd", Path.home() / ".claude/tools/deepseek_delegate.py")
dd = importlib.util.module_from_spec(spec); spec.loader.exec_module(dd)
KEY = dd.load_key()

# section-title keywords that can hold the answer to each question family
SEC_KW = {
    "Q-workflow": ["method", "pipeline", "workflow", "overview", "design", "result"],
    "Q-tools": ["method", "pipeline", "design", "benchmark", "result", "limitation", "discussion"],
    "Q-stats": ["metric", "filter", "benchmark", "score", "predict", "analysis", "result", "method"],
    "Q-validation": ["experiment", "validation", "binding", "affinity", "characteri", "result", "method"],
    "Q-bias": ["limitation", "discussion", "caveat", "bias", "benchmark", "leak"],
    "Q-present": ["result", "figure"],
    "Q-exemplar": ["result", "design", "experiment"],
    "Q-epitope": ["hotspot", "epitope", "target", "method", "design", "result"],
    "Q-ptm": ["modif", "phospho", "glyc", "specific", "result", "design"],
    "Q-glycan-model": ["glycan", "model", "method", "benchmark", "result", "accuracy"],
    "Q-glyco-specific": ["glyc", "specific", "result", "binding"],
    "Q-factorC": ["result", "introduction", "glycosyl", "structure", "express"],
    "Q-assay": ["method", "mass", "occupan", "glycopeptide", "result", "validation"],
}


def questions():
    txt = QFILE.read_text()
    out = {}
    for m in re.finditer(r"^- (Q-[\w-]+): (.+)$", txt, re.M):
        out[m.group(1)] = m.group(2).strip()
    return out


def http_json(url, timeout=40):
    for i in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def http_text(url, timeout=60):
    for i in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def epmc_record(doi):
    q = urllib.parse.quote(f'DOI:"{doi}"')
    j = http_json(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&resultType=core&format=json")
    try:
        return j["resultList"]["result"][0]
    except Exception:
        return None


def fulltext_sections(rec):
    """Return [(title, text)] from Europe PMC OA full text XML, else []."""
    pmcid = rec.get("pmcid") if rec else None
    if not pmcid or rec.get("isOpenAccess") != "Y":
        return []
    x = http_text(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")
    if not x:
        return []
    try:
        root = ET.fromstring(x)
    except ET.ParseError:
        return []
    secs = []
    for sec in root.iter("sec"):
        t = sec.find("title")
        title = "".join(t.itertext()).strip() if t is not None else ""
        paras = ["".join(p.itertext()).strip() for p in sec.findall("p")]
        if paras:
            secs.append((title or "(untitled)", "\n".join(paras)))
    return secs


def llm(system, user, max_tokens=1500):
    body = {"model": MODEL, "temperature": 0.0, "stream": False, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    last = None
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.load(r)
            u = resp.get("usage", {})
            return resp["choices"][0]["message"]["content"], u.get("total_tokens", 0)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (401, 402, 403):  # auth/balance: stop, do not hammer
                raise SystemExit(f"DeepSeek {last}: check key/balance before continuing")
        except Exception as e:
            last = str(e)
        time.sleep(3 * (i + 1))
    raise RuntimeError(last)


def parse_json(s):
    m = re.search(r"\{.*\}", s, re.S)
    return json.loads(m.group(0)) if m else {}


def norm(s):
    return re.sub(r"\s+", " ", s).lower()


def process(row, Q, skip_notes=False):
    doi = row["doi"].strip().lower()
    cf = CACHE / (hashlib.md5(doi.encode()).hexdigest()[:12] + ".json")
    if cf.exists():
        return json.loads(cf.read_text())
    res = {"doi": doi, "title": row.get("title", ""), "stage": "B1", "tokens": 0, "skipped": False, "answers": {}}
    qtxt = "\n".join(f"{k}: {v}" for k, v in Q.items())
    rec = epmc_record(doi)
    abstract = re.sub(r"<[^>]+>", "", (rec or {}).get("abstractText", "") or "")
    res["title"] = (rec or {}).get("title") or res["title"]
    res["abstract_found"] = bool(abstract)
    if not abstract:
        res.update(stage="B0", skipped=True, reason="no abstract found (Europe PMC); needs manual/other fetch")
        return res  # not cached: retry on next run
    sysm = "You triage papers for a protein-design tool-selection survey. Reply with JSON only."
    usr = (f"Questions:\n{qtxt}\n\nPaper title: {res['title']}\nCited-for/why: {row.get('why','')}\nAbstract:\n{abstract}\n\n"
           'Return {"relevant": true|false, "answers_qids": [Q-ids this paper can answer], "abstract_answers": {"Q-id": "answer taken from the abstract, or empty"}, "reason": "one sentence"}')
    b1 = {}
    for mt in (1500, 4000):  # empty/unparsable reply: retry bigger, never skip on parse failure
        out, tk = llm(sysm, usr, mt); res["tokens"] += tk
        try:
            b1 = parse_json(out)
        except Exception:
            b1 = {}
        if b1.get("answers_qids") is not None and "relevant" in b1:
            break
    if "relevant" not in b1:
        b1 = {"relevant": True, "answers_qids": list(Q)[:4], "abstract_answers": {}, "reason": "B1 unparsable twice; kept for full read"}
    res["b1"] = b1
    if not b1.get("relevant") or not b1.get("answers_qids"):
        res.update(skipped=True, reason=b1.get("reason", ""))
        cf.write_text(json.dumps(res, indent=1)); return res
    secs = fulltext_sections(rec)
    res["fulltext"] = bool(secs)
    if not secs:
        res["stage"] = "B1-abstract-only"
        res["answers"] = {q: {"answer": a, "quote": "", "section": "abstract"} for q, a in (b1.get("abstract_answers") or {}).items() if a}
        cf.write_text(json.dumps(res, indent=1)); return res
    # B2 heading triage (local keywords)
    chosen = []
    for q in b1["answers_qids"]:
        kws = SEC_KW.get(q, ["result", "method"])
        for i, (t, _) in enumerate(secs):
            if any(k in t.lower() for k in kws) and i not in chosen:
                chosen.append(i)
    chosen = chosen[:8] or list(range(min(4, len(secs))))
    ctx = "\n\n".join(f"## {secs[i][0]}\n{secs[i][1][:9000]}" for i in chosen)
    res["stage"] = "B3"; res["sections"] = [secs[i][0] for i in chosen]
    usr = (f"Questions to answer from the text below (only these): {', '.join(b1['answers_qids'])}\n{qtxt}\n\nText:\n{ctx}\n\n"
           'Return JSON {"Q-id": {"answer": "...", "quote": "exact verbatim sentence from the text supporting it", "section": "section title"}} '
           'or {"answer": "not found"} for a question. No inference beyond the text. Numbers only with an exact quote.')
    out, tk = llm("You extract answers from paper text. Reply with JSON only. Quote verbatim.", usr, 2500); res["tokens"] += tk
    res["b3_raw"] = out[:1500]
    try:
        ans = parse_json(out)
    except Exception:
        ans = {}
    if "answer" in ans and len(b1["answers_qids"]) == 1:
        ans = {b1["answers_qids"][0]: ans}
    src = norm(ctx)
    for q, a in ans.items():
        if not isinstance(a, dict):
            continue
        qt = a.get("quote", "")
        a["quote_verified"] = bool(qt) and norm(qt)[:200] in src
        res["answers"][q] = a
    cf.write_text(json.dumps(res, indent=1)); return res


def write_notes(results):
    NOTES.mkdir(parents=True, exist_ok=True)
    for r in results:
        slug = re.sub(r"[^a-z0-9]+", "_", r["doi"])[:60]
        lines = [f"# {r['title']}", f"doi: {r['doi']}  | stage: {r['stage']} | skipped: {r['skipped']} | tokens: {r['tokens']}"]
        if r.get("reason"):
            lines.append(f"reason: {r['reason']}")
        for q, a in r["answers"].items():
            lines += ["", f"## {q}", f"answer: {a.get('answer','')}", f"quote: {a.get('quote','')}  (verified: {a.get('quote_verified','n/a')})",
                      f"section: {a.get('section','')}"]
        (NOTES / f"{slug}.md").write_text("\n".join(lines) + "\n")
    new = not LOG.exists()
    with LOG.open("a") as f:
        if new:
            f.write("doi\tstage\tskipped\ttokens\tfulltext\tn_answers\tn_quotes_verified\n")
        for r in results:
            f.write(f"{r['doi']}\t{r['stage']}\t{r['skipped']}\t{r['tokens']}\t{r.get('fulltext','')}\t{len(r['answers'])}\t"
                    f"{sum(1 for a in r['answers'].values() if a.get('quote_verified'))}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.papers), delimiter="\t"))
    rows = [r for r in rows if r.get("doi")]
    if a.limit:
        rows = rows[:a.limit]
    Q = questions()
    t0 = time.time(); done = 0; results = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, r, Q) for r in rows]
        for f in futs:
            try:
                results.append(f.result())
            except SystemExit as e:
                print(e); break
            except Exception as e:
                print("error:", e)
            done += 1
            if done % 5 == 0 or done == len(rows):
                el = time.time() - t0
                print(f"{done}/{len(rows)} done, ETA {el/done*(len(rows)-done):.0f}s", flush=True)
    write_notes(results)
    sk = sum(1 for r in results if r["skipped"]); tk = sum(r["tokens"] for r in results)
    print(f"papers {len(results)}, skipped {sk} ({100*sk/max(1,len(results)):.0f}%), tokens {tk}")


if __name__ == "__main__":
    main()
