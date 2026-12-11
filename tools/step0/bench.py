"""Step 0 benchmark client: same prompts, same measurement, any OpenAI-compatible server.

Streams /v1/chat/completions and measures, per request:
  ttft   - seconds from send to the first content token
  decode - tokens/s from first to last token (server-reported completion_tokens if given, else chunk count)
Each case runs --runs times; the first run per case is a warm-up and is reported but excluded from the medians.

  python -I bench.py --url http://127.0.0.1:8080 --label llama-d --out results.jsonl
"""
import argparse, json, statistics, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

STORY = "Write a short story (about 400 words) about a lighthouse keeper who finds a message in a bottle."
CODE = ("Write a Python module that implements an LRU cache class with get, put and a max size, "
        "plus unit tests using unittest. Only output the code.")
DOC_INSTR = "Summarise the following text in 5 bullet points, then list 3 questions it leaves open.\n\n"


def doc_prompt(n_words: int) -> str:
    src = (HERE / "doc.txt").read_text(encoding="utf-8") if (HERE / "doc.txt").exists() else ""
    words = src.split()
    if not words:
        raise SystemExit("doc.txt missing: needed for the long-prompt case")
    return DOC_INSTR + " ".join((words * (n_words // len(words) + 1))[:n_words])


def run_one(url, model, prompt, max_tokens, temperature, seed):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": seed,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); t_first = t_last = None; chunks = 0; usage = None; timings = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    chunks += 1
    n = (usage or {}).get("completion_tokens") or chunks
    dec = (n - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first and n > 1 else None
    return {"ttft": (t_first - t0) if t_first else None, "tokens": n, "decode_tps": dec,
            "prompt_tokens": (usage or {}).get("prompt_tokens"), "server_timings": timings}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="default")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--doc-words", type=int, default=3000)
    ap.add_argument("--cases", default="story,code,doc")
    ap.add_argument("--out", default=str(HERE / "results.jsonl"))
    a = ap.parse_args()
    prompts = {"story": STORY, "code": CODE}
    if "doc" in a.cases:
        prompts["doc"] = doc_prompt(a.doc_words)
    summary = {}
    with open(a.out, "a", encoding="utf-8") as f:
        for case in a.cases.split(","):
            res = []
            for i in range(a.runs):
                # a unique first line defeats the server's prompt cache, so every doc run measures prefill
                p = f"[document {i}]\n" + prompts[case] if case == "doc" else prompts[case]
                r = run_one(a.url, a.model, p, a.max_tokens, a.temperature, seed=1000 + i)
                r.update(label=a.label, case=case, run=i, warmup=(i == 0), temperature=a.temperature, ts=time.time())
                f.write(json.dumps(r) + "\n"); f.flush()
                print(f"{a.label:12s} {case:6s} run {i}{' (warm-up)' if i == 0 else ''}: "
                      f"ttft {r['ttft'] or 0:6.2f}s  {r['tokens']:4d} tok  {r['decode_tps'] or 0:6.1f} tok/s")
                res.append(r)
            kept = [r["decode_tps"] for r in res[1:] if r["decode_tps"]]
            summary[case] = statistics.median(kept) if kept else None
            if case == "doc":
                pf = [r["prompt_tokens"] / r["ttft"] for r in res[1:] if r["ttft"] and r["prompt_tokens"]]
                summary["doc_prefill"] = statistics.median(pf) if pf else None
    print("median tok/s (decode per case, doc_prefill = prompt tokens / ttft):",
          {k: round(v, 1) if v else None for k, v in summary.items()})


if __name__ == "__main__":
    main()
