"""Asks a model all questions through a chat-completions endpoint. Answered questions are skipped, so the command can be repeated.
API_KEY=... python run.py --base-url https://api.example.com/v1 --model NAME [--condition checklist] [--effort medium]"""
import argparse, concurrent.futures as cf, json, os, pathlib, threading, urllib.request
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--base-url", required=True); ap.add_argument("--model", required=True); ap.add_argument("--condition", choices=["plain", "checklist"], default="plain")
ap.add_argument("--effort"); ap.add_argument("--max-tokens", type=int, default=64000); ap.add_argument("--limit-name", default="max_completion_tokens"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="my_answers"); a = ap.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]; f = pathlib.Path(a.out) / a.condition / (a.model.replace("/", "_") + ".jsonl"); f.parent.mkdir(parents=True, exist_ok=True); lock = threading.Lock()
done = {json.loads(l)["id"] for l in f.read_text(encoding="utf-8").splitlines() if l.strip()} if f.exists() else set()
todo = [x for x in map(json.loads, (root / "data" / "items.jsonl").read_text(encoding="utf-8").splitlines()) if x["id"] not in done]
def ask(x):
    body = {"model": a.model, a.limit_name: a.max_tokens, "messages": [{"role": "user", "content": x["prompt_" + a.condition]}], **({"reasoning_effort": a.effort} if a.effort else {})}
    q = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "")})
    with urllib.request.urlopen(q, timeout=3600) as h: r = json.loads(h.read())
    c = r["choices"][0]; row = dict(id=x["id"], status="truncated" if c.get("finish_reason") == "length" else "ok", output_tokens=(r.get("usage") or {}).get("completion_tokens"), text=c["message"].get("content") or "")
    with lock, open(f, "a", encoding="utf-8") as h: h.write(json.dumps(row, ensure_ascii=False) + "\n")
with cf.ThreadPoolExecutor(a.workers) as pool:
    jobs = {pool.submit(ask, x): x["id"] for x in todo}
    for j in cf.as_completed(jobs):
        if j.exception(): print(jobs[j], "failed, run again to repeat:", j.exception())
print(f"answers: {f}\nscore them: python score.py --condition {a.condition} --answers {f.parent}")
