"""Applies check.py to every item: each planted flaw must be found, and nothing may be found in a genuine table."""
import json, pathlib
from check import check, matches
A = [json.loads(l) for l in (pathlib.Path(__file__).resolve().parents[1] / "data" / "items.jsonl").read_text(encoding="utf-8").splitlines()]
found = {x["id"]: check(x["prompt_plain"]) for x in A}
fab = [x for x in A if x["label"] == "fabricated"]; gen = [x for x in A if x["label"] == "genuine"]
ok = sum(all(any(matches(f, k) for f in found[x["id"]]) for k in x["flaws"]) for x in fab)
extra = sum(any(not any(matches(f, k) for k in x["flaws"]) for f in found[x["id"]]) for x in fab)
print(f"fabricated tables with every planted flaw found: {ok} of {len(fab)}; with anything else found: {extra}; genuine tables with a finding: {sum(bool(found[x['id']]) for x in gen)} of {len(gen)}")
