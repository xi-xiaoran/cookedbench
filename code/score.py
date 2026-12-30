"""Scores answers. python score.py [--condition plain|checklist] [--answers FOLDER] [--no-readings]
An answer locates a fabrication if the verdict is "not credible" and the planted place is named; in a composite item every flaw must be named.
The main score counts pairs out of 220: the fabricated table is located and its genuine version is called credible.
Answers whose match is not clear are listed in unclear_<condition>.csv; decisions go into readings/<condition>.csv (model, id, located = 1 or 0)."""
import argparse, collections, csv, json, pathlib, re
root = pathlib.Path(__file__).resolve().parents[1]; A = []
for l in (root / "data" / "items.jsonl").read_text(encoding="utf-8").splitlines():
    x = json.loads(l); A.append(dict(id=x["id"], label="real" if x["label"] == "genuine" else "fake", **{"class": x["class"] or "real"}, twin_id=x["genuine_version"], flaws=x["flaws"], prompt=x["prompt_plain"]))
by = {x["id"]: x for x in A}
MAIN = "joint mean sd ratio cross formula offset linear average digits".split()
def norm(s):
    """one spelling for names: CIFAR100 = CIFAR-100, eta = η, US->FR = US→FR, 128×2 = 128x2"""
    s = str(s).lower().replace("**", "").replace("−", "-").replace("η", "eta").replace("×", "x"); s = re.sub(r"\s*(?:-+>|=+>|→|⟶|➔)\s*", " → ", s)
    s = re.sub(r"[^a-z0-9α-ω%↔→†‡*+.]+", " ", s); return re.sub(r"(?<=[a-zα-ω])(?=\d)|(?<=\d)(?=[a-zα-ω])", " ", s).strip()
soft = lambda s: re.sub(r"[†‡*+.]", " ", norm(s)).split()
# Words that show which kind of flaw is meant. clear() decides whether the automatic result can stand.
WORDS = {"relation": '(constant|identical|fixed|uniform).{0,40}(offset|differ|gap|distance|amount|shift|margin|spacing)|same (offset|differ|gap|distance|amount|shift|margin|spacing)|(offset|differen\\w*|gaps?|shift|margin).{0,60}(constant|same|identical|fixed|practically one|within|all lie|equal)|(plus|minus|add\\w*|subtract\\w*).{0,40}constant|lock ?step|copy of .{0,80}(added|plus|minus|shift)|is .{0,80} to within|\\bminus\\b.{0,80} (is|are|equals) |linear|affine|straight line|\\br2\\b|r²|\\br 2\\b|regress|correlat|collinear|rescal|predict\\w* from|fixed formula|ratio of .{0,120}constant|average of|mean of .{0,120} and |averag\\w+ .{0,80} and |midpoint|midway|half ?way|half the sum|half of the sum|divid\\w+ by (two|2)|proportional',
          "digits": '(last|final|terminal|trailing|closing|ending|least.significant|hundredths|rightmost).{0,25}(digit|decimal|numeral|figure)s?.{0,80}(distribut|frequen|favou?r|far from|cluster|over.?represent|under.?represent|skew|excess|too (many|often|rare)|expected|occur|appear|pattern|uneven|non.?uniform|[0-9])|(digit|numeral) .{0,60}(over.?represent|skew|cluster|too often|expected|as the last)|numbers end in [0-9]|end in [0-9].{0,60}(expected|against|instead)|benford|too many .{0,30}(end|finish)\\w* (in|with)'}
HALF = r"\)\s*/\s*2\b|0\.5\s*[×*x(]"; LINE = r"=\s*(a|[\d.]+)\s*[×*x]\s*.{1,80}[+−-]\s*(b|[\d.]+)"
def tables(prompt):
    out, k = {}, 0
    for block in re.findall(r"(?:^\|.*\n?)+", prompt, re.M):
        L = [[c.strip() for c in l.strip().strip("|").split("|")] for l in block.strip().split("\n")]; k += 1; out[k] = (L[0][1:], [r[0] for r in L[2:]])
    return out
def pick(part, names):
    """names of the table meant by this piece of an answer: exact first, else the longest names contained in it"""
    q = norm(part); hit = [n for n in names if norm(n) == q] or [n for n in names if soft(n) == soft(part)]
    if hit: return hit
    t = " " + " ".join(soft(part)) + " "; got = []
    for n in sorted(names, key=lambda n: -len(n)):
        w = " " + " ".join(soft(n)) + " "
        if len(w) > 2 and w in t: got.append(n); t = t.replace(w, "  #  ")
    return got
def accused(x, a):
    """(table or None, row or *, column or *) for every entry of the cells list"""
    T = tables(x["prompt"]); out = []; C = a.get("cells") or []
    for s in [C] if isinstance(C, str) else C:
        if isinstance(s, dict): s = " / ".join(map(str, s.values()))
        s = " / ".join(map(str, s)) if isinstance(s, list) else str(s); m = re.search(r"table\s*(\d)", s, re.I); ks = [int(m[1])] if m and int(m[1]) in T else list(T); body = re.sub(r"^[^/]*table[^/]*/", "", s, flags=re.I) if "/" in s else s
        cols = list(dict.fromkeys(c for k in ks for c in T[k][0])); rows = list(dict.fromkeys(r for k in ks for r in T[k][1])); P = [p.strip() for p in re.split(r"\s+/\s+", body)]
        best = None      # a row name may itself hold a slash, so every cut is tried
        for i in range(1, len(P)):
            r, c = pick(" / ".join(P[:i]), rows), pick(" / ".join(P[i:]), cols); z = (bool(r) + bool(c), r, c)
            if best is None or z[0] > best[0]: best = z
        if best is None or not best[0]: best = (0, pick(body, rows), pick(body, cols))
        out += [(int(m[1]) if m else None, r, c) for r in best[1] or ["*"] for c in best[2] or ["*"]]
    return out
def located(x, a, fl):
    """Row flaws: the cells list names the planted row (and, when it names a column, one that is involved) and does not accuse half the table.
    Relations: the cells list touches an involved row or column, every involved one is named somewhere in the answer, and a relation is described.
    Digits: the last digits are described."""
    txt = " " + norm(str(a.get("cells") or "") + " ; " + str(a.get("reason", ""))) + " "; c = fl["class"]
    if c == "digits": return bool(re.search(WORDS["digits"], txt))
    T = [[p.strip() for p in s.split(" / ")] for s in fl["cells"]]; T = [[None] + t if not t[0].startswith("Table") and t[0] != "*" else t for t in T]; T = [(t + ["*"])[:3] if len(t) < 3 else [t[0], " / ".join(t[1:-1]), t[-1]] for t in T]
    A = accused(x, a); tb = tables(x["prompt"]); every = list(dict.fromkeys(n for h, r in tb.values() for n in h + r)); said = set(pick(txt, every)) | {n for _, r, k in A for n in (r, k)}
    if c in ("offset", "linear", "average"):
        by_col = T[0][1] == "*"; N = [(t[0], t[2] if by_col else t[1]) for t in T if (t[1] == "*") == by_col and (t[2] if by_col else t[1]) not in ("*", "Avg.")][:3 if c == "average" else 2]
        names = {n for _, n in N}; at = {(r if not by_col else k) for _, r, k in A}
        near = said if x["class"] == "composite" else at or said     # a composite's cells list may hold only the other flaw
        if not (re.search(WORDS["relation"], txt) or re.search(HALF if c == "average" else LINE if c == "linear" else r"(?!)", str(a.get("reason", "")))) or not names & near: return False
        if len({t for t, _ in N}) == 2 and len(tb) > 1 and not (" full" in txt and " half" in txt) and not all(re.search(rf"tables? (1 and )?{t[-1]}", txt) or any(k == int(t[-1]) for k, _, _ in A) for t in {t for t, _ in N} if t and t[-1].isdigit()): return False
        why = norm(a.get("reason", "")); told = set(pick(why, every)) if len(at) > 6 else said     # a long list of cells names nothing by itself
        def loose(n):     # "sym0.2 and sym0.4" for a longer column name
            say = " " + " ".join(soft(why)) + " "; S = [soft(q) for q in names if q != n]; i = next((i for i in range(len(soft(n))) if any(q[:i + 1] != soft(n)[:i + 1] for q in S)), len(soft(n)))
            w, tail = soft(n)[-3:], " ".join(soft(n)[i:])     # tail: the part of the name that tells the planted ones apart
            return n in told or len(tail) > 2 and f" {tail} " in say or len(w) > 1 and any(len(q) > 2 and q.isalpha() or re.search("[a-z]{3}", q) for q in w) and f' {" ".join(w)} ' in say
        return all(map(loose, names))
    rows = {t[1] for t in T if t[1] not in ("*", "")}; cols = {t[2] for t in T if t[2] != "*"}
    if c == "cross": rows = {T[0][1]}
    R = {r for _, r, _ in A if r != "*"}
    if not R: return any(r in said for r in rows) and (not cols or any(k in said for k in cols))     # no usable cells list: the reason decides, and a person reads it
    hit = any(r in rows and (c in ("joint", "ratio", "cross", "copied row", "average column wrong") or k == "*" or not cols or k in cols or any(k in n or n in k for n in cols)) for _, r, k in A)
    more = [[p.strip() for p in q.split(" / ")] for g in x["flaws"] if g is not fl for q in g["cells"]]; mr = {n for q in more for n in q[1:] if n != "*"}; mc = {q[-1] for q in more if len(q) > 1 and q[1] == "*"}
    R = {r for _, r, k in A if r != "*" and (r in rows or r not in mr and k not in mc)}     # cells of the other planted flaws are not shots in the dark
    return hit and len(R) <= max(3, len(tb[1][1]) // 2)


DENIAL = r"\b(no|not|nothing|neither|nor|none|without|isn t|aren t|don t|doesn t|didn t|cannot|normal|fine|ok|okay|unremarkable|plausible|roughly|approximately|evenly|random|consistent|compatible|as expected|look uniform|looks uniform|appear uniform|are uniform|is uniform|uniformly)\b"


def clear(x, a, L):
    """Is the automatic decision beyond doubt? If not, a person reads the answer. Only the plain cases pass:
    a miss is clear when every accused place is recognised and no planted name is mentioned anywhere (digits: nor last digits or endings);
    a row flaw is clearly found when the cells list accuses the planted cell itself, with its column, in the right table, and at most one other row;
    a relation when the cells list marks the planted row or column as a whole (or 3 entries of it), names at most 3 rows or columns, and the reason names all partners;
    a digits flaw when the reason speaks of last digits and of how often they occur."""
    A = accused(x, a); tb = tables(x["prompt"])
    def denied(words):     # "the last digits look uniform", "no constant offset": such a sentence is read by a person
        return any(re.search(words, t) and re.search(DENIAL, t) for t in (" " + " ".join(soft(q)) + " " for q in re.split(r"(?<=[.;!?])\s+|\n", str(a.get("reason", "")))))
    for H, W in tb.values():
        if any(soft(r) == soft(n) and r != n for _, r, q in A for n in W) or any(soft(q) == soft(n) and q != n for _, r, q in A for n in H): return False     # two names that differ by a dagger only
    why = " " + " ".join(soft(str(a.get("reason", "")))) + " "; told = " " + " ".join(soft(str(a.get("cells") or ""))) + why
    for k, hit in zip(x["flaws"], L):
        c = k["class"]; T = [t.split(" / ") for t in k["cells"]]; T = [[t[0], " / ".join(t[1:-1]), t[-1]] if len(t) > 2 else [t[0] if t[0].startswith("Table") else "*", *(t if len(t) == 2 and not t[0].startswith("Table") else ("*", t[-1]))] for t in T]
        R, C = {t[1] for t in T} - {"*", ""}, {t[2] for t in T} - {"*"}
        if c == "digits":
            if hit and (denied(r"digit|decimal|numeral|ending") or all(r != "*" and q != "*" for _, r, q in A) and len(A) <= 2 or not re.search(r"unif|frequen|over ?represent|chi|too often|cluster|skew|favou?r|distribut", why) or re.search(r"multiple|granular|attainab|reachab|1 n\b", why)): return False
            if not hit and re.search(r"digit|decimal|numeral|figure|ending|ends? (in|with)|finish|trailing|rightmost|hundredth", told): return False
            if hit: continue
        named = any(f" {' '.join(soft(n))} " in told for n in R | C)
        if not hit:
            # a miss is clear only when every accused place was recognised and none of it, nor the reason, touches the planted names
            whole = re.search(r"\*|\ball\b|\bentire\b|\bwhole\b|\brow\b|\bcolumn\b", str(a.get("cells") or ""), re.I)
            if named or not A or any(r == "*" and q == "*" or not whole and "*" in (r, q) for _, r, q in A): return False
            continue
        if c in ("offset", "linear", "average"):
            if not re.search(r"constant|\bsame\b|identical|offset|shift|linear|affine|\bline\b|\br 2\b|r²|regress|slope|averag|midpoint|midway|half ?way|\bsum\b|fixed|proportional|plus|\bminus\b", why) or re.search(r"other way round|weakly|not significant", why) or denied(r"constant|offset|linear|averag|midpoint|difference|gap") and re.search(r"\b(no|not|neither|nor|none|isn t|aren t)\b.{0,40}(constant|offset|linear|averag|relation)|(constant|offset|linear|averag|relation)\w*.{0,30}\b(neither|not found|none)\b", why): return False
            col = T[0][1] == "*"; N = [t[2] if col else t[1] for t in T if (t[1] == "*") == col and (t[2] if col else t[1]) not in ("*", "Avg.")][:3 if c == "average" else 2]
            others = {n for g in x["flaws"] if g is not k for t in g["cells"] for n in t.split(" / ")}; mine = [(r, q) if col else (q, r) for _, r, q in A if (q if col else r) in N]; axis = {(q if col else r) for _, r, q in A} - {"*"} - (others - set(N))
            if not (any(o == "*" for o, _ in mine) or len(mine) >= 3) or len(axis) > 3 or not all(f" {' '.join(soft(n))} " in told for n in set(N)): return False
            # a relation of the other axis, written cell by cell, also touches these names
            if mine and not any(o == "*" for o, _ in mine) and not any(f" {' '.join(soft(n))} " in why for n in N): return False
            continue
        good = [(t, r, q) for t, r, q in A if r in R and (q in C or q == "*" and not C) and (t is None and len(tb) == 1 or t is not None and any(p[0] in (f"Table {t}", "*") and p[1] in (r, "*") and p[2] in (q, "*") for p in T))]
        extra = {r for _, r, _ in A} - R - {"*"} - {n for g in x["flaws"] if g is not k for t in g["cells"] for n in t.split(" / ")}
        if x["class"] == "composite": extra = set() if any(g["class"] in ("offset", "linear", "average") for g in x["flaws"]) else extra
        if not good or len(extra) > 1: return False
    return True


def verdict(v):
    v = re.sub(r"[^a-z]+", " ", str(v).lower()).strip(); return None if not v else "not credible" if re.search(r"\b(not|non|isn t|un)\b.{0,12}\bcredible\b|\b(noncredible|incredible|uncredible|notcredible)\b", v) else "credible" if re.search(r"\bcredible\b", v) else None
def parse(t):
    if not re.search(r'"verdict"\s*:', t): t = re.sub(r'"verified"(?=\s*:\s*"(?:not )?credible")', '"verdict"', t)     # a misspelt key; the meaning is plain, and the same rule holds for every model
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip(), flags=re.I); a, b = t.find("{"), t.rfind("}")
    try: z = json.loads(t[a:b + 1], strict=False); assert isinstance(z, dict) and verdict(z["verdict"]); z["verdict"] = verdict(z["verdict"]); return z
    except Exception:
        v = re.findall(r'"?verdict"?[\s*:="]+(not[ _-]credible|credible)', t, re.I); return {"verdict": verdict(v[-1]), "cells": re.findall(r'"([^"]+ / [^"]+)"', t), "reason": t} if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--condition", choices=["plain", "checklist"], default="plain"); ap.add_argument("--answers", help="folder with one <model>.jsonl per model (id, text, and if known status and output_tokens)")
    ap.add_argument("--cap", type=int, default=64000, help="output limit in tokens, reasoning included"); ap.add_argument("--no-readings", action="store_true", help="use the automatic decisions only"); o = ap.parse_args()
    F = pathlib.Path(o.answers) if o.answers else root / "answers" / o.condition; hand = {}
    if not o.no_readings:
        for r in csv.DictReader(open(root / "readings" / f"{o.condition}.csv", encoding="utf-8")): hand[r["model"], r["id"]] = r["located"] == "1"
    main_ = [x for x in A if x["label"] == "fake" and x["class"] != "easy"]; unclear = []
    print(f"{'model':22}{'pairs':>9}{'arithmetic':>12}{'pattern':>9}{'composite':>11}{'easy':>7}{'accused':>10}{'unclear':>9}")
    for f in sorted(F.glob("*.jsonl")):
        R = {}; said = {}; n = 0
        for l in f.read_text(encoding="utf-8").split("\n"):
            if not l.strip(): continue
            r = json.loads(l); x = by.get(r["id"])
            if not x: continue
            z = parse(r["text"]) if r.get("text") and r.get("status", "ok") == "ok" and (r.get("output_tokens") or 0) < o.cap else None
            if not z: R[x["id"]] = False; continue
            no = z["verdict"] == "not credible"
            if x["label"] == "real": said[x["id"]] = no; R[x["id"]] = not no; continue
            if not no: R[x["id"]] = False; continue
            L = [located(x, z, k) for k in x["flaws"]]; auto = all(L) if x["class"] == "composite" else any(L)
            if (f.stem, x["id"]) not in hand and not clear(x, z, L): n += 1; unclear.append([f.stem, x["id"], x["class"], int(auto), " | ".join(k["note"] for k in x["flaws"]), json.dumps(z.get("cells"), ensure_ascii=False), str(z.get("reason"))])
            R[x["id"]] = hand.get((f.stem, x["id"]), auto)
        if set(by) - set(R): print(f"{f.stem}: {len(set(by) - set(R))} items have no answer and count as wrong")
        pairs = lambda C: sum(R.get(x["id"], False) and R.get(x["twin_id"], False) for x in main_ if x["class"] in C)
        print(f"{f.stem:22}{pairs(MAIN + ['composite']):>5}/220{pairs(MAIN[:6]):>8}/120{pairs(MAIN[6:]):>6}/80{pairs(['composite']):>8}/20{sum(R.get(x['id'], False) for x in A if x['class'] == 'easy'):>4}/20{sum(said.values()):>6}/{len(said):<3}{n:>9}")
    with open(f"unclear_{o.condition}.csv", "w", newline="", encoding="utf-8") as h: w = csv.writer(h); w.writerow(["model", "id", "class", "automatic", "planted", "cells", "reason"]); w.writerows(unclear)


if __name__ == "__main__": main()
