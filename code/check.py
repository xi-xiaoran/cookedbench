#!/usr/bin/env python3
"""check(prompt) reads only the text of a prompt and returns the flaws that it can prove. Run verify.py to apply it to all items."""
import itertools, json, math, re, sys, time
from functools import lru_cache
import os
import numpy as np
from numba import njit
from scipy.stats import chi2

NOTES = []          # things that could not be checked (reset per prompt)

# ------------------------------------------------------------------ parsing
CELL = re.compile(r'^([+\-]?(?:\d+\.?\d*|\.\d+))\s*(?:(?:±|\+/-)\s*(-?\d*\.?\d+)|\(\s*(-?\d*\.?\d+)\s*\))?$')


def cell(s):
    s = s.replace('−', '-').replace('**', '').replace('%', '').strip()
    m = CELL.match(s)
    if not m: return None
    v = m.group(1); d = len(v.split('.')[1]) if '.' in v else 0
    sd = m.group(2) or m.group(3)
    sdd = (len(sd.split('.')[1]) if '.' in sd else 0) if sd else 0
    return dict(m=float(v), d=d, s=None if sd is None else float(sd), sd=sdd,
                ld=v[-1], sld=sd[-1] if sd else None)


def parse(txt):
    lines = txt.split('\n'); tabs = []; title = None; i = 0; first = None
    while i < len(lines):
        l = lines[i].strip()
        if re.match(r'^Table \d+', l): title = l
        if l.startswith('|'):
            if first is None: first = i
            block = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                block.append([c.strip() for c in lines[i].strip().strip('|').split('|')]); i += 1
            head = block[0]; rows = [r for r in block[1:] if not all(re.fullmatch(r':?-+:?', c) for c in r)]
            no = int(re.match(r'^Table (\d+)', title).group(1)) if title else len(tabs) + 1
            tabs.append(dict(no=no, title=title or '', cols=head[1:], rows=[r[0] for r in rows],
                             raw=[(r[1:] + [''] * len(head))[:len(head) - 1] for r in rows]))
            title = None; continue
        i += 1
    for t in tabs: t['c'] = [[cell(x) for x in r] for r in t['raw']]
    setup = '\n'.join(lines[:first]) if first is not None else txt
    setup = setup.split('Use only the information given. Do not assume settings that are not stated.')[-1]
    setup = re.split(r'\nTable \d+', setup)[0]
    return setup, tabs


METS = [(r'(?:HR|Hit(?: Ratio)?)@(\d+)', 'hr'), (r'Recall@(\d+)', 'recall'), (r'NDCG@(\d+)', 'ndcg'), (r'MRR@(\d+)', 'mrrk'),
        (r'(?:H|Hits)@(\d+)', 'hits'), (r'(?:Sens(?:itivity)?|TPR|Recall)', 'sens'), (r'(?:Spec(?:ificity)?|TNR)', 'spec'),
        (r'(?:Balanced[ _]Acc(?:uracy)?|balanced_acc)', 'bacc'), (r'(?:Acc(?:uracy)?|acc_frac(?:tion)?)', 'acc'),
        (r'(?:Weighted[ -]F1|f1_weighted)', 'f1w'), (r'(?:Macro[ -]F1|f1_macro)', 'f1m'), (r'F1(?:[ -]score)?', 'f1'),
        (r'(?:AUROC|AUC|ROC-AUC)', 'auc'), (r'(?:AUPRC|AUPR)', 'aupr'), (r'AP', 'ap'), (r'MCC', 'mcc'), (r'Brier', 'brier'),
        (r'(?:Prec(?:ision)?|PPV)', 'prec'), (r'IoU', 'iou'), (r'Jaccard', 'iou'), (r'(?:Dice|DSC)', 'dice'), (r'MRR', 'mrr'),
        (r'RMSE', 'rmse'), (r'(?:R2|R²|R\^2)', 'r2'), (r'MSE', 'mse'), (r'(?:Error|Err)', 'error')]


def split_metric(h):
    """(dataset, metric, K) from a header such as 'Pima Sens', 'Beauty NDCG@10', 'WN18 H@1'."""
    for pat, name in METS:
        m = re.search(r'(?:^|[\s_])' + pat + r'$', h, re.I)
        if m: return h[:m.start()].strip(), name, int(m.group(1)) if m.groups() else None
    return h, None, None


def is_avg(h): return bool(re.match(r'^(avg|average|mean)\b', h.strip(), re.I))


class Ctx:
    def __init__(self, txt):
        self.txt = txt; self.setup, self.tabs = parse(txt); s = self.setup
        self.sample_only = bool(re.search(r'sample standard deviation|n\s*[−-]\s*1', s)) and 'divide by n or' not in s
        self.cross = len(self.tabs) == 3 and bool(re.search(r'\bgain', txt, re.I))
        self.single = None
        m = re.search(r'The metric is ([^.]*?(?:\([^)]*\))?)\. ', s)
        if m: self.single = 'RMSE' if m.group(1) == 'root mean squared error' else m.group(1)
        elif re.search(r'Test accuracy(?: \(%\))? of', s): self.single = 'classification accuracy (%)'
        m = re.search(r'Test-set sizes?: (.*?)(?:\. Each |\. Blank |\.\s*\n|\.$)', s, re.S)
        self.testseg = m.group(1) if m else ''
        m = re.search(r'Number of runs: (.*?)(?:\. Test-set|\. Each |\.\s*\n)', s, re.S)
        self.runseg = m.group(1) if m else ''
        m = (re.search(r'standard deviation over (?:the )?(\d+) (?!or\b)', s) or re.search(r'over the (\d+) runs', s)
             or re.search(r'trained (\d+) times', s) or re.search(r'over (\d+) (?:runs|seeds|trials|random seeds)\b', s))
        self.runs = int(m.group(1)) if m else None

    def runs_for(self, h):
        if self.runs: return self.runs
        m = re.search(r'(?:^|, )' + re.escape(h) + r': (\d+)(?=,|\.|$)', self.runseg)
        return int(m.group(1)) if m else None

    def counts_for(self, ds):
        """(positives, negatives) of a dataset."""
        s = self.setup
        if ds:
            m = re.search(re.escape(ds) + r'\s*(?:\d+\s*)?\((\d+) positives?(?:,| and) (\d+) negatives?\)', s)
            if m: return int(m.group(1)), int(m.group(2))
        all_ = set(re.findall(r'(\d+) positives?(?:,| and) (\d+) negatives?', s))
        if len(all_) == 1:
            a, b = all_.pop(); return int(a), int(b)
        return None

    def n_for(self, h):
        for name in (h, split_metric(h)[0]):
            if not name: continue
            e = re.escape(name)
            m = re.search(r'(?:^|, )' + e + r' (\d+)(?=,|\.|$)', self.testseg)
            if m: return int(m.group(1))
            m = re.search(r'(\d+) \(' + e + r'\)', self.setup)
            if m: return int(m.group(1))
            m = re.search(r'Test cases: [^\n]*?(?<![\w-])' + e + r' (\d+)\b', self.setup)
            if m: return int(m.group(1))
        # "6000 cases for A, and 2000, 5000 and 8000 for B x, y and z": sizes and settings listed in the same order
        base = h.split(', ')[0]; lst = lambda t: [q.strip() for q in re.split(r', | and ', t) if q.strip()]
        m = re.search(r'test sets have (\d+) cases for ([^,]+), and ([\d, and]+?) for (\S+) ([^.]+?)\.', self.setup)
        if m:
            if base == m.group(2): return int(m.group(1))
            size = dict(zip([m.group(4) + ' ' + q for q in lst(m.group(5))], lst(m.group(3))))
            if base in size: return int(size[base])
        m = re.search(r'the test set has (\d+) (?:cases|examples|samples)', self.setup)
        return int(m.group(1)) if m else None


def columns(ctx):
    """Every numeric column with its dataset, metric, scale (100 or 1), n, runs."""
    out = []
    for ti, t in enumerate(ctx.tabs):
        for j, h in enumerate(t['cols']):
            cs = [r[j] for r in t['c']]; vals = [c['m'] for c in cs if c]
            if not vals: continue
            ds, met, K = split_metric(h)
            if met is None:
                title = re.sub(r'^Table \d+\.?\s*', '', t['title'])
                for pat, name in ((r'F1', 'f1'), (r'accuracy', 'acc'), (r'error', 'error'), (r'AUC', 'auc'), (r'precision', 'prec')):
                    if re.search(pat, title, re.I): met = name; break
                if met is None and ctx.single:
                    sm = ctx.single.lower()
                    met = ('bacc' if 'balanced' in sm else 'acc' if 'accuracy' in sm else 'error' if 'error' in sm else
                           'auc' if 'roc curve' in sm else 'f1' if 'f1' in sm else 'mcc' if 'matthews' in sm else sm)
                    ds = h
            single_metric = ctx.single is not None
            if single_metric: ds = h
            frac = float(np.median(np.abs(vals))) <= 1.0 + 1e-9        # median: one impossible 1.029 must not rescale a column
            if ctx.single and '(0-1)' in ctx.single: scale = 1
            elif ctx.single and '(%)' in ctx.single: scale = 100
            else: scale = 1 if frac else 100
            n = ctx.n_for(h)
            # test sizes give the lattice only for plain accuracy / error
            if met not in ('acc', 'error') or re.search('balanced', ctx.single or '', re.I): n = None
            out.append(dict(ti=ti, j=j, h=h, ds=ds, met=met, K=K, scale=scale, n=n, R=ctx.runs_for(h), cells=cs,
                            avg=is_avg(h), frac=frac))
    return out


def loc(ctx, ti, row, col):
    t = ctx.tabs[ti]
    return f"Table {t['no']} / {t['rows'][row] if row != '*' else '*'} / {t['cols'][col] if col != '*' else '*'}"


def F(out, cls, where, detail, strength='impossible'):
    out.append({'class': cls, 'where': where, 'detail': detail, 'strength': strength})


# ------------------------------------------------------------------ lattice
def half(d): return 0.5 * 10.0 ** -d + 1e-9


def totals(m, d, n, R, scale):
    """All integers T with scale*T/(R n) printing as m."""
    h = half(d); lo = math.ceil((m - h) * R * n / scale - 1e-7); hi = math.floor((m + h) * R * n / scale + 1e-7)
    return [t for t in range(max(lo, 0), min(hi, R * n) + 1)]


@njit(cache=True)
def vec_search(T, n, R, lo, hi, out):
    """Nondecreasing R-tuples in [0,n] with sum T and lo <= sum of squares <= hi. out has shape (cap,R).
    cap==0: stop at the first one and return 1."""
    cap = out.shape[0]; cnt = 0
    x = np.zeros(R, np.int64); s = np.zeros(R + 1, np.int64); q = np.zeros(R + 1, np.int64)
    top = np.zeros(R, np.int64)
    i = 0; fresh = True
    mean = T / R
    w = math.sqrt(max(hi - T * T / R, 0.0)) + 1.0
    while i >= 0:
        d = R - i
        if fresh:
            low = max(0, int(math.floor(mean - w)))
            if i > 0 and x[i - 1] > low: low = x[i - 1]
            low = max(low, T - s[i] - (d - 1) * n)
            x[i] = low - 1
            top[i] = min(n, (T - s[i]) // d)
        x[i] += 1
        if x[i] > top[i]:
            i -= 1; fresh = False; continue
        s[i + 1] = s[i] + x[i]; q[i + 1] = q[i] + x[i] * x[i]
        if d == 1:
            if s[i + 1] == T and lo <= q[i + 1] <= hi:
                if cap == 0: return 1
                if cnt < cap: out[cnt] = x
                cnt += 1
            fresh = False; continue
        rest = T - s[i + 1]
        if q[i + 1] + rest * rest / (d - 1) > hi + 1e-6:
            fresh = False; continue
        i += 1; fresh = True
    return cnt


@njit(cache=True)
def dp_search(R, r, dmin, dmax, Qlo, Qhi):
    """Is there a set of R integers d in [dmin,dmax] with sum r and Qlo <= sum d^2 <= Qhi?"""
    S = int(math.sqrt(R * Qhi)) + 2
    cur = np.zeros((2 * S + 1, Qhi + 1), np.bool_); cur[S, 0] = True
    for it in range(R):
        new = np.zeros((2 * S + 1, Qhi + 1), np.bool_)
        for d in range(dmin, dmax + 1):
            q = d * d
            if q > Qhi: continue
            for a in range(2 * S + 1):
                b = a + d
                if b < 0 or b > 2 * S: continue
                for k in range(Qhi + 1 - q):
                    if cur[a, k]: new[b, k + q] = True
        cur = new
    if r + S < 0 or r + S > 2 * S: return False
    for k in range(Qlo, Qhi + 1):
        if cur[S + r, k]: return True
    return False


@lru_cache(maxsize=None)
def sd_exists(T, n, R, lo_c, hi_c, pop):
    """Do R counts in [0,n] with total T have an SD (in count units) within [lo_c, hi_c]?"""
    c = int(round(T / R)); r = T - R * c
    for df in ([R - 1, R] if pop else [R - 1]):
        Qlo = math.ceil(df * max(lo_c, 0) ** 2 + r * r / R - 1e-7); Qhi = math.floor(df * hi_c ** 2 + r * r / R + 1e-7)
        if Qlo % 2 != r % 2: Qlo += 1
        if Qhi % 2 != r % 2: Qhi -= 1
        Qlo = max(Qlo, abs(r))
        if Qhi < Qlo: continue
        ncand = (Qhi - Qlo) // 2 + 1
        room = min(c, n - c)
        if R >= 5 and ncand >= 40 and room ** 2 > 2 * Qlo: return True
        if R <= 5:
            T2 = 2 * c * r + R * c * c        # sum k^2 = sum d^2 + 2 c r + R c^2
            if vec_search(T, n, R, Qlo + T2, Qhi + T2, np.zeros((0, R), np.int64)): return True
        else:
            if Qhi > 6000:
                if ncand >= 10 and room ** 2 > 2 * Qlo: return True
                if Qhi > 60000: NOTES.append(f'SD not enumerated (T={T}, n={n}, R={R})'); return True
            D = math.isqrt(Qhi)
            if dp_search(R, r, max(-c, -D), min(n - c, D), Qlo, Qhi): return True
    return False


def check_cells(ctx, cols, out):
    """Ranges, attainable means, attainable SDs."""
    pop = not ctx.sample_only
    for c in cols:
        met, scale = c['met'], c['scale']
        lo = hi = None
        if met in ('acc', 'bacc', 'auc', 'aupr', 'ap', 'f1', 'f1w', 'f1m', 'sens', 'spec', 'prec', 'error', 'hr', 'recall', 'ndcg',
                   'mrr', 'mrrk', 'hits', 'iou', 'dice'): lo, hi = 0, scale
        elif met == 'mcc': lo, hi = -scale, scale
        elif met in ('rmse', 'mse', 'brier'): lo, hi = 0, None
        elif met == 'r2': lo, hi = None, 1 if c['frac'] else 100
        if lo is None and hi is None and re.search(r'\(%\)|in percent', ctx.setup): lo, hi = 0, 100
        for i, x in enumerate(c['cells']):
            if not x or c['avg']: continue
            where = [loc(ctx, c['ti'], i, c['j'])]
            if (lo is not None and x['m'] < lo - 1e-9) or (hi is not None and x['m'] > hi + 1e-9):
                F(out, 'range', where, f"mean {x['m']} outside [{lo},{hi}]"); continue
            R = c['R']
            if x['s'] is not None and x['s'] < 0: F(out, 'range', where, f"negative SD {x['s']}"); continue
            if x['s'] is not None and lo is not None and hi is not None and R and R > 1:
                if x['s'] > (hi - lo) / 2 * math.sqrt(R / (R - 1)) + half(x['sd']):
                    F(out, 'range', where, f"SD {x['s']} too large for the range"); continue
            n = c['n']
            if not (n and R and n * R < 10000): continue
            T = totals(x['m'], x['d'], n, R, scale)
            if not T:
                F(out, 'mean', where, f"mean {x['m']} is not k/{n * R} (n={n}, runs={R})"); continue
            if x['s'] is None or R < 2: continue
            h = half(x['sd']); u = n / scale
            if not any(sd_exists(t, n, R, max(x['s'] - h, 0) * u, (x['s'] + h) * u, pop) for t in T):
                F(out, 'sd', where, f"SD {x['s']} impossible for mean {x['m']} (n={n}, runs={R})")


def check_avg(ctx, cols, out):
    if not re.search(r'Avg\.? is the unweighted mean', ctx.setup): return
    for ti, t in enumerate(ctx.tabs):
        cc = [c for c in cols if c['ti'] == ti]; av = [c for c in cc if c['avg']]; data = [c for c in cc if not c['avg']]
        if len(av) != 1: continue
        for i in range(len(t['rows'])):
            a = av[0]['cells'][i]; lo = hi = 0.0; ok = True
            for c in data:
                x = c['cells'][i]
                if not x: ok = False; break
                l, h = x['m'] - half(x['d']), x['m'] + half(x['d'])
                if c['n'] and c['R']:
                    T = totals(x['m'], x['d'], c['n'], c['R'], c['scale'])
                    if T: l, h = c['scale'] * T[0] / c['R'] / c['n'], c['scale'] * T[-1] / c['R'] / c['n']
                lo += l; hi += h
            if not ok or not a or not data: continue
            lo /= len(data); hi /= len(data)
            if hi < a['m'] - half(a['d']) - 1e-9 or lo > a['m'] + half(a['d']) + 1e-9:
                F(out, 'avg', [loc(ctx, ti, i, av[0]['j'])] + [loc(ctx, ti, i, c['j']) for c in data],
                  f"Avg {a['m']} but the mean of the row is in [{lo:.4f},{hi:.4f}]")


# ------------------------------------------------------------------ binary tables
PERMS = {R: np.array(list(itertools.permutations(range(R))), np.int64) for R in range(2, 7)}


@njit(cache=True)
def joint_search(A, B, P, N, perms, qlo, qhi, f, g, has_acc, has_f, has_p):
    """A: possible tp vectors, B: tn vectors (both sorted). qlo..qhi bound sum (tp+tn)^2.
    f,g = (mean_lo, mean_hi, ss_lo, ss_hi) for F1 and precision as fractions (ss = sum of squared deviations).
    Returns okAcc, okF (without Acc), okAll."""
    R = A.shape[1]; okA = not has_acc; okF = not (has_f or has_p); okAll = False
    v = np.zeros(R); u = np.zeros(R)
    for i in range(A.shape[0]):
        a = A[i]
        for j in range(B.shape[0]):
            b = B[j]; base = 0; up = 0; dn = 0
            for k in range(R):
                base += a[k] * a[k] + b[k] * b[k]; up += a[k] * b[k]; dn += a[k] * b[R - 1 - k]
            can = (not has_acc) or (base + 2 * dn <= qhi and base + 2 * up >= qlo)
            if not can and okF: continue
            for p in range(perms.shape[0]):
                acc = True
                if has_acc:
                    q = base
                    for k in range(R): q += 2 * a[k] * b[perms[p, k]]
                    acc = qlo <= q <= qhi
                    if acc: okA = True
                    if not acc and okF: continue
                good = True
                if has_f:
                    s = 0.0
                    for k in range(R):
                        t = b[perms[p, k]]; v[k] = 2.0 * a[k] / (a[k] + P + N - t) if a[k] + P + N - t > 0 else 0.0; s += v[k]
                    s /= R
                    if s < f[0] or s > f[1]: good = False
                    else:
                        ss = 0.0
                        for k in range(R): ss += (v[k] - s) ** 2
                        good = f[2] <= ss <= f[3]
                if good and has_p:
                    s = 0.0
                    for k in range(R):
                        t = b[perms[p, k]]; u[k] = a[k] / (a[k] + N - t) if a[k] + N - t > 0 else 0.0; s += u[k]
                    s /= R
                    if s < g[0] or s > g[1]: good = False
                    else:
                        ss = 0.0
                        for k in range(R): ss += (u[k] - s) ** 2
                        good = g[2] <= ss <= g[3]
                if good:
                    okF = True
                    if acc: okAll = True; return True, True, True
    return okA, okF, okAll


def vectors(T, n, R, x, scale, pop):
    """All count vectors matching mean total T and printed SD."""
    h = half(x['sd']); u = n / scale; res = []
    lo_c, hi_c = max(x['s'] - h, 0) * u, (x['s'] + h) * u
    for df in ([R - 1, R] if pop else [R - 1]):
        lo = math.ceil(df * lo_c ** 2 + T * T / R - 1e-6); hi = math.floor(df * hi_c ** 2 + T * T / R + 1e-6)
        if hi < lo: continue
        cnt = vec_search(T, n, R, lo, hi, np.zeros((1, R), np.int64))
        if cnt > 200000: return None
        buf = np.zeros((max(cnt, 1), R), np.int64); vec_search(T, n, R, lo, hi, buf); res.append(buf[:cnt])
    if not res: return np.zeros((0, R), np.int64)
    return np.unique(np.concatenate(res), axis=0)


def stat_bounds(x, R, pop):
    if x is None: return np.zeros(4)
    hm = half(x['d']); ml, mh = (x['m'] - hm) / x['_sc'], (x['m'] + hm) / x['_sc']
    if x['s'] is None: return np.array([ml, mh, 0.0, 1e9])
    h = half(x['sd']); lo = max(x['s'] - h, 0) / x['_sc']; hi = (x['s'] + h) / x['_sc']
    return np.array([ml, mh, (R - 1) * lo ** 2 - 1e-12, (R if pop else R - 1) * hi ** 2 + 1e-12])


def binary_groups(ctx, cols):
    """{(dataset, row name): {metric: (column, row index)}} for every dataset that has Sens and Spec."""
    dsets = {c['ds'] for c in cols if c['met'] == 'sens'} & {c['ds'] for c in cols if c['met'] == 'spec'}
    G = {}
    for c in cols:
        if c['met'] in ('sens', 'spec', 'acc', 'f1', 'prec'):
            ds = c['ds']
            if len(dsets) == 1 and ds not in dsets and len({x['ds'] for x in cols if x['met'] == c['met']}) == 1: ds = next(iter(dsets))
            if ds not in dsets: continue
            for i, name in enumerate(ctx.tabs[c['ti']]['rows']):
                if c['cells'][i]: G.setdefault((ds, name), {})[c['met']] = (c, i)
    return G


def check_binary(ctx, cols, out):
    G = binary_groups(ctx, cols); pop = not ctx.sample_only; free = {}
    for (ds, row), g in G.items():
        if 'sens' not in g or 'spec' not in g: continue
        cnt = ctx.counts_for(ds)
        if not cnt:
            free.setdefault(ds, []).append((row, g)); continue
        P, N = cnt; n = P + N
        x = {k: dict(c['cells'][i], _sc=c['scale']) for k, (c, i) in g.items()}
        where = {k: loc(ctx, c['ti'], i, c['j']) for k, (c, i) in g.items()}
        sc = g['sens'][0]['scale']; R = g['sens'][0]['R'] or 1
        size = {'sens': P, 'spec': N, 'acc': n}; T = {}; bad = False
        for k in ('sens', 'spec', 'acc'):
            if k not in x: continue
            T[k] = totals(x[k]['m'], x[k]['d'], size[k], R, sc)
            if not T[k]:
                F(out, 'mean', [where[k]], f"{k} {x[k]['m']} is not k/{size[k] * R}"); bad = True; continue
            if x[k]['s'] is not None and R > 1:
                h = half(x[k]['sd']); u = size[k] / sc
                if not any(sd_exists(t, size[k], R, max(x[k]['s'] - h, 0) * u, (x[k]['s'] + h) * u, pop) for t in T[k]):
                    F(out, 'sd', [where[k]], f"{k} SD {x[k]['s']} impossible alone"); bad = True
        if bad: continue
        if 'acc' in T:
            sums = {a + b for a in T['sens'] for b in T['spec']}
            if not sums & set(T['acc']):
                F(out, 'joint', [where[k] for k in ('sens', 'spec', 'acc')], 'Acc mean does not follow from Sens and Spec'); continue
        if R == 1:
            tp, tn = T['sens'][0], T['spec'][0]
            exact = {'prec': tp / (tp + N - tn) if tp + N - tn else None, 'f1': 2 * tp / (tp + P + N - tn)}
            for k in ('prec', 'f1'):
                if k in x and exact[k] is not None and len(T['sens']) == len(T['spec']) == 1 and abs(sc * exact[k] - x[k]['m']) > half(x[k]['d']):
                    F(out, 'formula', [where[k]], f"{k} {x[k]['m']} but the counts give {sc * exact[k]:.4f}")
        if x['sens']['s'] is None or x['spec']['s'] is None or R < 2:
            continue
        if 'acc' in x and x['acc']['s'] is not None:
            a = [max(0, P * (x['sens']['s'] + e * half(x['sens']['sd']))) / n for e in (-1, 1)]
            b = [max(0, N * (x['spec']['s'] + e * half(x['spec']['sd']))) / n for e in (-1, 1)]
            s, h = x['acc']['s'], half(x['acc']['sd']); slack = math.sqrt(R / (R - 1)) if pop else 1
            if s - h > (a[1] + b[1]) * slack or s + h < max(0, a[0] - b[1], b[0] - a[1]) / slack:
                F(out, 'joint', [where[k] for k in ('sens', 'spec', 'acc')], f"Acc SD {s} outside the triangle bounds"); continue
        extra = [k for k in ('acc', 'f1', 'prec') if k in x]
        if not extra: continue
        if R not in PERMS: NOTES.append(f'joint not checked (runs={R})'); continue
        cand = []
        for t1 in T['sens']:
            for t2 in T['spec']:
                if 'acc' in T and t1 + t2 not in T['acc']: continue
                A = vectors(t1, P, R, x['sens'], sc, pop); B = vectors(t2, N, R, x['spec'], sc, pop)
                cand.append((t1 + t2, A, B))
        if any(A is None or B is None or len(A) * len(B) * len(PERMS[R]) > 6e9 for _, A, B in cand):
            NOTES.append(f'joint too large: {ds} {row}'); continue
        okA = okF = okAll = False
        for K, A, B in cand:
            qlo, qhi = 0, 10 ** 15
            has_acc = 'acc' in x and x['acc']['s'] is not None
            if has_acc:
                h = half(x['acc']['sd']); u = n / sc
                qlo = math.ceil((R - 1) * (max(x['acc']['s'] - h, 0) * u) ** 2 + K * K / R - 1e-6)
                qhi = math.floor((R if pop else R - 1) * ((x['acc']['s'] + h) * u) ** 2 + K * K / R + 1e-6)
            r = joint_search(A, B, P, N, PERMS[R], qlo, qhi, stat_bounds(x.get('f1'), R, pop), stat_bounds(x.get('prec'), R, pop),
                             has_acc, 'f1' in x, 'prec' in x)
            okA |= r[0]; okF |= r[1]; okAll |= r[2]
            if okAll: break
        if not okAll:
            what = ('Sens+Spec+Acc' if not okA else 'Sens+Spec+F1/Prec' if not okF else 'Sens+Spec+Acc+F1 together')
            F(out, 'joint', [where[k] for k in ['sens', 'spec'] + extra], f"no {R} runs give {what}")
    for ds, rows in free.items(): check_ratio(ctx, ds, rows, out)


def check_ratio(ctx, ds, rows, out):
    """No class counts: the share of positives implied by (Acc-Spec)/(Sens-Spec) must be the same in every row."""
    iv = []
    for row, g in rows:
        if 'acc' not in g: continue
        (cs, i), (cp, j), (ca, k) = g['sens'], g['spec'], g['acc']
        s, p, a = cs['cells'][i], cp['cells'][j], ca['cells'][k]
        h = half(a['d']) + half(s['d']); d = s['m'] - p['m']; t = a['m'] - p['m']
        lo, hi = 0.0, 1.0
        if abs(d) > 1e-9:
            e = sorted([(t - h) / d, (t + h) / d]); lo, hi = max(lo, e[0]), min(hi, e[1])
        elif abs(t) > h: lo, hi = 1.0, 0.0
        iv.append((lo, hi, row, g))
    if not iv: return
    cells = lambda g: [loc(ctx, c['ti'], i, c['j']) for c, i in g.values()]
    pts = [v for l, h, *_ in iv if l <= h for v in (l, h)]
    best = max(pts, key=lambda q: sum(l - 1e-12 <= q <= h + 1e-12 for l, h, *_ in iv), default=None)
    bad = [x for x in iv if best is None or not (x[0] - 1e-12 <= best <= x[1] + 1e-12)]
    for l, h, row, g in bad:
        F(out, 'ratio', cells(g), f"{ds}: implied share of positives [{l:.4f},{h:.4f}] disagrees with the other rows ({best})")
    good = [x for x in iv if x not in bad]
    if not good: return
    plo, phi = max(x[0] for x in good), min(x[1] for x in good)
    for _, _, row, g in good:
        (cs, i), (cp, j) = g['sens'], g['spec']; s, p = cs['cells'][i], cp['cells'][j]; sc = cs['scale']
        for k in ('f1', 'prec'):
            if k not in g: continue
            c, r = g[k]; x = c['cells'][r]
            P = np.linspace(plo, phi, 41)[:, None, None]
            S = np.linspace(s['m'] - half(s['d']), s['m'] + half(s['d']), 3)[None, :, None] / sc
            Q = np.linspace(p['m'] - half(p['d']), p['m'] + half(p['d']), 3)[None, None, :] / sc
            tp, fp = P * S, (1 - P) * (1 - Q)
            with np.errstate(all='ignore'):
                v = sc * (2 * tp / (tp + P + fp) if k == 'f1' else tp / (tp + fp))
            v = v[np.isfinite(v)]
            if not len(v): continue
            sds = ((s['s'] or 0) ** 2 + (p['s'] or 0) ** 2) * (100 / sc) ** 2
            tol = half(x['d']) + ((0.05 + 3 * sds / 50) * sc / 100 if s['s'] is not None else 0)
            if x['m'] < v.min() - tol or x['m'] > v.max() + tol:
                F(out, 'ratio', cells(g), f"{ds}: {k} {x['m']} but the share of positives implies [{v.min():.3f},{v.max():.3f}]")


# ------------------------------------------------------------------ cross layout
def check_cross(ctx, cols, out):
    t1, t2, t3 = ctx.tabs
    c1 = [c for c in cols if c['ti'] == 0 and not c['avg']]
    c2 = [c for c in cols if c['ti'] == 1]; c3 = [c for c in cols if c['ti'] == 2]
    if not (c1 and c2 and c3): NOTES.append('cross layout not understood'); return
    c2, c3 = c2[-1], c3[-1]; k = len(c1) + 1
    dec = max(x['d'] for c in c1 for x in c['cells'] if x); u = 10.0 ** -dec
    base = None
    m = [(len(r), r) for r in t1['rows'] if re.search(r'(?:over|than|baseline,?(?: method)?(?: is)?) (?:the )?(?:baseline )?' + re.escape(r) + r'(?![\w+-])',
                                                     ctx.txt)]
    if m: base = max(m)[1]
    sets = []
    for i, name in enumerate(t1['rows']):
        xs = [c['cells'][i] for c in c1]
        i2 = t2['rows'].index(name) if name in t2['rows'] else None
        a = c2['cells'][i2] if i2 is not None else None
        if a is None or any(x is None for x in xs): continue
        S = sum(x['m'] for x in xs); h = half(a['d'])
        D = range(math.ceil((k * (a['m'] - h) - S) / u - 1e-6), math.floor((k * (a['m'] + h) - S) / u + 1e-6) + 1)
        cells = [loc(ctx, 1, i2, c2['j'])]
        if len(D) and (D[-1] * u < -1e-9 or D[0] * u > c1[0]['scale'] + 1e-9):
            F(out, 'cross', cells, f"hidden column of {name} would be {D[0] * u:.{dec}f}, outside the range")
        i3 = t3['rows'].index(name) if name in t3['rows'] else None
        g = c3['cells'][i3] if i3 is not None else None
        if g:
            hg = half(g['d'])
            G = range(math.ceil((g['m'] - hg) / u - 1e-6), math.floor((g['m'] + hg) / u + 1e-6) + 1)
            if len(D) and len(G):
                sets.append((name, set(range(D[0] - G[-1], D[-1] - G[0] + 1)), cells + [loc(ctx, 2, i3, c3['j'])]))
        if name == base: sets.append((name, set(D), cells))
    if len(sets) < 2: NOTES.append('cross: fewer than 2 rows'); return
    count = {}
    for _, s, _ in sets:
        for v in s: count[v] = count.get(v, 0) + 1
    if not count: return
    best = max(count, key=count.get)
    for name, s, cells in sets:
        if best not in s:
            F(out, 'cross', cells, f"{name}: Tables 1-3 imply a baseline value on the hidden column of "
              f"{min(s, default=0) * u:.{dec}f}..{max(s, default=0) * u:.{dec}f}, the other rows give {best * u:.{dec}f}")


# ------------------------------------------------------------------ metric identities
def check_formula(ctx, cols, out):
    G = {}
    positive = bool(re.search(r'positive class|\bbinary\b', ctx.setup, re.I))
    wanted = {'iou', 'dice', 'hr', 'ndcg', 'mrrk', 'mrr', 'hits', 'recall', 'rmse', 'r2'}
    if positive: wanted |= {'sens', 'spec', 'prec', 'f1', 'auc'}
    for c in cols:
        if c['met'] in wanted and not c['avg']:
            for i, name in enumerate(ctx.tabs[c['ti']]['rows']):
                x = c['cells'][i]
                if x and (c['met'] in ('rmse', 'r2') or 0 <= x['m'] <= c['scale']):   # out of range is reported elsewhere
                    u = c['scale'] if c['met'] not in ('rmse', 'r2') else 1
                    G.setdefault((c['ds'], i, name), {})[(c['met'], c['K'])] = (x['m'] / u, half(x['d']) / u, loc(ctx, c['ti'], i, c['j']),
                                                                                (x['s'] or 0) / u)
    T = 0.015
    dicerows, rr = {}, {}
    for (ds, i, name), g in G.items():
        def le(a, b, fa, fb, msg):    # need fa(a) <= fb(b) within tolerance
            lo = fa(a[0] - a[1]); hi = fb(b[0] + b[1])
            if lo > hi + 1e-9: F(out, 'formula', [a[2], b[2]], f"{name} {ds}: {msg} violated ({a[0]:.4f}, {b[0]:.4f})")
        ident = lambda v: v
        d, j = g.get(('dice', None)), g.get(('iou', None))
        if d and j:
            le(j, d, ident, ident, 'IoU <= Dice'); le(d, j, lambda v: v / (2 - v), ident, 'IoU >= Dice/(2-Dice)')
            pred = d[0] / (2 - d[0]); dev = abs(j[0] - pred) - j[1] - 2 * d[1]
            dicerows.setdefault(ds, []).append((dev <= T * pred, name, [d[2], j[2]], d[0], j[0], dev <= 0.003 * pred))
        for met in ('hr', 'ndcg', 'mrrk', 'recall', 'hits'):
            ks = sorted(k for m, k in g if m == met and k)
            for a, b in zip(ks, ks[1:]): le(g[met, a], g[met, b], ident, ident, f'{met}@{a} <= {met}@{b}')
        for m, k in list(g):
            if m == 'hr':
                hr = g[m, k]; nd = g.get(('ndcg', k)); mr = g.get(('mrrk', k))
                if nd:
                    le(nd, hr, ident, ident, f'NDCG@{k} <= HR@{k}')
                    le(hr, nd, lambda v: v / math.log2(k + 1), ident, f'NDCG@{k} >= HR@{k}/log2({k}+1)')
                    if mr: le(mr, nd, ident, ident, f'MRR@{k} <= NDCG@{k}')
        p, rc, f1, auc, sp = (g.get((m, None)) for m in ('prec', 'sens', 'f1', 'auc', 'spec'))
        if p and rc and f1 and p[0] > 0 and rc[0] > 0:
            H = lambda a, b: 2 * a * b / (a + b) if a + b > 0 else 0.0
            slack = (p[3] ** 2 + rc[3] ** 2) / min(p[0], rc[0]) + (0.002 if p[3] or rc[3] else 0)
            lo = H(p[0] - p[1], rc[0] - rc[1]) - slack - f1[1]; hi = H(p[0] + p[1], rc[0] + rc[1]) + slack + f1[1]
            if not lo - 1e-9 <= f1[0] <= hi + 1e-9:
                F(out, 'formula', [p[2], rc[2], f1[2]], f"{name} {ds}: F1 {f1[0]:.4f} does not follow from precision and recall")
        if auc and rc and sp:           # any monotone ROC through the operating point
            slack = rc[3] * sp[3]
            lo = (rc[0] - rc[1]) * (sp[0] - sp[1]) - slack - auc[1]; hi = 1 - (1 - rc[0] - rc[1]) * (1 - sp[0] - sp[1]) + slack + auc[1]
            if not lo - 1e-9 <= auc[0] <= hi + 1e-9:
                F(out, 'formula', [rc[2], sp[2], auc[2]], f"{name} {ds}: AUC {auc[0]:.4f} outside [{lo:.4f},{hi:.4f}] allowed by Sens and Spec")
        for k in {k for m, k in g if m == 'ndcg' and k}:     # one relevant item: exact region for (HR, MRR, NDCG) at k
            h_, mr, nd = g.get(('hr', k)) or g.get(('recall', k)), g.get(('mrrk', k)), g[('ndcg', k)]
            if not (h_ and mr) or h_[0] <= 0: continue
            xs = np.array([1 / r for r in range(k, 0, -1)]); ys = np.array([1 / math.log2(r + 1) for r in range(k, 0, -1)])
            lo, hi = 9.0, -9.0
            for H_ in np.linspace(h_[0] - h_[1], h_[0] + h_[1], 5):
                for M_ in np.linspace(mr[0] - mr[1], mr[0] + mr[1], 5):
                    m_ = min(max(M_ / H_, xs[0]), 1.0)
                    hi = max(hi, H_ * float(np.interp(m_, xs, ys)))
                    lo = min(lo, H_ * (ys[0] + (1 - ys[0]) * (m_ - xs[0]) / (1 - xs[0])))
            if nd[0] - nd[1] > hi + 1e-9 or nd[0] + nd[1] < lo - 1e-9:
                F(out, 'formula', [h_[2], mr[2], nd[2]], f"{name} {ds}: NDCG@{k} {nd[0]:.5f} outside [{lo:.5f},{hi:.5f}] allowed by HR and MRR")
        ks = sorted(k for m, k in g if m == 'hr' and ('ndcg', k) in g)
        for a, b in zip(ks, ks[1:]):
            h1, h2, n1, n2 = g['hr', a], g['hr', b], g['ndcg', a], g['ndcg', b]
            dn, dh = n2[0] - n1[0], h2[0] - h1[0]; en, eh = n1[1] + n2[1], h1[1] + h2[1]
            if dn - en > (dh + eh) / math.log2(a + 2) + 1e-9 or dn + en < max(dh - eh, 0) / math.log2(b + 1) - 1e-9:
                F(out, 'formula', [h1[2], h2[2], n1[2], n2[2]], f"{name} {ds}: NDCG gain @{a}->@{b} inconsistent with HR gain")
        mr = g.get(('mrr', None)); hs = sorted(k for m, k in g if m == 'hits' and k)
        if mr and hs:               # ranks in (prev, K] have reciprocal rank in [1/K, 1/(prev+1)]
            low = up = 0.0; prev = 0; plo = phi = 0.0
            for k in hs:
                h_ = g['hits', k]
                low += max(h_[0] - h_[1] - phi, 0) / k
                up += max(h_[0] - plo, 0) / (prev + 1)
                plo, phi, prev = h_[0] - h_[1], h_[0] + h_[1], k
            up += max(1 - plo, 0) / (prev + 1) + g['hits', hs[-1]][1]
            if mr[0] + mr[1] < low - 1e-9 or mr[0] - mr[1] > up + 1e-9:
                F(out, 'formula', [mr[2]] + [g['hits', k][2] for k in hs], f"{name} {ds}: MRR {mr[0]} outside [{low:.4f},{up:.4f}] allowed by Hits")
        r, q = g.get(('rmse', None)), g.get(('r2', None))
        if r and q:
            q_ = q[0] if abs(q[0]) <= 1 else q[0] / 100
            if q_ < 0.999: rr.setdefault(ds, []).append((r[0] / math.sqrt(1 - q_), (r[1] / r[0] if r[0] else 1) + q[1] / (2 * (1 - q_)), name, [r[2], q[2]]))
    for ds, L in dicerows.items():     # exact identity, only when the table evidently obeys it
        ok = sum(x[5] for x in L)       # "evidently obeys": nearly exact, not merely close as per-image averages are
        if len(L) >= 5 and ok >= 0.8 * len(L):
            for good, name, cells, d, j, _ in L:
                if not good: F(out, 'formula', cells, f"{name} {ds}: IoU {j:.4f} != Dice/(2-Dice) as in the other rows (Dice {d:.4f})", 'identity of the table')
    for ds, L in rr.items():
        if len(L) < 5: continue
        med = float(np.median([x[0] for x in L]))
        bad = [x for x in L if abs(x[0] / med - 1) > T + x[1]]
        if len(bad) <= 0.25 * len(L):
            for v, _, name, cells in bad:
                F(out, 'formula', cells, f"{name} {ds}: RMSE/sqrt(1-R2)={v:.4f}, other rows {med:.4f}", 'identity of the table')


# ------------------------------------------------------------------ coincidences
def build(ctx, cols):
    """Data matrix in percent units: columns of the primary tables, rows matched by method name."""
    cc = [c for c in cols if not c['avg'] and not (ctx.cross and c['ti'] > 0)]
    names = []
    for c in cc:
        for r in ctx.tabs[c['ti']]['rows']:
            if r not in names: names.append(r)
    X = np.full((len(names), len(cc)), np.nan); unit = np.zeros(len(cc)); step = np.zeros(len(cc))
    for j, c in enumerate(cc):
        k = 100.0 if c['frac'] else 1.0
        ds_ = []
        for i, x in enumerate(c['cells']):
            if not x: continue
            r = ctx.tabs[c['ti']]['rows'][i]; X[names.index(r), j] = x['m'] * k; ds_.append(x['d'])
        unit[j] = k * 10.0 ** -max(ds_)
        if c['n'] and c['R']: step[j] = 100.0 / (c['n'] * c['R'])
    return cc, names, X, unit, step


def related(a, b): return a['ds'] == b['ds'] and a['met'] != b['met']


def logchance(comp, w, s, free):
    """log10 of comparisons * prod over the (n - free) free rows of w/(s sqrt(2 pi))."""
    w = np.atleast_1d(w)
    if s <= 0: return 0.0
    q = float(np.mean(np.log10(w / (s * math.sqrt(2 * math.pi)))))
    return math.log10(comp) + q * (len(w) - free)


def best_s(cands, hit):
    v = [s for key, s in cands.items() if key not in hit and s > 1e-9]
    return min(v) if v else None


def minimax_line(y, x, a0):
    lo, hi = a0 - 0.3, a0 + 0.3
    f = lambda a: np.ptp(y - a * x)
    for _ in range(50):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(m1) < f(m2): hi = m2
        else: lo = m1
    a = (lo + hi) / 2
    return a, f(a) / 2


def check_coincidence(ctx, cols, out):
    cc, names, X, unit, step = build(ctx, cols)
    nr, nc = X.shape
    M = ~np.isnan(X)
    ptp = np.array([np.ptp(X[M[:, j], j]) if M[:, j].any() else 0 for j in range(nc)])
    cell_ = lambda j: loc(ctx, cc[j]['ti'], '*', cc[j]['j'])
    emit = []   # (class, log chance, where, detail)

    def finish(cls, hits, stats, comp, free, also=()):
        hit = {frozenset(h[0]) for h in list(hits) + list(also)}      # also drop the reversed / permuted form of a flagged relation, and pairs tied by the other kind
        s = best_s(stats, {key for key in stats if frozenset(key) in hit})
        if s is None or not comp: return
        for key, w, where, detail in hits:
            lc = logchance(comp, w, s, free)
            if lc < -4: emit.append((cls, lc, where, detail))

    # offset between columns, linear between columns
    off_s, off_h, lin_s, lin_h = {}, [], {}, []
    ncomp = nlin = 0
    for a, b in itertools.combinations(range(nc), 2):
        m = M[:, a] & M[:, b]; n = m.sum()
        if n < 8 or related(cc[a], cc[b]): continue
        x, y = X[m, a], X[m, b]; ncomp += 1; nlin += 2
        spread = ptp[a] > 1 and ptp[b] > 1
        d = x - y; u = max(unit[a], unit[b]); tol = max(0.10, 1.6 * u, max(step[a], step[b]) + u)
        if spread: off_s[a, b] = float(np.std(d, ddof=1))
        if np.ptp(d) <= tol + 1e-9:
            off_h.append(((a, b), np.full(n, tol), [cell_(a), cell_(b)],
                          f"{cc[a]['h']} - {cc[b]['h']} = {d.mean():.3f} in all {n} rows (spread {np.ptp(d):.3f})"))
        if not spread: continue
        for t, p, yy, xx in ((a, b, x, y), (b, a, y, x)):
            sl, ic = np.polyfit(xx, yy, 1); res = yy - sl * xx - ic
            lin_s[t, p] = float(math.sqrt((res ** 2).sum() / (n - 2)))
            h = max(0.05, 0.8 * unit[t], step[t] / 2 + 0.5 * unit[t] + 0.5 * abs(sl) * unit[p])
            if np.abs(res).max() <= 4 * h and 0.2 <= abs(sl) <= 5 and abs(sl - 1) > 0.1 and np.ptp(yy) > 1:
                sl2, mr = minimax_line(yy, xx, sl)
                if mr <= h + 1e-9 and abs(sl2 - 1) > 0.1:
                    lin_h.append(((t, p), np.full(n, 2 * h), [cell_(t), cell_(p)],
                                  f"{cc[t]['h']} = {sl2:.3f} * {cc[p]['h']} + c in all {n} rows (max residual {mr:.3f})"))
    finish('offset', off_h, off_s, ncomp, 1, lin_h)
    finish('linear', lin_h, lin_s, nlin, 2, off_h)

    # column = mean of two columns
    st, hits, comp = {}, [], 0
    if nc >= 3:
        I, J = np.triu_indices(nc, 1)
        for k in range(nc):
            keep = (I != k) & (J != k) & np.array([not (related(cc[k], cc[i]) or related(cc[k], cc[j]) or related(cc[i], cc[j]))
                                                   for i, j in zip(I, J)])
            if not keep.any(): continue
            i_, j_ = I[keep], J[keep]
            res = X[:, [k]] - (X[:, i_] + X[:, j_]) / 2
            cnt = (~np.isnan(res)).sum(0); ok = cnt >= 8
            comp += int(ok.sum())
            h = max(0.05, 0.8 * unit[k], step[k] / 2 + unit[k])
            r0 = np.nan_to_num(res)
            mx = np.abs(r0).max(0); rms = np.sqrt((r0 ** 2).sum(0) / np.maximum(cnt, 1))
            for q in np.nonzero(ok)[0]:
                i, j = i_[q], j_[q]
                if ptp[k] > 1 and ptp[i] > 1 and ptp[j] > 1: st[k, i, j] = float(rms[q])
                if mx[q] <= h + 1e-9:
                    hits.append(((k, i, j), np.full(cnt[q], 2 * h), [cell_(k), cell_(i), cell_(j)],
                                 f"{cc[k]['h']} = mean of {cc[i]['h']} and {cc[j]['h']} in {cnt[q]} rows (max residual {mx[q]:.3f})"))
    finish('average', hits, st, comp, 0)

    # row = mean of two rows; fixed gap between two rows (>= 8 columns)
    def rcells(i):
        return [loc(ctx, cc[j]['ti'], ctx.tabs[cc[j]['ti']]['rows'].index(names[i]), '*')
                for j in {cc[j]['ti']: j for j in range(nc) if M[i, j]}.values()]
    if nc >= 6:
        st, hits, comp = {}, [], 0
        I, J = np.triu_indices(nr, 1)
        hv = np.maximum.reduce([np.full(nc, 0.05), 0.8 * unit, step / 2 + unit])
        for k in range(nr):
            keep = (I != k) & (J != k); i_, j_ = I[keep], J[keep]
            res = X[k] - (X[i_] + X[j_]) / 2
            cnt = (~np.isnan(res)).sum(1); ok = cnt >= 6; comp += int(ok.sum())
            r0 = np.nan_to_num(res)
            rms = np.sqrt((r0 ** 2).sum(1) / np.maximum(cnt, 1)); good = (np.abs(r0) <= hv + 1e-9).all(1)
            for q in np.nonzero(ok)[0]: st[k, i_[q], j_[q]] = float(rms[q])
            for q in np.nonzero(ok & good)[0]:
                i, j = i_[q], j_[q]
                hits.append(((k, i, j), 2 * hv[~np.isnan(res[q])], rcells(k) + rcells(i) + rcells(j),
                             f"row {names[k]} = mean of {names[i]} and {names[j]} in {cnt[q]} columns"))
        finish('average', hits, st, comp, 0)
    if nc >= 8:
        st, hits, comp = {}, [], 0
        for a, b in itertools.combinations(range(nr), 2):
            m = M[a] & M[b]; n = m.sum()
            if n < 8: continue
            comp += 1; d = X[a, m] - X[b, m]; st[a, b] = float(np.std(d, ddof=1))
            u = unit[m].max(); tol = max(0.10, 1.6 * u, step[m].max() + u)
            if np.ptp(d) <= tol + 1e-9:
                hits.append(((a, b), np.full(n, tol), rcells(a) + rcells(b), f"rows {names[a]} and {names[b]} differ by {d.mean():.3f} in all {n} columns"))
        finish('offset', hits, st, comp, 1)

    seen = set()
    for cls, lc, where, detail in sorted(emit, key=lambda e: e[1]):
        key = (cls, frozenset(where))
        if key in seen: continue
        seen.add(key); F(out, cls, where, detail, f"log10_chance={lc:.1f}")


def check_digits(ctx, cols, out):
    d = []
    for c in cols:
        if c['avg'] or (ctx.cross and c['ti'] > 0): continue
        for x in c['cells']:
            if not x: continue
            d.append(int(x['ld']))
            if x['s'] is not None and x['sd'] >= 2: d.append(int(x['sld']))
    if len(d) < 60: return
    o = np.bincount(d, minlength=10); e = len(d) / 10; p = chi2.sf(((o - e) ** 2 / e).sum(), 9)
    p = max(p, chi2.sf(((o[1:] - o[1:].mean()) ** 2 / o[1:].mean()).sum(), 8))   # trailing zeros lost or padded are formatting, not evidence
    if p < 1e-5:
        where = [f"Table {t['no']} / * / *" for ti, t in enumerate(ctx.tabs) if not (ctx.cross and ti)]
        F(out, 'digits', where, f"last digits of {len(d)} numbers: counts {o.tolist()}, p={p:.1e}", f"log10_chance={math.log10(max(p, 1e-300)):.1f}")


def check_duplicates(ctx, out):
    for ti, t in enumerate(ctx.tabs):
        if ctx.cross and ti: continue
        seen = {}
        for i, r in enumerate(t['raw']):
            if sum(bool(x) for x in r) < 2: continue
            k = tuple(r)
            if k in seen:
                F(out, 'duplicate', [loc(ctx, ti, seen[k], '*'), loc(ctx, ti, i, '*')], f"rows {t['rows'][seen[k]]} and {t['rows'][i]} are identical")
            seen[k] = i


def check(prompt):
    NOTES.clear()
    ctx = Ctx(prompt); cols = columns(ctx); out = []
    binary = lambda c: c['met'] in ('sens', 'spec', 'acc') and ctx.counts_for(c['ds'])
    check_cells(ctx, [dict(c, n=None) if binary(c) else c for c in cols if not (ctx.cross and c['ti'] > 0)], out)
    check_avg(ctx, cols, out)
    if ctx.cross: check_cross(ctx, cols, out)
    else:
        check_binary(ctx, cols, out)
        check_formula(ctx, cols, out)
    if ctx.cross: check_formula(ctx, [c for c in cols if c['ti'] == 0], out)
    check_coincidence(ctx, cols, out)
    check_digits(ctx, cols, out)
    check_duplicates(ctx, out)
    return out


# ------------------------------------------------------------------ command line
def split_cell(s):
    p = [x.strip() for x in s.split(' / ')]
    t = None
    if p and re.match(r'^Table \d+$', p[0]): t = p.pop(0)
    if len(p) == 1: p = ['*', p[0]]
    return t, p[0], ' / '.join(p[1:]) if p else '*'


def overlap(a, b):
    (t1, r1, c1), (t2, r2, c2) = split_cell(a), split_cell(b)
    return ((t1 is None or t2 is None or t1 == t2) and (r1 == r2 or '*' in (r1, r2) or r1 == 'whole table')
            and (c1 == c2 or '*' in (c1, c2) or c1.startswith(c2 + ' ') or c2.startswith(c1 + ' ')))


ANY = {'cross', 'joint', 'ratio', 'formula', 'avg', 'duplicate', 'average column wrong', 'copied row', 'accuracy outside sensitivity-specificity',
       'F1 does not follow from precision and recall', 'AUC outside its bounds'}
ACCEPT = {'out of range': {'range', 'mean'}, 'average column wrong': {'avg'}, 'copied row': {'duplicate'},
          'accuracy outside sensitivity-specificity': {'joint', 'ratio', 'formula'},
          'F1 does not follow from precision and recall': {'formula', 'ratio', 'joint'}, 'AUC outside its bounds': {'formula'},
          'joint': {'joint', 'sd'}, 'mean': {'mean'}, 'sd': {'sd', 'joint'}, 'ratio': {'ratio', 'formula'}, 'cross': {'cross'},
          'formula': {'formula', 'ratio'}, 'offset': {'offset'}, 'linear': {'linear'}, 'average': {'average'}, 'digits': {'digits'}}


def matches(finding, flaw):
    if finding['class'] not in ACCEPT.get(flaw['class'], {flaw['class']}): return False
    if not flaw['cells'] or flaw['class'] == 'digits': return True
    q = any if flaw['class'] in ANY else all
    return q(any(overlap(w, c) for c in flaw['cells']) for w in finding['where'])


def changed_cells(a, b):
    sa, ta = parse(a); sb, tb = parse(b)
    strip = lambda s: '\n'.join(l for l in s.split('\n') if not l.startswith('|'))
    other = strip(a) != strip(b)
    if len(ta) != len(tb): return ['(different number of tables)'], other
    res = []
    for x, y in zip(ta, tb):
        if x['cols'] != y['cols'] or x['rows'] != y['rows']: res.append(f"Table {x['no']} / (header or row names differ)"); continue
        for i, r in enumerate(x['rows']):
            for j, c in enumerate(x['cols']):
                if x['raw'][i][j] != y['raw'][i][j]: res.append(f"Table {x['no']} / {r} / {c}")
    return res, other
