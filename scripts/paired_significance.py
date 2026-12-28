
"""Paired comparison of retrievers. Same questions, so marginal CIs are the wrong test."""

import json
import random
from pathlib import Path

R = Path("data/evaluation/results")
TAG = "test"
NAMES = ["dense", "bm25", "hybrid", "hybrid_reranked"]

by_name = {}
for  n in NAMES:
    rows = json.loads((R / f"{n}_results_{TAG}.json").read_text(encoding="utf-8"))
    by_name[n] = {r["question_id"]:r for r in rows}

qids = sorted(set.intersection(*(set(v) for v in by_name.values())))
print(f"questions common to all four retrievers: {len(qids)}\n")


def paired_bootstrap(a, b, metric, iters=10000, seed=0):
    """CI on the per-question mean difference a - b."""
    rng = random.Random(seed)
    da = [ by_name[a][q][metric] - by_name[b][q][metric] for q in qids ]
    obs = sum(da) / len(da)
    means = []
    n = len(da)
    for _ in range(iters):
        s = sum(da[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return obs, means[int(0.025 * iters)], means[int(0.975 * iters)]


def mcnemar(a, b, k=10):
    """Discordant pairs on hit@k: did each retriever find any relevant chunk?"""
    def hit(r):
        return 1 if r[f"recall@{k}"] > 0 else 0

    a_only = sum(1 for q in qids if hit(by_name[a][q]) and not hit(by_name[b][q]))
    b_only = sum(1 for q in qids if hit(by_name[b][q]) and not hit(by_name[a][q]))
    both = sum(1 for q in qids if hit(by_name[a][q]) and hit(by_name[b][q]))
    neither = len(qids) - a_only - b_only - both
    return a_only, b_only, both, neither


PAIRS = [("bm25", "dense"), ("hybrid", "bm25"), ("hybrid_reranked", "hybrid")]

print("PAIRED difference in recall@10 (10,000 bootstrap resamples over questions)")
print(f"{'comparison':34} {'diff':>7} {'95% CI':>20}  significant?")

for a,b in PAIRS:
    obs, lo, hi = paired_bootstrap(a, b, "recall@10")
    sig = "yes" if (lo > 0 or hi < 0) else "NO - interval spans 0"
    print(f"  {a} - {b:22} {obs:+7.3f}   [{lo:+.3f}, {hi:+.3f}]  {sig}")

print("\nMcNEMAR on hit@10 (found at least one relevant chunk)")
print(f"{'comparison':34} {'A only':>7} {'B only':>7} {'both':>6} {'neither':>8}")

for a,b in PAIRS:
    ao, bo, both, nei = mcnemar(a,b)
    print(f"  {a} vs {b:21} {ao:7} {bo:7} {both:6} {nei:8}")
    n_disc = ao + bo
    if n_disc:
        # exact binomial two-sided p under H0: p=0.5 on discordant pairs
        from math import comb
        tail = sum(comb(n_disc, i) for i in range(min(ao,bo) + 1)) / 2 ** n_disc
        p = min(1.0, 2*tail)
        print(f"      discordant={n_disc}  exact two-sided p={p:.4f}"
              f"  {'significant' if p < 0.05 else 'not significant'}")

print("\nMARGINAL 95% intervals on recall@10, for contrast. These overlap where")
print("the paired tests above do not, which is the point of running paired tests:")
for n in NAMES:
    vals = [by_name[n][q]["recall@10"] for q in qids]
    p = sum(vals) / len(vals)
    ci = 1.96 * (p * (1-p) / len(vals)) ** 0.5
    print(f"  {n:17} {p:.3f} +/-{ci:.3f}  [{p - ci:.3f}, {p + ci:.3f}]")





