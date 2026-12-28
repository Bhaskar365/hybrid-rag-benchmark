
"""Is each answer's ground truth attached to the right chunk?

prepare_eval verify proves chunk ids RESOLVE. It cannot prove the chunk still
CONTAINS the answer, because chunk ids are positional (<document_id>_c<N>) and
survive a re-chunk while the text behind them moves. That is how a dataset
reaches 276/278 ids resolving with 56 ground truths silently repointed.

WHY THE GATE IS RELATIVE, NOT ABSOLUTE
--------------------------------------
The obvious check is "what fraction of the answer's words appear in the cited
chunk?" with a threshold. That does not work, because a low score has two
completely different causes and the number cannot tell them apart:

  1. the citation is wrong                      <- the defect we are hunting
  2. the generator paraphrased instead of
     quoting, or the answer is mathematical
     and tokenizes into junk                    <- harmless

On this dataset absolute coverage averages 0.744, and an absolute gate at 0.96
fails 17% of the questions. But the cited chunk is the single best match out of
1,951 for 86% of them, mean coverage against the best chunk anywhere in the
corpus is 0.755, and a random chunk scores 0.064. There is nothing better to
cite; the generator simply paraphrases.

So this gates on rank instead. If text moved out from under an id, the answer
now matches some OTHER chunk better and the cited one falls down the ranking.
Paraphrase lowers every chunk's score together and leaves rank intact. Rank
separates the two causes; a threshold cannot.

Usage:
    python -m scripts.check_grounding
    python -m scripts.check_grounding --dataset data/evaluation/final/eval_dev.jsonl
    python -m scripts.check_grounding --fast          # coverage only, no ranking
"""

import argparse
import json
import random
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.config import CHUNKS_FILE, DEV_PATH, TEST_PATH  # noqa: E402

OK = "  OK  "
BAD = " FAIL "
WARN = " WARN "

# Words carrying no topical signal. Keeping them inflates coverage, because
# every chunk contains "the" and "of".
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "for", "from", "has", "have", "how", "in", "is", "it", "its", "may", "not",
    "of", "on", "or", "that", "the", "their", "then", "there", "these", "this",
    "to", "was", "were", "when", "which", "while", "with", "would",
}

WORD = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace, so line breaks in the extracted PDF
    text do not break an otherwise verbatim match."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def content_tokens(text: str) -> set[str]:
    """Content words only: no stopwords, nothing under 3 characters.

    Mathematical answers tokenize badly here: "\\( \\alpha_t \\)" reduces to
    {"alpha"}, since "t" is dropped for length. That deflates coverage without
    meaning the citation is wrong, and is a reason the gate is on rank.
    """
    return {
        w for w in WORD.findall(text.lower())
        if len(w) >= 3 and w not in STOPWORDS
    }


def lcs_ratio(answer: str, context: str) -> float:
    """Longest common substring as a fraction of answer length.

    Distinguishes quotation from paraphrase. autojunk is disabled because it
    treats characters appearing in over 1% of a long string as noise, which on
    a 4,000-character context discards most of the alphabet.
    """
    if not answer or not context:
        return 0.0
    matcher = SequenceMatcher(None, answer, context, autojunk=False)
    match = matcher.find_longest_match(0, len(answer), 0, len(context))
    return match.size / len(answer)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def cited_ids(question: dict) -> set[str]:
    return {
        c["chunk_id"] if isinstance(c, dict) else c
        for c in question.get("relevant_chunks", [])
    }


def assess(question: dict, corpus: dict[str, str], index, rng, args) -> dict:
    answer_raw = normalize(question.get("ground_truth_answer", ""))
    cited = cited_ids(question)
    missing = sorted(i for i in cited if i not in corpus)
    context = normalize(" ".join(corpus[i] for i in sorted(cited) if i in corpus))

    answer_tokens = content_tokens(answer_raw)
    coverage = (
        len(answer_tokens & content_tokens(context)) / len(answer_tokens)
        if answer_tokens else 0.0
    )

    row = {
        "question": question.get("question", ""),
        "type": question.get("question_type", "") or "",
        "n_chunks": len(cited),
        "missing": missing,
        "coverage": coverage,
        "lcs": lcs_ratio(answer_raw, context),
        "rank": None,
        "cited_cov": 0.0,
        "best_cov": 0.0,
        "random_cov": 0.0,
    }

    if args.fast or not answer_tokens or not cited:
        return row

    ids, chunk_tokens = index
    scores = [len(answer_tokens & t) / len(answer_tokens) for t in chunk_tokens]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])

    row["rank"] = next(
        (pos + 1 for pos, i in enumerate(order) if ids[i] in cited), None
    )
    row["cited_cov"] = max(
        (s for s, i in zip(scores, ids, strict=True) if i in cited), default=0.0
    )
    row["best_cov"] = scores[order[0]]
    row["random_cov"] = scores[rng.randrange(len(scores))]
    return row


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def report(path: Path, corpus, index, args) -> list[dict]:
    rows = read_jsonl(path)
    answerable = [q for q in rows if q.get("answerable_from_context") is not False]

    print("=" * 78)
    print(f"{path.name}  -  {len(rows)} questions, {len(answerable)} answerable, "
          f"{len(rows) - len(answerable)} unanswerable (skipped)")
    print("=" * 78)

    rng = random.Random(0)
    results = [assess(q, corpus, index, rng, args) for q in answerable]

    cov = [r["coverage"] for r in results]
    lcs = [r["lcs"] for r in results]
    print(f"  token coverage   mean {sum(cov)/len(cov):.3f}   "
          f"p10 {percentile(cov, 0.10):.3f}   p50 {percentile(cov, 0.50):.3f}   "
          f"p90 {percentile(cov, 0.90):.3f}")
    print(f"  lcs ratio        mean {sum(lcs)/len(lcs):.3f}   "
          f"p10 {percentile(lcs, 0.10):.3f}   p50 {percentile(lcs, 0.50):.3f}   "
          f"p90 {percentile(lcs, 0.90):.3f}")
    print("  (absolute coverage is diagnostic only - paraphrase deflates it)")
    print()

    if any(r["missing"] for r in results):
        bad = [r for r in results if r["missing"]]
        print(f"{BAD} {len(bad)} question(s) cite a chunk_id absent from the "
              f"corpus, e.g. {bad[0]['missing'][0]}")
    if any(r["n_chunks"] == 0 for r in results):
        n = sum(1 for r in results if r["n_chunks"] == 0)
        print(f"{BAD} {n} answerable question(s) cite no chunks at all")

    ranked = [r for r in results if r["rank"] is not None]
    if ranked:
        print_ranks(ranked, args)
    print()
    return results


def print_ranks(ranked: list[dict], args) -> None:
    n = len(ranked)
    ranks = sorted(r["rank"] for r in ranked)
    print(f"  rank of the cited chunk among all corpus chunks   ({n} questions)")
    for label, hit in (
        ("the single best match", sum(1 for r in ranks if r == 1)),
        ("top 3", sum(1 for r in ranks if r <= 3)),
        (f"top {args.top_k}", sum(1 for r in ranks if r <= args.top_k)),
        (f"outside top {args.top_k}", sum(1 for r in ranks if r > args.top_k)),
    ):
        print(f"    {label:26} {hit:5}  {100 * hit / n:5.1f}%")
    print(f"    median {ranks[n // 2]}   p90 {ranks[int(0.9 * n)]}   "
          f"worst {ranks[-1]}")
    print()
    cited = sum(r["cited_cov"] for r in ranked) / n
    best = sum(r["best_cov"] for r in ranked) / n
    rand = sum(r["random_cov"] for r in ranked) / n
    print(f"    mean coverage  cited {cited:.3f}   best-in-corpus {best:.3f}   "
          f"random {rand:.3f}")
    print(f"    gap to best    {best - cited:.3f}  "
          f"(how much better a different chunk would have been)")


def verdict(results: list[dict], args) -> bool:
    ranked = [r for r in results if r["rank"] is not None]
    print("=" * 78)

    orphans = sum(1 for r in results if r["missing"])
    uncited = sum(1 for r in results if r["n_chunks"] == 0)
    if orphans or uncited:
        print(f"{BAD} {orphans} orphaned citation(s), {uncited} uncited question(s)")
        return False

    if not ranked:
        print(f"{WARN} ranking skipped (--fast): coverage reported, nothing gated")
        return True

    n = len(ranked)
    in_top = sum(1 for r in ranked if r["rank"] <= args.top_k)
    share = in_top / n
    cited = sum(r["cited_cov"] for r in ranked) / n
    best = sum(r["best_cov"] for r in ranked) / n
    gap = best - cited

    a = share >= args.gate
    b = gap <= args.max_gap
    print(f"{OK if a else BAD} {in_top}/{n} ({100 * share:.1f}%) cite a chunk in "
          f"the top {args.top_k}, gate {100 * args.gate:.0f}%")
    print(f"{OK if b else BAD} mean gap to the best chunk in the corpus "
          f"{gap:.3f}, limit {args.max_gap:.3f}")
    print("=" * 78)

    if not (a and b):
        print()
        print("Do not score this dataset. A cited chunk that ranks poorly means")
        print("the answer matches some other passage better, which is what a")
        print("silent repoint looks like: the id resolves, the text moved.")
        return False

    print()
    print("Ground truth is attached to the best available chunk. Safe to score.")
    worst = sorted(ranked, key=lambda r: -r["rank"])[: args.show_worst]
    if worst and worst[0]["rank"] > args.top_k:
        print()
        print(f"  worst {len(worst)} by rank, worth an eyeball:")
        print(f"  {'rank':>5} {'cov':>5} {'best':>5}  {'type':14} question")
        for r in worst:
            print(f"  {r['rank']:5} {r['cited_cov']:5.2f} {r['best_cov']:5.2f}  "
                  f"{r['type'][:14]:14} {r['question'][:54]}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, action="append",
                    help="Eval JSONL to check. Repeatable. Default: dev and test.")
    ap.add_argument("--chunks", type=Path, default=CHUNKS_FILE)
    ap.add_argument("--top-k", type=int, default=10,
                    help="A citation passes if it ranks within this many chunks")
    ap.add_argument("--gate", type=float, default=0.95,
                    help="Fraction of citations that must rank within --top-k")
    ap.add_argument("--max-gap", type=float, default=0.05,
                    help="Largest allowed mean coverage gap to the best chunk")
    ap.add_argument("--show-worst", type=int, default=10)
    ap.add_argument("--fast", action="store_true",
                    help="Skip corpus-wide ranking; report coverage only")
    args = ap.parse_args()

    corpus_rows = read_jsonl(args.chunks)
    corpus = {c["chunk_id"]: c["text"] for c in corpus_rows}
    print(f"corpus: {len(corpus)} chunks from {args.chunks}")
    if not args.fast:
        print("        tokenizing for corpus-wide ranking, this takes a minute")
    index = (
        [c["chunk_id"] for c in corpus_rows],
        [content_tokens(c["text"]) for c in corpus_rows],
    )
    print()

    every: list[dict] = []
    for path in args.dataset or [DEV_PATH, TEST_PATH]:
        if not path.exists():
            print(f"{BAD} no such dataset: {path}")
            return 1
        every += report(path, corpus, index, args)

    return 0 if verdict(every, args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
