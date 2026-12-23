
# Hybrid RAG with a calibrated evaluation harness

> **Status: retrieval numbers are being re-measured.** The corpus (31 papers, 1,951
> chunks, `corpus_sha` `d9bcf001886e`) and the evaluation dataset (184 questions, 92 per
> half) are current and committed. The retrieval figures below were measured on the
> previous iteration of the dataset and are being regenerated against this one. The
> methodology, the funnel, the calibration results and the composition table are
> current.

A retrieval-augmented generation pipeline over 31 papers on information retrieval and
NLG evaluation, plus the measurement apparatus to find out whether it works — and to
find out whether the measurement itself can be trusted.

The retrieval numbers are in the next section. The more interesting result is below
them: **an LLM-generated benchmark reports recall@10 of 1.000 on questions that share
their answer's vocabulary and 0.661 on questions that don't.** Synthetic eval sets are
now standard practice because nobody has production traffic on day one, and that gap is
what they hide.

---

## Retrieval results

125 answerable questions, 1,951-chunk corpus, cross-encoder reranking on top of BM25 +
dense fusion. *(Measured on the previous dataset iteration — being re-measured against
the current one.)*

| retriever | recall@1 | recall@10 | nDCG@10 | MRR | s/query |
|---|---|---|---|---|---|
| dense (MiniLM-L6) | 0.256 | 0.652 | 0.458 | 0.407 | 0.026 |
| BM25 | 0.368 | 0.696 | 0.533 | 0.488 | 0.010 |
| hybrid (RRF) | 0.404 | 0.752 | 0.578 | 0.536 | 0.033 |
| hybrid + reranker | **0.544** | **0.872** | **0.721** | **0.682** | 92.6 |

95% confidence intervals on recall@10: dense ±0.084, BM25 ±0.081, hybrid ±0.076,
reranked ±0.059.

Because every retriever is scored on the same questions, the comparisons are **paired**,
and overlapping marginal intervals do not imply no difference. Paired bootstrap over
10,000 resamples:

| comparison | Δ recall@10 | 95% CI | significant |
|---|---|---|---|
| BM25 − dense | +0.044 | [−0.040, +0.128] | no |
| hybrid − BM25 | +0.056 | [+0.000, +0.116] | boundary |
| reranked − hybrid | +0.120 | [+0.068, +0.176] | **yes** |

McNemar's exact test on hit@10 found something the means hide: the reranker won **14
questions and lost zero** against hybrid (p = 0.0001). It strictly dominates, which is
stronger evidence than any difference in averages.

> Reproduce with `python -m scripts.paired_significance` once `data/evaluation/results/`
> is populated.

---

## The finding: synthetic questions leak their answers

The questions were written by an LLM that was shown the chunk it would have to retrieve.
So the chunk's vocabulary ends up in the question. Measuring that directly — the
fraction of each question's content words appearing verbatim in its answer chunk —
gives a median of 0.60, with 22% of questions above 0.75.

Stratifying the headline metric by that overlap:

| vocabulary shared with the answer chunk | n | recall@10 |
|---|---|---|
| ≥ 75% | 27 | **1.000** |
| 50–75% | 67 | 0.918 |
| < 50% | 31 | **0.661** |

On the 27 questions that are near-paraphrases of their own answer, retrieval is perfect
— the task has degenerated into near-duplicate detection, which both BM25 and a dense
embedder solve trivially. On the questions that genuinely require bridging different
vocabulary, recall@10 falls to 0.661.

**The headline 0.872 therefore overstates realistic performance by about 0.21.** A worked
example, the worst case in the test set:

```
QUESTION (LLM-written):
  Which companies are developing ConvNet chips for real-time vision applications?

THE CHUNK IT IS LABELLED AGAINST:
  "...A number of companies such as NVIDIA, Mobileye, Intel, Qualcomm and Samsung
   are developing ConvNet chips to enable real-time vision applications in
   smartphones, cameras, robots and self-driving cars..."
```

The question is that sentence reordered. 100% of its content words are in the chunk.

**This is correlational, not causal.** Low overlap may partly proxy for difficulty. The
experiment that would settle it is a within-question intervention: paraphrase the
high-overlap questions to drop below 50% and re-score the same questions, so each is its
own control. Not yet done.

---

## Where the remaining error lives

The reranker only reorders candidates the first stage already fetched, so the union
recall of that candidate set is a hard ceiling on anything reranking can achieve.
Measured on the same micro-average basis:

```
hybrid_reranked   0.8603
ceiling (union)   0.8824     120 of 136 relevant chunks reachable
gap               0.0221     all that better ranking can ever buy
```

The reranker captures **97.5% of everything reachable**. Ranking is effectively solved
for this pipeline; a bigger cross-encoder or an LLM reranker can deliver at most +0.022.

The remaining 0.118 is first-stage recall: 16 of 136 relevant chunks never enter the
candidate pool (mean 35 candidates/query from `VECTOR_K = 20` per retriever). Fixing
those needs a larger `k`, a stronger embedding model, or query expansion — not better
ranking.

Dense and BM25 agree on only ~5 documents per query out of a possible 40, which is why
fusion helps: they retrieve largely disjoint evidence.

---

## How the benchmark was built

Generated with Qwen2.5-7B-Instruct, validated by Mistral-7B-Instruct-v0.3 — a
**different model family**, enforced at startup:

```python
if CRITIC_MODEL == GENERATION_MODEL:
    raise RuntimeError("The model would grade its own output and the pass "
                       "rate would be uninterpretable.")
```

That guard exists because an earlier run reported 91% acceptance with the same 3B model
on both sides. That number measured a model agreeing with itself.

```
1000 raw  ->  969 after dedup  ->  859 after rule pre-filter  ->  323 validated
          ->  155 rejected by the sufficiency probe  ->  168 final
```

Six gates in cost order: rule pre-filter (no LLM), critic calibration, structured
critique, a dedicated entailment check, blind-answer agreement, and a single-chunk
sufficiency probe. The funnel is asserted to reconcile — 168 kept + 691 rejected = 859.

### Calibrating the judge

Both controls run before the expensive pass, and the run aborts if either fails:

- **negative control** — 10 questions with deliberately wrong chunks: 100% rejected
- **positive control** — 10 questions with correct chunks: 30% accepted

The second matters more. A critic that rejects everything scores 100% on negatives, so
the negative control alone proves nothing. 30% is also the **yield ceiling**: the critic
rejects 70% of known-good questions, so production acceptance is the pipeline running at
essentially its maximum, not a filter separating good from bad.

Production acceptance came in at **37.6%** (323 of 859) against a 30% prediction. That
agreement, not the number itself, is the evidence the gates work — and it now holds
across two corpora and two independent generations (32.6% against 30% previously).

### The sufficiency probe, and what it revealed about the generator

Before a multi-source question is kept, each of its chunks is tested alone: can this one
chunk answer the question by itself? If yes, the question is not multi-hop.

It rejected **155 of 182** multi-source questions — 85%. The previous run, on a different
corpus and a different generation, rejected 80%.

Two runs agreeing at that rate is the useful finding. It is not that the probe is too
lenient; it is that **the generator does not write genuine multi-hop questions.** Asking
a model for a question spanning two chunks reliably produces a question answerable from
one. The fix belongs in generation, not in filtering.

Earlier versions *relabelled* those questions as `single_chunk` and kept them, which
inflated that bucket to 77% of the set. Rejecting them instead costs dataset size and
keeps the composition honest.

---

## Limitations

Stated here rather than discovered by the reader.

**Composition.** 184 questions, 92 in each half, of which 16 are synthetic unanswerable
(8 per half) and 168 answerable:

| type | count | share | design |
|---|---|---|---|
| single_chunk | 114 | 62% | 40% |
| conceptual | 43 | 23% | 15% |
| multi_chunk | 12 | 7% | 25% |
| comparison | 10 | 5% | 10% |
| reasoning | 5 | 3% | 10% |

Better than the previous iteration, which was 77% single-chunk because the probe
relabelled failed multi-hop questions instead of rejecting them. Still skewed: with 12
genuine multi-chunk questions the interval on any multi-hop claim is roughly ±0.28, so
**this set cannot support a multi-hop retrieval claim.**

**Small n.** 84 answerable questions per half gives a 95% interval of about ±0.076 on
recall@10. Wide enough that only large differences between retrievers are resolvable.

**No human labels.** Generator, critic and judge are all LLMs. The calibration controls
bound the judge, but controls on 10 synthetic probes are not agreement with a person.

**Not comparable externally.** Nobody else has these questions, so 0.872 can't be
compared to any published system. Running one BEIR dataset through the same harness
would fix that and validate the metric code against known figures.

**Evaluation is not production.** The serving path wraps the retriever in
`get_history_aware_retriever()`, which rewrites the query against chat history. The
benchmark calls the retriever directly with well-formed, self-contained questions, so it
never exercises the component most likely to matter in real use.

**Reranker latency is hardware-bound.** 92.6 s/query is `bge-reranker-v2-m3` on a laptop
CPU with no device argument. On a GPU, 32 batched pairs would be well under a second.
The figure says nothing about the architecture.

**Generation metrics are not in yet.** `evaluate_generation.py` and
`evaluate_faithfulness.py` exist but have not been run. Note also that the reference
answers were written by the same model from the same chunk, so generation evaluation is
circular in the same way — and worse, since it would reward a generator that copies the
chunk over one that synthesises. The refusal slice is the clean exception: an
unanswerable question has no reference answer to leak.

---

## Run it

No API keys. The first command downloads a 90 MB embedding model and nothing else.

```bash
pip install -r requirements.txt

python -m scripts.fetch_docs            # source PDFs, hash-verified
python -m ingestion.ingest --reset      # chunk + embed + build BM25
python -m scripts.evaluate_retrievers --retrievers dense,bm25 --tag demo
```

`data/chunks.jsonl` is committed, so the corpus is already present and the PDFs are
only needed to re-derive it from source. Note that several papers are behind publisher
paywalls and have no public PDF, so `fetch_docs` cannot retrieve the whole corpus
automatically — run `python -m scripts.fetch_docs --list` to see which, and
`--verify` to hash-check what you already have.

### Optional — the full pipeline

Needs Ollama (local, free) or an OpenRouter key:

```bash
cp .env.example .env                    # defaults are fine; edit to override
ollama pull llama3.2:3b
python -m scripts.generate_dataset --target 200
python -m scripts.validate_dataset
python -m scripts.evaluate_retrievers --retrievers dense,bm25,hybrid,hybrid_reranked --tag test
```

The reranker takes roughly 3 hours for 125 questions on CPU. Start with
`--limit 20` to confirm it's behaving before committing to a full pass.

---

## Layout

```
ingestion/      PDF loading, chunking (1500 chars, 180 overlap), Chroma + BM25
retrieval/      four strategies behind one interface: dense, bm25, rrf, reranked
evaluation/     question generation, the critic, metrics, the split
  metrics.py      recall@k, nDCG@k, MRR - pure functions, 11 tests
  calibration.py  the negative and positive controls
  prefilter.py    six rules that reject at zero LLM cost
scripts/        entry points, one concern each
tests/          121 tests
docs/           corpus manifest and source URLs; PDFs are gitignored
```

Every metric writes per-question results alongside the aggregate, so any headline number
can be recomputed from the artefacts in the repo.

---

## What I'd do next

1. The paraphrase intervention, to make the leakage finding causal rather than correlational.
2. A `MAX_TERM_OVERLAP` ceiling in the pre-filter — the floor exists at 0.15 to catch
   ungrounded questions, but there's no ceiling, so near-paraphrases pass.
3. Hand-label 30 questions and report Cohen's kappa against the critic.
4. Regenerate with reject-rather-than-demote so the type mix reflects what the generator
   actually produced.
5. Mine citation contexts as queries — a sentence like "as shown by [12], contrastive
   pretraining improves low-resource transfer" is a human-written query whose answer
   lives in the cited work, independent of the passage by construction.
6. One BEIR dataset through the same harness as an external calibration point.

---

