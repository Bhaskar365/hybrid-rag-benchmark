
"""Prepare the local project to score a Kaggle-generated evaluation dataset.

Run everything from the project root:

    python -m scripts.prepare_eval status
    python -m scripts.prepare_eval import-zip   --zip C:\\path\\xx.zip
    python -m scripts.prepare_eval install-corpus --chunks _kaggle_import\\chunks.jsonl
    python -m scripts.prepare_eval reindex --yes
    python -m scripts.prepare_eval install-dataset
    python -m scripts.prepare_eval verify

`status` and `verify` are read-only. The other three modify files and each one
backs up what it replaces.

WHY THIS EXISTS INSTEAD OF `python -m ingestion.ingest --reset`
---------------------------------------------------------------
ingest.py does not read data/chunks.jsonl, it WRITES it:

    documents = load_docs()              # reads the PDFs under docs/
    chunks = split_documents(documents)  # chunk_size=1000, overlap=150
    save_chunks_jsonl(chunks)            # overwrites data/chunks.jsonl
    create_vectorstore(chunks, reset=...)

So replacing data/chunks.jsonl and then running ingest throws your new file
away and rebuilds the old corpus. `reindex` below builds Chroma and the BM25
pickle directly from whatever chunks.jsonl is installed, leaving it untouched.
"""


import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from evaluation.config import CHUNKS_FILE, DEV_PATH, FINAL_DIR, TEST_PATH
from ingestion.vectorstore import DB_PATH, create_vectorstore, verify_corpus_consistency

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

STAGE_DIR = PROJECT_ROOT / "_kaggle_import"
BACKUP_DIR = PROJECT_ROOT / "_backups"
DATASET_FILES = ("eval_dev.jsonl", "eval_test.jsonl", "metadata.json")
ZERO_BYTE_TRAPS = ("dev_questions.jsonl", "test_questions.jsonl")

OK = "  OK  "
BAD = " FAIL "
WARN = " WARN "


def cmd_status(args) -> int:
    print("=" * 78)
    print("INSTALLED CORPUS")
    print("=" * 78)
    corpus = describe_corpus(CHUNKS_FILE)
    if corpus is None:
        print(f"{BAD} no corpus at {CHUNKS_FILE}")
        return 1

    print(f"  file        : {corpus['path']}")
    print(f"  sha256[:16] : {corpus['sha16']}")
    print(f"  chunks      : {corpus['n']}   documents: {corpus['docs']}")
    print(f"  chars/chunk : p50 {corpus['p50_chars']}   max {corpus['max_chars']}")
    print(f"  slug style  : {corpus['slug']}")

    print()
    print("=" * 78)
    print("VECTOR STORE")
    print("=" * 78)
    store = store_status(corpus["ids"])

    print()
    print("=" * 78)
    print("STAGED KAGGLE DATASET")
    print("=" * 78)
    staged = find_staged_dataset()
    staged_rep = None
    if staged is None:
        print(f"{WARN} nothing extracted yet. Run: import-zip --zip <path to zip>")
    else:
        staged_rep = dataset_report(staged, corpus["ids"])
        print_dataset(staged_rep, "staged")

    print()
    print("=" * 78)
    print("DATASET CURRENTLY IN data/evaluation/final")
    print("=" * 78)
    if TEST_PATH.exists() and DEV_PATH.exists():
        print_dataset(dataset_report(FINAL_DIR, corpus["ids"]), "installed")
    else:
        print(f"{WARN} eval_dev.jsonl / eval_test.jsonl not both present")
    for trap in ZERO_BYTE_TRAPS:
        p = FINAL_DIR / trap
        if p.exists() and p.stat().st_size == 0:
            print(f"{WARN} {trap} is 0 bytes - delete it, install-dataset will")

    print()
    print("=" * 78)
    print("NEXT")
    print("=" * 78)

    return advise(corpus, store, staged, staged_rep)


def cmd_import_zip(args) -> int:
    src = Path(args.zip).expanduser()
    if not src.exists():
        print(f"{BAD} no such file: {src}")
        return 1

    if STAGE_DIR.exists():
        moved = backup(STAGE_DIR)
        shutil.rmtree(STAGE_DIR)
        print(f"  previous staging dir backed up to {moved}")
    STAGE_DIR.mkdir(parents=True)

    with zipfile.ZipFile(src) as z:
        z.extractall(STAGE_DIR)
    print(f"  extracted {src.name} -> {STAGE_DIR}")

    folder = find_staged_dataset()
    if folder is None:
        print(f"{BAD} no eval_test.jsonl found in the archive")
        return 1

    print()
    print("  file                              lines      bytes  sha256[:16]  manifest")
    manifest = {}
    mpath = folder / "MANIFEST.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))

    matched, stale = 0, 0
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        lines = sum(1 for _ in p.open(encoding="utf-8", errors="ignore"))
        full = sha256_hex(p)
        got = full[:16]
        entry = manifest.get(p.name) if isinstance(manifest, dict) else None
        verdict = ""
        if isinstance(entry, dict) and "sha256" in entry:
            # The manifest records the full 64-char digest; this report shows a
            # 16-char prefix for width. Compare at whatever length the manifest
            # recorded, or a full digest never equals a prefix and every file
            # reports "differs" regardless of what was actually downloaded.
            recorded = str(entry["sha256"])
            same_hash = bool(recorded) and full[:len(recorded)] == recorded
            if same_hash and entry.get("bytes") == p.stat().st_size:
                verdict, matched = "match", matched + 1
            else:
                verdict, stale = "differs", stale + 1
        print(f"  {p.name:32} {lines:6} {p.stat().st_size:10}  {got}  {verdict}")

    print()
    # The generation pipeline does not write MANIFEST.json - grep it for
    # MANIFEST and you get zero hits. Older archives therefore carry a manifest
    # left behind by a separate cell from an EARLIER run, which later runs
    # overwrote the files around, so "differs" there meant "newer than the
    # manifest" rather than "corrupt". Archives built by the bundling cell get
    # a manifest generated at download time, and for those a mismatch is a
    # real signal. Both cases are reported; the integrity check below is what
    # catches a truncated download either way.
    if stale and matched:
        print(f"{WARN} {stale} file(s) differ from MANIFEST.json and {matched} "
              f"match. A partial match usually means the manifest predates")
        print("       this run. Judge the download by the integrity check below.")
    elif stale and not matched:
        print(f"{WARN} every hashed file differs from MANIFEST.json - either "
              f"the manifest belongs to a different run entirely, or the")
        print("       download is damaged. The integrity check below tells you "
              "which.")
    elif matched:
        print(f"{OK} all {matched} hashed files match MANIFEST.json")

    problems = integrity_check(folder)
    print()
    if problems:
        for line in problems:
            print(f"{BAD} {line}")
        print(f"{BAD} the extracted files are damaged - re-download")
        return 1
    print(f"{OK} integrity: every JSONL line parses and carries the required fields")

    if not (folder / "chunks.jsonl").exists():
        print()
        print(f"{WARN} chunks.jsonl is not in this archive. You cannot score the")
        print("       dataset without the exact corpus it was generated from.")

    print()
    corpus = describe_corpus(CHUNKS_FILE)
    print_dataset(dataset_report(folder, corpus["ids"] if corpus else None), "staged")
    return 0


def cmd_install_corpus(args)->int:
    src = Path(args.chunks).expanduser()
    if not src.exists():
        print(f"{BAD} no such file: {src}")
        return 1

    rows = read_jsonl(src)
    if not rows:
        print(f"{BAD} {src} is empty")
        return 1

    required = { "chunk_id", "document_id", "text" }
    missing = required - set(rows[0])
    if missing:
        print(f"{BAD} records lack required fields: {sorted(missing)}")
        return 1

    ids = [ r["chunk_id"] for r in rows ]
    dupes = [ i for i, c in Counter(ids).items() if c > 1 ]
    if dupes:
        print(f"{BAD} duplicate chunk_ids would overwrite data: {dupes[:5]}")
        return 1

    before = describe_corpus(CHUNKS_FILE)
    if before:
        print(f"  current : {before['n']} chunks, {before['docs']} docs, "
              f"sha {before['sha16']}, {before['slug']}")
        saved = backup(CHUNKS_FILE)
        print(f"  backup  : {saved}")

    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, CHUNKS_FILE)

    after = describe_corpus(CHUNKS_FILE)
    print(f"  now     : {after['n']} chunks, {after['docs']} docs, "
          f"sha {after['sha16']}, {after['slug']}")

    if before and before["sha16"] == after['sha16']:
        print(f"{WARN} the file did not change - same sha256 as before")
    else:
        print(f"{OK} data/chunks.jsonl replaced")

    print()
    print(f"{WARN} Chroma and the BM25 pickle still hold the OLD corpus.")
    print("       Next: python -m scripts.prepare_eval reindex --yes")
    print("       Do NOT run `python -m ingestion.ingest` - it regenerates")
    print("       chunks.jsonl from docs/ and would undo this.")
    return 0


def cmd_reindex(args) -> int:
    if not args.yes:
        print(f"{WARN} this deletes the Chroma index and rebuilds it from")
        print(f"       {CHUNKS_FILE}")
        print("       re-run with --yes to proceed")
        return 1

    try:
        from langchain_core.documents import Document
    except ImportError:
        from langchain.schema import Document  # older layout

    rows = read_jsonl(CHUNKS_FILE)
    print(f"  loading {len(rows)} chunks from {CHUNKS_FILE}")

    documents = []
    for r in rows:
        meta = {"chunk_id": r["chunk_id"], "document_id": r["document_id"]}
        for key in ("filename", "file_type", "page_number", "source", "title", "section"):
            value = r.get(key)
            # Chroma rejects None and nested values.
            if isinstance(value, (str, int, float, bool)):
                meta[key] = value
        documents.append(Document(page_content=r["text"], metadata=meta))

    saved = backup(DB_PATH)
    if saved:
        print(f"  vector_db backed up to {saved}")

    create_vectorstore(documents, reset=True)

    verify_corpus_consistency()
    print(f"{OK} corpus consistent across chroma, documents.pkl and chunks.jsonl")
    return 0


def cmd_install_dataset(args) -> int:
    folder = find_staged_dataset()
    if folder is None:
        print(f"{BAD} nothing staged. Run import-zip first.")
        return 1

    corpus = describe_corpus(CHUNKS_FILE)
    rep = dataset_report(folder, corpus["ids"])

    if rep["orphans"]:
        print(f"{BAD} {len(rep['orphans'])}/{rep['refs']} chunk references are "
              f"missing from the installed corpus.")
        print("       Install the matching chunks.jsonl and reindex first.")
        print("       Refusing to copy a dataset that cannot be scored.")
        return 1

    if rep["crossover"] and not args.force:
        print(f"{BAD} {rep['crossover']} question texts appear in both dev and "
              f"test ({rep['label_flips']} with flipped answerable labels).")
        print("       This is the clone-across-split bug. Use the output of a")
        print("       run with the per-half unanswerable fix, or pass --force")
        print("       to install anyway and document the contamination.")
        return 1

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    for name in DATASET_FILES:
        src = folder / name
        if not src.exists():
            print(f"{WARN} {name} not in the archive, skipped")
            continue
        dest = FINAL_DIR / name
        saved = backup(dest)
        shutil.copy2(src, dest)
        note = f" (old -> {saved.name})" if saved else ""
        print(f"{OK} {name} -> {dest}{note}")

    for trap in ZERO_BYTE_TRAPS:
        p = FINAL_DIR / trap
        if p.exists() and p.stat().st_size == 0:
            p.unlink()
            print(f"{OK} removed 0-byte {trap}")

    return 0


def cmd_verify(args) -> int:
    failures = []

    corpus = describe_corpus(CHUNKS_FILE)
    if corpus is None:
        print(f"{BAD} no corpus installed")
        return 1
    print(f"{OK} corpus: {corpus['n']} chunks, {corpus['docs']} docs, "
          f"sha {corpus['sha16']}")

    try:
        verify_corpus_consistency()
        print(f"{OK} chroma, documents.pkl and chunks.jsonl agree")
    except Exception as exc:
        print(f"{BAD} {exc}")
        failures.append("corpus consistency")

    if not (DEV_PATH.exists() and TEST_PATH.exists()):
        print(f"{BAD} dataset not installed in {FINAL_DIR}")
        return 1

    rep = dataset_report(FINAL_DIR, corpus["ids"])
    print_dataset(rep, "installed")

    if rep["orphans"]:
        failures.append("orphaned chunk references")
    if rep["crossover"]:
        failures.append("dev/test question overlap")
    if min(rep["dev"], rep["test"]) < 50:
        print(f"{BAD} dev or test has under 50 questions - stale file?")
        failures.append("dataset too small")
    if rep["unans_dev"] == 0 or rep["unans_test"] == 0:
        print(f"{WARN} one half has no unanswerable questions, so refusal "
              f"accuracy cannot be measured on it")

    print()
    if failures:
        print(f"{BAD} not ready: {', '.join(failures)}")
        return 1

    print(f"{OK} ready to score. Run these in order:")
    print()
    for line in (
        "python -m scripts.evaluate_retrievers --limit 10 "
        "--retrievers dense,bm25 --tag smoke",
        "python -m scripts.evaluate_retrievers "
        "--dataset data/evaluation/final/eval_dev.jsonl "
        "--retrievers dense,bm25,hybrid --tag dev",
        "python -m scripts.evaluate_retrievers "
        "--dataset data/evaluation/final/eval_dev.jsonl --limit 20 "
        "--retrievers hybrid,hybrid_reranked --tag rerank_probe",
        "python -m scripts.evaluate_retrievers "
        "--retrievers dense,bm25,hybrid,hybrid_reranked --tag test",
    ):
        print(f"    {line}")
    print()
    print(f"    n={rep['test']} on test. 95% CI at p=0.85 is about "
          f"+/-{1.96 * (0.85 * 0.15 / rep['test']) ** 0.5:.3f}")
    return 0


def describe_corpus(path: Path) -> dict|None:
    if not path.exists():
        return None
    chunks = read_jsonl(path)
    lens = sorted(len(c.get("text", "")) for c in chunks)
    per_doc = Counter(c.get("document_id") for c in chunks)
    return {
        "path": path,
        "n": len(chunks),
        "docs": len(per_doc),
        "sha16": sha16(path),
        "slug": slug_style(chunks),
        "p50_chars": lens[len(lens) // 2] if lens else 0,
        "max_chars": lens[-1] if lens else 0,
        "ids": {c["chunk_id"] for c in chunks},
    }


def sha256_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def sha16(path: Path) -> str:
    return sha256_hex(path)[:16]


def slug_style(chunks: list) -> str:
    """Kaggle ids use underscores, this project's make_document_id uses
    hyphens because it does .replace('_', '-'). That single difference is
    why only 3 of 31 document slugs matched."""
    docs = { c.get("document_id", "") for c in chunks }
    if not docs:
        return "unknown"
    under = sum(1 for d in docs if "_" in d)
    hyphen = sum(1 for d in docs if "-" in d)
    if under > hyphen:
        return "underscore (Kaggle style)"
    if hyphen > under:
        return "hyphen (local ingest.py style)"
    return "mixed/indeterminate"


def store_status(corpus_ids: set) -> dict:
    try:
        from ingestion.vectorstore import load_documents, load_vectorstore
    except Exception as exc:
        print(f"{BAD} cannot import vectorstore: {exc}")
        return { "ok": False, "n": 0 }

    try:
        n_chroma = load_vectorstore()._collection.count()
    except Exception as exc:
        print(f"{BAD} Chroma: {exc}")
        return { "ok": False, "n": 0 }

    try:
        docs = load_documents()
        pkl_ids = { d.metadata["chunk_id"] for d in docs }
    except Exception as exc:
        print(f"{BAD} BM25 pickle: {exc}")
        return { "ok": False, "n": n_chroma }

    print(f"  chroma vectors : {n_chroma}")
    print(f"  bm25 documents : {len(pkl_ids)}")
    agree = n_chroma == len(pkl_ids) == len(corpus_ids)
    print(f"{OK if agree else BAD} all three stores agree on the chunk_id set"
          if agree else
          f"{BAD} stores disagree: chroma={n_chroma} pkl={len(pkl_ids)} "
          f"jsonl={len(corpus_ids)} - run: reindex --yes")
    return { "ok": agree, "n": n_chroma }


def find_staged_dataset() -> Path|None:
    """Where the extracted Kaggle files are, if anywhere."""
    for cand in (STAGE_DIR, STAGE_DIR / "generated"):
        if (cand / "eval_test.jsonl").exists():
            return cand
    return None


def dataset_report(folder: Path, corpus_ids:set|None) -> dict:
    dev = read_jsonl(folder / "eval_dev.jsonl")
    test = read_jsonl(folder / "eval_test.jsonl")

    dev_text = Counter(r["question"].strip().lower() for r in dev)
    test_text = Counter(r["question"].strip().lower() for r in test)
    crossover = set(dev_text) & set(test_text)

    flips = 0
    for t in crossover:
        d = [ r for r in dev if r["question"].strip().lower() == t][0]
        s = [ r for r in test if r["question"].strip().lower() == t][0]
        if d.get("answerable_from_context") != s.get("answerable_from_context"):
            flips += 1

    ids = chunk_ids_in(dev+test)
    orphans = (ids - corpus_ids) if corpus_ids is not None else None

    return {
        "folder": folder,
        "dev": len(dev),
        "test": len(test),
        "unans_dev": sum(1 for r in dev if r.get("answerable_from_context") is False),
        "unans_test": sum(1 for r in test if r.get("answerable_from_context") is False),
        "types": Counter(r.get("question_type") for r in dev + test),
        "refs": len(ids),
        "orphans": orphans,
        "crossover": len(crossover),
        "label_flips": flips,
    }


def print_dataset(rep: dict, label: str) -> None:
    print(f"  folder      : {rep['folder']}")
    print(f"  dev / test  : {rep['dev']} / {rep['test']}")
    print(f"  unanswerable: dev {rep['unans_dev']}  test {rep['unans_test']}")
    total = rep["dev"] + rep["test"]
    mix = ", ".join(f"{k} {v} ({100 * v / total:.0f}%)"
                    for k, v in rep["types"].most_common())
    print(f"  type mix    : {mix}")
    print(f"  chunk refs  : {rep['refs']}")

    if rep["orphans"] is None:
        print(f"{WARN} orphans not checked")
    elif rep["orphans"]:
        pct = 100 * len(rep["orphans"]) / max(1, rep["refs"])
        print(f"{BAD} ORPHANS {len(rep['orphans'])}/{rep['refs']} ({pct:.0f}%) "
              f"- ground truth missing from the installed corpus")
        print(f"         example: {sorted(rep['orphans'])[0]}")

    else:
        print(f"{OK} ORPHANS 0 - every chunk reference resolves")

    if rep["crossover"]:
        print(f"{BAD} {rep['crossover']} question texts appear in BOTH dev and "
              f"test, {rep['label_flips']} with the answerable label flipped")
    else:
        print(f"{OK} no question text shared between dev and test")


def advise(corpus, store, staged, staged_rep) -> int:
    if staged is None:
        print("  1. import-zip --zip <generated_backup.zip from Kaggle>")
        return 1

    if staged_rep and staged_rep["orphans"]:
        kaggle_chunks = staged / "chunks.jsonl"
        print("  The staged dataset does not match the installed corpus.")
        if kaggle_chunks.exists():
            print(f"  1. install-corpus --chunks {kaggle_chunks}")
            print("  2. reindex --yes")
            print("  3. install-dataset")
            print("  4. verify")
        else:
            print(f"  {BAD} chunks.jsonl is NOT in the archive. It lives in")
            print("      /kaggle/input, not /kaggle/working. Get the 1,966-chunk")
            print("      file from your bhaskar708693/llm-data-jsonl dataset, or")
            print("      add this to the notebook and re-download:")
            print()
            print("        import shutil")
            print("        shutil.copy('/kaggle/input/datasets/bhaskar708693/"
                  "llm-data-jsonl/chunks.jsonl',")
            print("                    '/kaggle/working/generated/chunks.jsonl')")
        return 1

    if not store["ok"]:
        print("  1. reindex --yes")
        return 1

    print("  1. install-dataset")
    print("  2. verify")
    return 0


def backup(path: Path) -> Path|None:
    """Copy path into _backups with a timestamp. Returns the backup path."""
    if not path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = BACKUP_DIR / f"{path.stem}.{stamp}{path.suffix}"
    if path.is_dir():
        dest = BACKUP_DIR / f"{path.name}.{stamp}"
        shutil.copytree(path, dest)
    else:
        shutil.copy2(path, dest)
    return dest


def integrity_check(folder: Path) -> list[str]:
    """Catch a truncated or corrupt download without relying on MANIFEST.json.

    A partial download breaks a JSON line or drops required fields. That is
    detectable from the files themselves, which a stale manifest is not.
    """

    problems: list[str] = []
    required = {"question_id", "question", "ground_truth_answer",
                "relevant_chunks", "question_type"}

    for path in sorted(folder.glob("*.jsonl")):
        n = 0
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f,1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    problems.append(f"{path.name} line {lineno} is not valid "
                                    f"JSON ({exc.msg}) - download truncated")
                    break
                n += 1
                if lineno == 1 and path.name.startswith("eval_"):
                    missing = required - set(row)
                    if missing:
                        problems.append(f"{path.name} rows lack required "
                                        f"fields: {sorted(missing)}")

        if path.name.startswith("eval_") and n==0:
            problems.append(f"{path.name} has no rows")

    for name in ("eval_dev.jsonl", "eval_test.jsonl"):
        if not (folder / name).exists():
            problems.append(f"{name} is missing from the archive")

    for name in ("metadata.json", "generation_metrics.json"):
        p = folder / name
        if p.exists():
            try:
                json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                problems.append(f"{name} is not valid JSON ({exc.msg})")

    return problems


def read_jsonl(path:Path)->list:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))

    return out


def chunk_ids_in(rows:list) -> set:
    ids = set()
    for r in rows:
        for c in r.get("relevant_chunks", []):
            ids.add(c["chunk_id"] if isinstance(c, dict) else c)
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare the local project to score a Kaggle dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("status", help="report what is installed (read-only)")

    p = sub.add_parser("import-zip", help="extract and hash-verify a Kaggle archive")
    p.add_argument("--zip", required=True)

    p = sub.add_parser("install-corpus", help="replace data/chunks.jsonl")
    p.add_argument("--chunks", required=True)

    p = sub.add_parser("reindex", help="rebuild chroma + BM25 from chunks.jsonl")
    p.add_argument("--yes", action="store_true", help="confirm index deletion")

    p = sub.add_parser("install-dataset", help="copy eval files into final/")
    p.add_argument("--force", action="store_true", help="install even with dev/test overlap")

    sub.add_parser("verify", help="final gate before scoring (read-only)")
    args = parser.parse_args()

    handlers = {
        "status": cmd_status,
        "import-zip": cmd_import_zip,
        "install-corpus": cmd_install_corpus,
        "reindex": cmd_reindex,
        "install-dataset": cmd_install_dataset,
        "verify": cmd_verify,
    }

    if args.cmd is None:
        args.cmd = "status"
        return cmd_status(args)
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())


