
"""
Build the corpus manifest: the committed record of what is in docs/.

The PDFs themselves are gitignored (copyrighted, ~40 MB), so a clone contains
none of them. This script writes the files that ARE committed:

    docs/papers_sources.csv     hand-maintained: title, authors, year, url
    docs/corpus_manifest.json   generated: sha256, pages, chunk count per file
    docs/PAPERS.md              generated: human-readable table for the README

Usage:
    python -m scripts.build_corpus_manifest
    python -m scripts.build_corpus_manifest --check   # exit 1 if docs/ and the
                                                      # committed manifest differ

The sha256 lets anyone who downloads a paper verify they have the same file the
benchmark was built against. A different edition re-chunks differently, and
chunk_ids are positional, so ground truth would silently point at other text.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks.jsonl"
SOURCES_CSV = DOCS_DIR / "papers_sources.csv"
MANIFEST_JSON = DOCS_DIR / "corpus_manifest.json"
PAPERS_MD = DOCS_DIR / "PAPERS.md"

CSV_FIELDS = ["filename", "title", "authors", "year", "url"]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def page_count(path: Path):
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def humanize(filename: str) -> str:
    """Best-effort title from a filename. Replace it in the CSV with the real one."""
    stem = Path(filename).stem
    return re.sub(r"[_\s]+",  " ", stem).strip()


def load_chunk_index() -> dict:
    """filename -> (document_id, n_chunks), read from the real index so this
    never duplicates make_document_id()."""
    index:dict = {}
    if not CHUNKS_FILE.exists():
        return None
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            doc_id, n = index.get(rec["filename"], (rec["document_id"], 0))
            index[rec["filename"]] = (doc_id, n+1)
    return index


def load_sources() -> dict:
    if not SOURCES_CSV.exists():
        return {}
    with SOURCES_CSV.open(encoding="utf-8", newline="") as f:
        return {row["filename"]: row for row in csv.DictReader(f)}


def write_sources_skeleton(filenames) -> None:
    """Create the CSV once; never overwrite hand-entered metadata."""
    existing = load_sources()
    rows = [
        existing.get(name) or 
        {"filename": name, "title": humanize(name), "authors": "", "year": "", "url": ""}
            for name in filenames
        ]

    with SOURCES_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build() -> dict:
    pdfs = sorted(p for p in DOCS_DIR.glob("*") if p.suffix.lower() in {".pdf", ".txt", ".md", ".docx", ".xlsx"}
                  and p.name not in {"PAPERS.md"})
    write_sources_skeleton([p.name for p in pdfs])
    sources = load_sources()
    chunk_index = load_chunk_index()

    papers = []
    for path in pdfs:
        meta = sources.get(path.name, {})
        doc_id, n_chunks = chunk_index.get(path.name, ("", 0))
        papers.append({
            "filename": path.name,
            "document_id": doc_id,
            "title": meta.get("title") or humanize(path.name),
            "authors": meta.get("authors", ""),
            "year": meta.get("year", ""),
            "url": meta.get("url", ""),
            "sha256": sha256_of(path),
            "size_bytes": path.stat().st_size,
            "pages": page_count(path),
            "chunks": n_chunks
        })

    corpus_sha = hashlib.sha256("".join(p["sha256"] for p in papers).encode()).hexdigest()[:12]
    return {
        "n_documents": len(papers),
        "n_corpus": sum(p["chunks"] for p in papers),
        "corpus_sha": corpus_sha,
        "papers": papers
    }


def render_markdown(manifest: dict) -> str:
    lines = [
        "# Corpus",
        "",
        f"**{manifest['n_documents']} documents, {manifest['n_chunks']:,} chunks** "
        f"(corpus fingerprint `{manifest['corpus_sha']}`).",
        "",
        "The PDFs are not included in this repository. Download each paper from the "
        "link below into `docs/`, keeping the filename exactly as listed. "
        "Verify each file against `corpus_manifest.json` (sha256) before ingesting: "
        "a different edition chunks differently, and chunk ids are positional, so "
        "the benchmark's ground truth would point at the wrong text.",
        "",
        "| # | Paper | Year | File | Pages | Chunks | Source |",
        "|---|---|---|---|---|---|---|",
    ]

    for i,p in enumerate(manifest["papers"], 1):
        link = f"[link]({p["url"]})" if p["url"] else "_add url_"
        lines.append(
            f"| {i} | {p['title']} | {p['year'] or '-'} | `{p['filename']}` | "
            f"{p['pages'] if p['pages'] is not None else '-'} | {p['chunks']} | {link} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--check", action="store_true",
                        help="Exit 1 if the committed manifest no longer matches docs/.")
    args = parser.parse_args()

    manifest = build()

    if args.check:
        if not MANIFEST_JSON.exists():
            print("No committed manifest. Run without --check first.")
            return 1
        committed = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        if committed.get("corpus_sha") != manifest["corpus_sha"]:
            print(f"Corpus changed: {committed.get('corpus_sha')} -> {manifest['corpus_sha']}. "
                  f"Re-run without --check, re-ingest, and re-validate the benchmark.")
            return 1
        print(f"Corpus unchanged ({manifest['corpus_sha']}).")
        return 0

    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    PAPERS_MD.write_text(render_markdown(manifest), encoding="utf-8")
    missing = sum(1 for p in manifest["papers"] if not p["url"])
    print(f"Wrote {MANIFEST_JSON.name}, {PAPERS_MD.name}, {SOURCES_CSV.name}")
    print(f"{manifest['n_documents']} documents, {manifest['n_chunks']} chunks, "
          f"corpus_sha={manifest['corpus_sha']}")
    if missing:
        print(f"{missing} papers have no url yet - fill them in {SOURCES_CSV.name}, then re-run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())



