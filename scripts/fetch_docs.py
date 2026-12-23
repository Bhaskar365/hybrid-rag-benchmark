
"""
Download the source corpus. The PDFs are gitignored, so a fresh clone has none.

Reads the two committed files that describe the corpus:

    docs/papers_sources.csv     url per paper  (hand-maintained)
    docs/corpus_manifest.json   sha256 per paper (generated)

and fetches anything missing from docs/, verifying each download against the
recorded hash before writing it.

Usage:
    python -m scripts.fetch_docs            # fetch whatever is missing
    python -m scripts.fetch_docs --list     # show which papers still lack a url
    python -m scripts.fetch_docs --verify   # hash-check what is already present
    python -m scripts.fetch_docs --force    # re-download even if present

WHY THE HASH CHECK IS NOT OPTIONAL
----------------------------------
chunk_ids are positional - `<document_id>_c<n>`. A different edition of the same
paper chunks differently, so `paper_c35` would still resolve but point at other
text.

"""

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
SOURCES_CSV = DOCS_DIR / "papers_sources.csv"
MANIFEST_JSON = DOCS_DIR / "corpus_manifest.json"

TIMEOUT_SECONDS = 60
DELAY_BETWEEN_REQUESTS = 1.0

USER_AGENT = (
    "Mozilla/5.0 (compatible; rag-benchmark-corpus-fetcher/1.0; "
    "+https://github.com/Bhaskar365)"
)

OK, FAIL, WARN, SKIP = "  OK  ", " FAIL ", " WARN ", " --   "


def load_papers() -> list[dict]:
    """Merge the manifest (hashes) with the CSV (urls).

    The CSV is read second and wins on url, so you can add one and fetch
    immediately without rebuilding the manifest.
    """
    if not MANIFEST_JSON.exists():
        raise SystemExit(
            f"{MANIFEST_JSON.relative_to(PROJECT_ROOT)} not found.\n"
            f"Run: python -m scripts.build_corpus_manifest"
        )

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    papers = { p["filename"]: dict(p) for p in manifest["papers"] }

    if SOURCES_CSV.exists():
        with SOURCES_CSV.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = row["filename"]
                if name in papers and row.get("url"):
                    papers[name]["url"] = row["url"].strip()

    return [papers[k] for k in sorted(papers)]


def cmd_list(papers: list[dict]) -> int:
    missing = [p for p in papers if not p.get("url")]
    have = len(papers) - len(missing)
    print(f"{len(papers)} papers in the manifest, {have} with a url, "
          f"{len(missing)} without\n")
    if missing:
        print(f"Add urls for these in {SOURCES_CSV.relative_to(PROJECT_ROOT)}:\n")
        for p in missing:
            present = "on disk" if (DOCS_DIR / p["filename"]).exists() else "absent"
            print(f"  [{present:>6}] {p['filename']}")
            print(f"            {p['title']}")
        print("\nMost are on arXiv or the ACL Anthology. Use a direct PDF link,")
        print("for example https://arxiv.org/pdf/1706.03762 rather than /abs/.")
    return 0


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def cmd_verify(papers: list[dict]) -> int:
    ok = bad = absent = 0
    for p in papers:
        path = DOCS_DIR / p["filename"]
        if not path.exists():
            absent += 1
            continue
        if sha256_of(path) == p.get("sha256"):
            ok += 1
        else:
            bad += 1
            print(f"{FAIL} {p['filename']}  hash differs from the manifest")
    print(f"\n{ok} verified, {bad} mismatched, {absent} absent, "
          f"of {len(papers)} in the manifest")
    if bad:
        print("A mismatch means the corpus is not the one the benchmark was "
              "built against. Re-ingest and re-validate before trusting any result.")
    return 1 if bad else 0


def download(url: str, dest: Path) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def fetch_one(paper:dict, force:bool) -> str:
    """Returns one of: ok, skipped, nourl, mismatch, error."""
    name = paper["filename"]
    dest = DOCS_DIR / name
    expected = paper.get("sha256", "")

    if dest.exists() and not force:
        actual = sha256_of(dest)
        if actual == expected:
            print(f"{SKIP} {name}  (present, hash matches)")
            return "skipped"
        print(f"{FAIL} {name}")
        print("       present but hash differs - NOT overwriting")
        print(f"       expected {expected[:16]}  got {actual[:16]}")
        print("       delete it and re-run with --force if you trust the source")
        return "mismatch"

    url = paper.get('url', '')
    if not url:
        print(f"{WARN} {name}")
        print(f"       no url in {SOURCES_CSV.name} - add one, then re-run")
        return "nourl"

    print(f"       fetching {name}")
    try:
        body = download(url, dest)
    except urllib.error.HTTPError as exc:
        print(f"{FAIL} {name}  HTTP {exc.code} from {url}")
        return "error"
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"{FAIL} {name}  {exc}")
        return "error"

    actual = hashlib.sha256(body).hexdigest()
    if expected and actual != expected:
        print(f"{FAIL} {name}")
        print("       hash mismatch - the source has changed, or the url is wrong")
        print(f"       expected {expected[:16]}  got {actual[:16]}")
        print("       nothing written. A different edition would silently")
        print("       repoint the benchmark's ground truth.")
        return "mismatch"

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    size_kb = len(body) / 1024
    print(f"{OK} {name}  ({size_kb:,.0f} KB, hash verified)")
    return "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--list", action="store_true", help="show which papers still lack a url")
    parser.add_argument("--verify", action="store_true", help="hash-check the PDFs already in docs/")
    parser.add_argument("--force", action="store_true", help="re-download even if the file is present")
    args = parser.parse_args()

    papers = load_papers()

    if args.list:
        return cmd_list(papers)
    if args.verify:
        return cmd_verify(papers)

    print(f"{len(papers)} papers in the manifest, target {DOCS_DIR}\n")
    tally: dict[str,int] = {}
    for i, paper in enumerate(papers):
        outcome = fetch_one(paper, args.force)
        tally[outcome] = tally.get(outcome, 0) + 1
        if outcome == "ok" and i < len(papers) - 1:
            time.sleep(DELAY_BETWEEN_REQUESTS)

    print()
    print(f"downloaded {tally.get('ok', 0)}, already present "
          f"{tally.get('skipped', 0)}, no url {tally.get('nourl', 0)}, "
          f"failed {tally.get('error', 0)}, hash mismatch "
          f"{tally.get('mismatch', 0)}")

    if tally.get("nourl"):
        print("\nRun --list to see which papers need a url.")
    if tally.get("ok"):
        print("\nNext: python -m ingestion.ingest --reset")

    return 1 if (tally.get('error') or tally.get("mismatch")) else 0

if __name__ == "__main__":
    sys.exit(main())

