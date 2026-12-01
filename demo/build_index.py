"""One-time setup: build the searchable database of Supreme Court cases.

What it does:
1. Reads the case title and date of every judgment from the base dataset
   (the header of each judgment says e.g. "Kapildeo Singh vs The King on 24 January, 1950").
2. Turns each case summary into an "embedding" (a list of 384 numbers that captures
   its meaning) using the all-MiniLM-L6-v2 model, the same one the NyayaRAG paper used.
3. Saves everything in a ChromaDB database in data/chroma, so the app can find
   cases with similar meaning in a fraction of a second.

Run once (takes a while on a laptop CPU; safe to stop and re-run, it continues where it left off):
    python build_index.py
"""

import json
import re
import zipfile

import chromadb
import ijson
from tqdm import tqdm

BASE_ZIP = "data/raw/1.Base Dataset.zip"
FULL_TEXT_FILE = "Base Dataset/SCI_judgements_56k.json"
SUMMARIES = "data/SCI_judgements_56k_summarised.json"
TITLES = "data/case_titles.json"
DB_DIR = "data/chroma"
COLLECTION = "sc_cases"
BATCH = 256

TITLE_RE = re.compile(r"^\s*Supreme Court of India\s*(.+?) on (\d{1,2} \w+,? \d{4})")


def section(summary, heading):
    """Pull one labelled section out of a summary.

    `heading` is a regex because the summaries label sections inconsistently,
    e.g. "Ruling by Present Court (Decision):", "Decision:" or "Ruling:".
    The section ends at a blank line or at the next "Heading:".
    """
    m = re.search(
        rf"^\s*(?:{heading})[^:\n]{{0,45}}:\s*(.*?)(?=\n\s*\n|\n\s*[A-Z][A-Za-z ()]{{2,50}}:|\Z)",
        summary,
        re.S | re.M,
    )
    return m.group(1).strip() if m else ""


def read_titles():
    """Step 1: get title + date for every case without loading the 2 GB file into memory."""
    titles = {}
    with zipfile.ZipFile(BASE_ZIP) as z, z.open(FULL_TEXT_FILE) as f:
        for rec in tqdm(ijson.items(f, "item"), desc="Reading case titles", total=56387):
            m = TITLE_RE.match(rec["full_text"][:600])
            if m:
                titles[rec["document_id"]] = {"title": m.group(1).strip(), "date": m.group(2)}
    with open(TITLES, "w") as f:
        json.dump(titles, f)
    return titles


def main():
    try:
        with open(TITLES) as f:
            titles = json.load(f)
        print(f"Loaded {len(titles):,} case titles from {TITLES}")
    except FileNotFoundError:
        titles = read_titles()

    with open(SUMMARIES) as f:
        cases = json.load(f)

    # Step 2 + 3: embed the summaries and store them.
    # ChromaDB's default embedding model is all-MiniLM-L6-v2 (downloaded automatically, ~80 MB).
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    done = set(collection.get(include=[])["ids"])
    todo = [c for c in cases if c["document_id"] not in done and c.get("summarized_text")]
    print(f"{len(done):,} cases already in the database, {len(todo):,} to add")

    for i in tqdm(range(0, len(todo), BATCH), desc="Embedding cases"):
        batch = todo[i:i + BATCH]
        ids, docs, metas = [], [], []
        for c in batch:
            doc_id, summary = c["document_id"], c["summarized_text"].strip(" .\n")
            info = titles.get(doc_id, {})
            ids.append(doc_id)
            docs.append(summary)
            metas.append({
                "title": info.get("title", f"Case {doc_id}"),
                "date": info.get("date", doc_id.split("_")[0]),
                "decision": section(summary, "Ruling|Decision"),
                "facts": section(summary, "(?:The )?Facts"),
            })
        collection.add(ids=ids, documents=docs, metadatas=metas)

    print(f"Done: {collection.count():,} cases in {DB_DIR}")


if __name__ == "__main__":
    main()
