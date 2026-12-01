"""Find real Supreme Court cases similar to a document.

Uses the database made by build_index.py (data/chroma). The search compares
*meaning*, not exact words: the text is turned into an embedding and ChromaDB
returns the cases whose embeddings are closest.
"""

import re
from urllib.parse import quote_plus

import chromadb

DB_DIR = "data/chroma"
COLLECTION = "sc_cases"

_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=DB_DIR)
        _collection = client.get_collection(COLLECTION)
    return _collection


def is_ready():
    try:
        return _get_collection().count() > 0
    except Exception:
        return False


def outcome(decision):
    """Roughly classify the court's decision text."""
    t = decision.lower()
    if re.search(r"partly allowed|partially allowed|allowed in part", t):
        return "🟡 Partly allowed"
    if re.search(r"\ballowed\b|\bset aside\b|\bquashed\b|\bacquitted\b", t):
        return "🟢 Appeal allowed"
    if re.search(r"\bdismissed\b|\brejected\b|\bupheld\b", t):
        return "🔴 Appeal dismissed"
    return "⚪ Outcome unclear"


def indiankanoon_link(title):
    # No direct page IDs in the dataset, so link to an IndianKanoon search for the
    # exact title, limited to Supreme Court judgments. The case is usually the top result.
    return "https://indiankanoon.org/search/?formInput=" + quote_plus(f"{title} doctypes: supremecourt")


def find_similar(text, k=5):
    # The embedding model only reads the first ~256 words, so send the start of the text.
    res = _get_collection().query(query_texts=[text[:2000]], n_results=k, include=["metadatas", "distances"])
    cases = []
    for doc_id, meta, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
        cases.append({
            "id": doc_id,
            "title": meta["title"],
            "date": meta["date"],
            "facts": meta["facts"],
            "decision": meta["decision"],
            "outcome": outcome(meta["decision"]),
            "similarity": 1 - dist,  # cosine similarity: 1 = identical meaning
            "link": indiankanoon_link(meta["title"]),
        })
    return cases


def _short(text, n):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def as_markdown(cases):
    if not cases:
        return ""
    counts = {}
    for c in cases:
        counts[c["outcome"]] = counts.get(c["outcome"], 0) + 1
    tally = ", ".join(f"{label}: {n}" for label, n in counts.items())

    lines = [
        "### 🔎 Similar Supreme Court cases",
        f"*The {len(cases)} closest matches out of {_get_collection().count():,} real judgments. {tally}.*",
        "",
    ]
    for i, c in enumerate(cases, 1):
        lines += [
            f"**{i}. [{c['title']}]({c['link']})** — {c['date']}  ",
            f"{c['outcome']} · similarity {c['similarity']:.0%}  ",
            f"*What happened:* {_short(c['facts'], 300) or 'Not available.'}  ",
            f"*What the court decided:* {_short(c['decision'], 300) or 'Not available.'}",
            "",
        ]
    lines.append(
        "*Similar facts don't guarantee the same result. Every case depends on its own evidence. "
        "Links open an IndianKanoon search for the case.*"
    )
    return "\n".join(lines)
