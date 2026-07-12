"""
build_index.py
---------------
Builds the search index by pulling clean article extracts from
Wikipedia's REST API (no HTML parsing, no fragile crawlers).

Why Wikipedia API instead of crawling raw web pages?
- Returns clean plain text already (no HTML/CSS/JS to strip)
- Polite, rate-limited, and meant to be queried by tools
- Reliable - the same query gives the same article every time
- Fast - one API call per topic vs. minutes of crawling

Pipeline:
1. Fetch ~150 articles for a curated list of topics.
2. Tokenize, lowercase, drop stop words, apply Porter-style stemming.
3. Build an inverted index: term -> {doc_id: term_frequency}.
4. Compute BM25 statistics:
     - average document length (avgdl)
     - per-term IDF using the BM25 IDF formula
5. Pickle everything to data/index.pkl.

Run: python build_index.py
"""

import json
import math
import os
import pickle
import re
import time
from collections import Counter, defaultdict

import requests

# ---------------------------------------------------------------------
# 1. Topics to index. Wikipedia article titles - feel free to add more.
#    ~50 carefully chosen topics covering: tech, science, daily life,
#    animals, sports, geography, history, and pop culture - enough
#    variety to demo every feature without bloating the deploy.
# ---------------------------------------------------------------------
TOPICS = [
    # --- Tech & CS (10) ---
    "Search engine", "Information retrieval", "Okapi BM25",
    "Natural language processing", "Machine learning", "Deep learning",
    "Artificial intelligence", "Python (programming language)",
    "JavaScript", "World Wide Web",

    # --- Science (8) ---
    "Physics", "Quantum mechanics", "Black hole", "Solar System",
    "DNA", "Photosynthesis", "Climate change", "Big Bang",

    # --- Daily life (6) ---
    "Toothbrush", "Coffee", "Tea", "Chocolate", "Sleep", "Yoga",

    # --- Animals (5) ---
    "Dog", "Cat", "Lion", "Dolphin", "Octopus",

    # --- Sports (4) ---
    "Football", "Cricket", "Chess", "Olympic Games",

    # --- Geography (6) ---
    "Pakistan", "Lahore", "Karachi", "Japan", "London", "Mount Everest",

    # --- History & arts (5) ---
    "World War II", "Renaissance", "Mughal Empire", "Shakespeare",
    "Leonardo da Vinci",

    # --- Pop culture & misc (6) ---
    "Harry Potter", "Star Wars", "Smartphone", "Bicycle",
    "Mars", "Moon landing",
]

# ---------------------------------------------------------------------
# 2. Lightweight NLP - stop words + stemmer (zero external deps)
# ---------------------------------------------------------------------
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "should", "could", "may", "might", "must", "shall",
    "can", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
    "into", "through", "during", "before", "after", "above", "below", "up",
    "down", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "just", "don", "now", "i", "me", "my", "we", "our", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "what", "which", "who", "whom", "this", "that", "these", "those", "am",
    "about", "also", "into", "between", "against",
}


def stem(word: str) -> str:
    """Tiny Porter-style stemmer. Strips common English suffixes."""
    if len(word) < 4:
        return word
    for suf in ("ational", "ization", "iveness", "fulness", "ousness",
                "ingly", "edly", "ation", "ities", "iving", "tion",
                "ness", "ment", "able", "ible", "ing", "ies", "ed",
                "ly", "es", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, regex-split, drop stop words, stem."""
    tokens = []
    for w in _TOKEN_RE.findall(text.lower()):
        if w in STOP_WORDS or len(w) < 2:
            continue
        tokens.append(stem(w))
    return tokens


# ---------------------------------------------------------------------
# 3. Wikipedia fetcher
# ---------------------------------------------------------------------
WIKI_API = "https://en.wikipedia.org/w/api.php"


def fetch_wikipedia(title: str) -> dict | None:
    """Fetch a single Wikipedia article extract. Returns None on failure."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|info",
        "titles": title,
        "explaintext": 1,           # plain text, no HTML
        "exintro": 0,               # full article, not just intro
        "exlimit": 1,
        "redirects": 1,             # follow redirects
        "inprop": "url",
    }
    headers = {"User-Agent": "PinkSearchEngine/1.0 (NLP Assignment)"}
    try:
        resp = requests.get(WIKI_API, params=params, headers=headers, timeout=10)
        if resp.status_code != 200:
            return None
        pages = resp.json().get("query", {}).get("pages", {})
        for _, page in pages.items():
            if "missing" in page:
                return None
            text = page.get("extract", "").strip()
            if len(text) < 200:
                return None
            # Cap at ~30k chars to keep the index reasonably sized
            if len(text) > 30000:
                text = text[:30000]
            return {
                "title": page.get("title", title),
                "url": page.get("fullurl", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"),
                "text": text,
            }
    except Exception as e:
        print(f"  [error] {title}: {e}")
        return None
    return None


# ---------------------------------------------------------------------
# 4. Build the index
# ---------------------------------------------------------------------
def main():
    os.makedirs("data", exist_ok=True)
    print(f"Fetching {len(TOPICS)} Wikipedia articles...")
    docs = []
    for i, topic in enumerate(TOPICS, 1):
        print(f"  ({i}/{len(TOPICS)}) {topic}")
        doc = fetch_wikipedia(topic)
        if doc:
            docs.append(doc)
        # Be polite to Wikipedia's servers
        time.sleep(0.15)

    print(f"\nFetched {len(docs)} articles successfully.")
    with open("data/pages.json", "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    # ----- Build the inverted index -----
    print("Building inverted index...")
    inverted = defaultdict(dict)        # term -> {doc_id: tf}
    doc_lengths = {}
    title_terms = {}                    # doc_id -> set of stemmed title tokens
    vocabulary = set()                  # for fuzzy spell correction

    for doc_id, doc in enumerate(docs):
        body_tokens = tokenize(doc["text"])
        title_toks = tokenize(doc["title"])
        title_terms[doc_id] = set(title_toks)
        # Add original (non-stemmed) words to vocabulary for spell correction
        for w in _TOKEN_RE.findall(doc["text"].lower()):
            if w not in STOP_WORDS and len(w) >= 3:
                vocabulary.add(w)

        counts = Counter(body_tokens)
        doc_lengths[doc_id] = max(sum(counts.values()), 1)
        for term, freq in counts.items():
            inverted[term][doc_id] = freq

    # ----- BM25 statistics -----
    # IDF (BM25 variant): log( (N - df + 0.5) / (df + 0.5) + 1 )
    N = len(docs)
    avgdl = sum(doc_lengths.values()) / max(N, 1)
    idf = {}
    for term, postings in inverted.items():
        df = len(postings)
        idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

    index = {
        "docs": docs,
        "inverted": dict(inverted),
        "doc_lengths": doc_lengths,
        "title_terms": title_terms,
        "idf": idf,
        "N": N,
        "avgdl": avgdl,
        "vocabulary": sorted(vocabulary),  # list for fast difflib matching
    }
    with open("data/index.pkl", "wb") as f:
        pickle.dump(index, f)

    print(f"Index built: {N} documents, {len(inverted)} unique terms, "
          f"avg doc length {avgdl:.1f}, vocabulary {len(vocabulary)} words.")
    print("Saved to data/index.pkl")


if __name__ == "__main__":
    main()
