"""
app.py
-------
Pink Search - a Flask web app powered by BM25 ranking.

Features:
  - BM25 ranking (the algorithm Elasticsearch and Lucene use)
  - Boolean operators: AND, OR, NOT (must be UPPERCASE)
  - Phrase queries: "exact phrase in quotes"
  - Fuzzy spell correction when a term has zero matches
  - Title-boost for documents whose title matches
  - Snippet generation with <mark>highlighting</mark>

Run locally:
    python build_index.py     # one-time, takes 1-2 minutes
    python app.py             # then open http://127.0.0.1:5000
"""

import difflib
import math
import os
import pickle
import re
import time

from flask import Flask, render_template, request

# ------------------------------------------------------------------ #
# Re-use the tokenizer + stemmer from build_index so query and docs  #
# go through exactly the same pipeline.                              #
# ------------------------------------------------------------------ #
from build_index import tokenize, stem, STOP_WORDS, _TOKEN_RE


# BM25 hyperparameters (standard Lucene defaults).
#   k1 controls term-frequency saturation - higher = more reward for
#       repeated occurrences of a term in a document.
#   b controls length normalization - 1.0 means full normalization,
#       0.0 means none. 0.75 is the textbook value.
BM25_K1 = 1.5
BM25_B = 0.75


# ------------------------------------------------------------------ #
# Search engine                                                      #
# ------------------------------------------------------------------ #
class PinkSearch:
    def __init__(self, index_path="data/index.pkl"):
        with open(index_path, "rb") as f:
            data = pickle.load(f)
        self.docs = data["docs"]
        self.inverted = data["inverted"]
        self.doc_lengths = data["doc_lengths"]
        self.title_terms = data["title_terms"]
        self.idf = data["idf"]
        self.N = data["N"]
        self.avgdl = data["avgdl"]
        self.vocabulary = data["vocabulary"]

    # -------- Query parsing -------- #

    @staticmethod
    def _extract_phrases(query: str):
        """
        Pull "quoted phrases" out of the query.
        Returns (phrases_list, query_without_phrases).
        """
        phrases = re.findall(r'"([^"]+)"', query)
        cleaned = re.sub(r'"[^"]+"', " ", query)
        return phrases, cleaned

    @staticmethod
    def _is_boolean(query: str) -> bool:
        return any(op in query.split() for op in ("AND", "OR", "NOT"))

    def _docs_with(self, term: str) -> set:
        return set(self.inverted.get(term, {}).keys())

    def _boolean_filter(self, query: str) -> set:
        """Resolve AND/OR/NOT chains into a candidate doc-id set."""
        tokens = query.split()
        if not tokens:
            return set()
        first = stem(tokens[0].lower())
        result = self._docs_with(first)
        i = 1
        while i < len(tokens) - 1:
            op = tokens[i].upper()
            term = stem(tokens[i + 1].lower())
            term_docs = self._docs_with(term)
            if op == "AND":
                result &= term_docs
            elif op == "OR":
                result |= term_docs
            elif op == "NOT":
                result -= term_docs
            else:
                result |= term_docs
            i += 2
        return result

    # -------- Ranking -------- #

    def _bm25_score(self, doc_id: int, query_terms: list[str]) -> float:
        """Compute the BM25 score for one document and one query."""
        score = 0.0
        dl = self.doc_lengths[doc_id]
        for term in query_terms:
            postings = self.inverted.get(term)
            if not postings or doc_id not in postings:
                continue
            tf = postings[doc_id]
            idf = self.idf.get(term, 0.0)
            # Standard BM25 formula
            num = tf * (BM25_K1 + 1)
            den = tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / self.avgdl)
            score += idf * (num / den)
        return score

    def _rank(self, doc_ids: set, query_terms: list[str]) -> list:
        scored = []
        qset = set(query_terms)
        for doc_id in doc_ids:
            s = self._bm25_score(doc_id, query_terms)
            if s <= 0:
                continue
            # Title boost: 1 + 0.5 per matching term in the title
            overlap = qset & self.title_terms.get(doc_id, set())
            if overlap:
                s *= 1 + 0.5 * len(overlap)
            scored.append((doc_id, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    # -------- Phrase filter -------- #

    def _filter_by_phrases(self, doc_ids: set, phrases: list[str]) -> set:
        """Keep only docs that contain ALL of the given exact phrases."""
        result = set(doc_ids)
        for phrase in phrases:
            phrase_lower = phrase.lower().strip()
            if not phrase_lower:
                continue
            keep = set()
            for doc_id in result:
                if phrase_lower in self.docs[doc_id]["text"].lower():
                    keep.add(doc_id)
            result = keep
        return result

    # -------- Fuzzy spell correction -------- #

    def _suggest_corrections(self, raw_terms: list[str]) -> dict:
        """
        For raw (un-stemmed) query words that don't appear in the
        vocabulary, suggest the closest match. Returns {bad: suggestion}.
        """
        suggestions = {}
        for w in raw_terms:
            if len(w) < 4:
                continue
            if w in self.vocabulary:
                continue
            close = difflib.get_close_matches(w, self.vocabulary, n=1, cutoff=0.78)
            if close:
                suggestions[w] = close[0]
        return suggestions

    # -------- Snippet -------- #

    @staticmethod
    def _make_snippet(text: str, raw_terms: list[str], length: int = 220) -> str:
        text_low = text.lower()
        best = -1
        for term in raw_terms:
            pos = text_low.find(term.lower())
            if pos != -1 and (best == -1 or pos < best):
                best = pos
        if best == -1:
            snippet = text[:length]
        else:
            start = max(0, best - length // 3)
            end = min(len(text), start + length)
            snippet = text[start:end]
            if start > 0:
                snippet = "... " + snippet
            if end < len(text):
                snippet += " ..."
        # Highlight all terms (longest first so "machine learning" wins
        # over "machine" alone)
        for term in sorted(raw_terms, key=len, reverse=True):
            if not term.strip():
                continue
            pat = re.compile(re.escape(term), re.IGNORECASE)
            snippet = pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", snippet)
        return snippet

    # -------- Public search -------- #

    def search(self, query: str, top_k: int = 12) -> dict:
        if not query.strip():
            return {"results": [], "suggestion": None, "total": 0}

        # 1. Pull phrases out
        phrases, residual = self._extract_phrases(query)

        # 2. Determine candidate set
        if self._is_boolean(residual):
            candidates = self._boolean_filter(residual)
            keyword_terms = [
                stem(t.lower()) for t in residual.split()
                if t.upper() not in ("AND", "OR", "NOT")
            ]
        else:
            keyword_terms = tokenize(residual)
            candidates = set()
            for term in keyword_terms:
                candidates |= self._docs_with(term)

        # Phrase terms also contribute to ranking
        phrase_terms = []
        for p in phrases:
            phrase_terms.extend(tokenize(p))
        all_terms = list(set(keyword_terms + phrase_terms))

        # 3. Apply phrase filter (must contain literal phrase)
        if phrases:
            # If the query was ONLY phrases, we have no candidates yet -
            # seed the candidate set with docs containing any phrase token
            # so the literal-phrase filter has something to work with.
            if not candidates and phrase_terms:
                for term in phrase_terms:
                    candidates |= self._docs_with(term)
            candidates = self._filter_by_phrases(candidates, phrases)

        # 4. Spell-correction suggestion if we got nothing
        suggestion = None
        if not candidates:
            raw_terms = [
                w for w in _TOKEN_RE.findall(query.lower())
                if w not in STOP_WORDS and len(w) >= 3
            ]
            corrections = self._suggest_corrections(raw_terms)
            if corrections:
                suggested_query = query
                for bad, good in corrections.items():
                    suggested_query = re.sub(
                        rf"\b{re.escape(bad)}\b", good,
                        suggested_query, flags=re.IGNORECASE
                    )
                if suggested_query.lower() != query.lower():
                    suggestion = suggested_query

        if not candidates or not all_terms:
            return {"results": [], "suggestion": suggestion, "total": 0}

        # 5. Rank
        ranked = self._rank(candidates, all_terms)[:top_k]

        # 6. Build display results
        raw_query_words = [
            w for w in re.findall(r"[a-zA-Z0-9]+", query)
            if w.upper() not in ("AND", "OR", "NOT")
        ] + phrases  # include literal phrases for highlighting

        out = []
        for doc_id, score in ranked:
            d = self.docs[doc_id]
            out.append({
                "url": d["url"],
                "title": d["title"],
                "snippet": self._make_snippet(d["text"], raw_query_words),
                "score": round(score, 3),
            })
        return {"results": out, "suggestion": suggestion, "total": len(out)}


# ------------------------------------------------------------------ #
# Flask app                                                          #
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)

# Try to load the index. On Vercel cold start, the file should exist
# in the deployed bundle. If not, the routes return a friendly message.
engine: PinkSearch | None
try:
    engine = PinkSearch(os.path.join(BASE_DIR, "data", "index.pkl"))
    print(f"[Pink Search] Index loaded: {engine.N} docs.")
except FileNotFoundError:
    engine = None
    print("[Pink Search] Index not found - run build_index.py first.")


@app.route("/")
def home():
    if engine is None:
        return ("Index not found. Run `python build_index.py` locally, "
                "commit data/index.pkl, then redeploy.")
    return render_template("index.html")


@app.route("/search")
def search():
    if engine is None:
        return ("Index not found. Run `python build_index.py` locally, "
                "commit data/index.pkl, then redeploy.")
    q = request.args.get("q", "").strip()
    if not q:
        return render_template("index.html")
    t0 = time.time()
    payload = engine.search(q, top_k=15)
    elapsed = round(time.time() - t0, 4)
    return render_template(
        "results.html",
        query=q,
        results=payload["results"],
        suggestion=payload["suggestion"],
        total=payload["total"],
        elapsed=elapsed,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
