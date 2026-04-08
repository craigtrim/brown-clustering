"""
Precompute Brown clustering output for the class-based-ngrams article demo.

Reads the NLTK Brown corpus, takes the top N most frequent alphabetic words
(lowercased), runs the actual Brown clustering algorithm via the
`brown-clustering` PyPI package, and writes a viewer-ready JSON artifact.

Output schema (viewer.json):

{
    "corpus": {
        "name": "Brown corpus",
        "source": "NLTK brown corpus, all categories",
        "total_tokens": <int>,
        "vocab_size": <int>,
        "min_word_length": <int>
    },
    "params": {
        "m": <int>,                  // Brown clustering window size
        "alpha": <float>             // Laplace smoothing
    },
    "vocab": ["the", "of", ...],     // ordered by frequency, descending
    "frequencies": {"the": 62713, ...},
    "codes": {"monday": "0110101", ...},   // binary path from root to leaf
    "k_cuts": {
        "5":  [["...","..."], ["..."], ...],
        "10": [...],
        "20": [...],
        "50": [...]
    },
    "merge_tree": [                  // hierarchical structure for the dendrogram
        {
            "id": "leaf-monday",
            "label": "monday",
            "type": "leaf",
            "depth": <int>
        },
        ...
    ]
}

Run with:
    poetry install
    poetry run python precompute.py --vocab-size 500 --output ../../site/articles/class-based-ngrams.draft/clustering-demo/viewer.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import nltk
from brown_clustering import BigramCorpus, BrownClustering


def ensure_brown_corpus() -> None:
    """Download the NLTK Brown corpus if it is not already present."""
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        print("Downloading NLTK Brown corpus...", file=sys.stderr)
        nltk.download("brown", quiet=True)


def load_sentences(min_word_length: int) -> tuple[list[list[str]], Counter]:
    """
    Load the NLTK Brown corpus as a list of sentences.

    Each sentence is a list of lowercased alphabetic tokens at least
    `min_word_length` characters long. Punctuation, numbers, and short
    function-word noise are filtered out.

    Returns the sentence list and a Counter of token frequencies.
    """
    from nltk.corpus import brown

    sentences: list[list[str]] = []
    freq: Counter = Counter()

    for sent in brown.sents():
        cleaned = [
            tok.lower()
            for tok in sent
            if tok.isalpha() and len(tok) >= min_word_length
        ]
        if cleaned:
            sentences.append(cleaned)
            freq.update(cleaned)

    return sentences, freq


# =============================================================================
# AP NEWS CORPUS LOADER
# =============================================================================
#
# Stream-loads a directory of plain-text news articles (one per file) and
# yields cleaned sentence token lists. Designed for the ~800k-file
# "apnews-corpus" directory at ~/Downloads/apnews-corpus, but works on any
# flat directory of .txt files.
#
# Tokenization choices match the NLTK Brown loader for consistency:
#   - lowercase
#   - alphabetic tokens only (drops digits, punctuation)
#   - min word length filter
#
# Sentence segmentation is intentionally simple: split on terminal
# punctuation followed by whitespace. The corpus uses two formats:
#   1. Modern paragraphs: ". " separates sentences cleanly.
#   2. Mangled scrape format: " . " (space-period-space) used as a
#      sentence separator with extra padding. The same regex handles
#      both because we collapse whitespace first.
#
# Articles in this corpus average ~3.5KB each. With 804k files at
# ~600 tokens per article, the full corpus is roughly 480M tokens,
# in the same order of magnitude as the 365M-word AP corpus the
# Brown 1992 paper actually used.

# Sentence terminator: a period, !, or ? followed by whitespace.
# Fixed-width lookbehind so the Python re engine accepts it.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Common scrape artifacts to drop: bylines, datelines, photo credits,
# the kind of boilerplate that doesn't contribute meaningful trigrams.
# These show up as the first sentence of many articles and would
# inflate the cluster of proper nouns and timestamps with junk.
_BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*by\s+", re.IGNORECASE),
    re.compile(r"^\s*published\s*:", re.IGNORECASE),
    re.compile(r"^\s*updated\s*:", re.IGNORECASE),
    re.compile(r"^\s*\(reuters\)", re.IGNORECASE),
]


def _is_boilerplate(sentence: str) -> bool:
    return any(p.search(sentence) for p in _BOILERPLATE_PATTERNS)


def load_ap_news_sentences(
    corpus_dir: Path,
    min_word_length: int,
    max_files: int | None = None,
    progress_every: int = 5000,
) -> tuple[list[list[str]], Counter]:
    """
    Stream-load AP news corpus articles and return cleaned sentences.

    Reads at most `max_files` files (None = all). Each file is treated as
    an independent document. Whitespace is collapsed, sentences are split
    on terminal punctuation, boilerplate sentences (bylines etc.) are
    dropped, and tokens are normalized to lowercase alphabetic words of
    at least `min_word_length` characters.

    Returns the sentence list and a Counter of token frequencies.
    """
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"AP news corpus directory not found: {corpus_dir}")

    files = sorted(p for p in corpus_dir.iterdir() if p.suffix == ".txt")
    if max_files is not None:
        files = files[:max_files]

    print(f"  Reading {len(files):,} files from {corpus_dir}", file=sys.stderr)

    sentences: list[list[str]] = []
    freq: Counter = Counter()
    skipped_files = 0

    for i, path in enumerate(files):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            skipped_files += 1
            continue

        # Collapse all whitespace (including newlines) to single spaces.
        # Then split on sentence terminators.
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue

        for raw_sent in _SENT_SPLIT.split(text):
            if _is_boilerplate(raw_sent):
                continue
            cleaned = []
            for tok in raw_sent.split():
                stripped = tok.strip(".,;:!?\"'()[]{}—–-").lower()
                if stripped.isalpha() and len(stripped) >= min_word_length:
                    cleaned.append(stripped)
            if cleaned:
                sentences.append(cleaned)
                freq.update(cleaned)

        if (i + 1) % progress_every == 0:
            print(
                f"    [{i + 1:,}/{len(files):,}] "
                f"{len(sentences):,} sentences, "
                f"{sum(freq.values()):,} tokens, "
                f"{len(freq):,} types",
                file=sys.stderr,
            )

    if skipped_files:
        print(f"  Skipped {skipped_files} unreadable files", file=sys.stderr)

    return sentences, freq


def restrict_to_top_n(
    sentences: list[list[str]],
    freq: Counter,
    vocab_size: int,
) -> tuple[list[list[str]], list[str]]:
    """
    Restrict the corpus to its top-N most frequent words.

    Words outside the top N are dropped from each sentence (the surrounding
    structure is preserved). The returned vocab is ordered by frequency,
    descending.
    """
    top = [w for w, _ in freq.most_common(vocab_size)]
    keep = set(top)
    restricted = [
        [tok for tok in sent if tok in keep]
        for sent in sentences
    ]
    restricted = [s for s in restricted if len(s) >= 2]
    return restricted, top


def _longest_common_prefix(strings: list[str]) -> str:
    """Return the longest common prefix of a list of bit-strings."""
    if not strings:
        return ""
    shortest = min(strings, key=len)
    for i, ch in enumerate(shortest):
        if any(s[i] != ch for s in strings):
            return shortest[:i]
    return shortest


def build_merge_tree_and_cuts(
    base_clusters: list[list[str]],
    library_codes: dict[str, str],
    cuts: list[int],
) -> tuple[dict[str, list[list[str]]], dict[str, str]]:
    """
    Build a clean merge tree above the m base clusters and derive
    K-cluster cuts plus compact per-word binary codes from it.

    Why we ignore the library codes for the displayed tree:
    `brown-clustering` produces correct but pathologically long codes
    (median 80+ bits, max 400+ bits at vocab=1000) because it absorbs
    leftover singletons via a long linear chain after the m-cluster
    phase. The semantically-meaningful clustering all happens in the
    short-prefix region of those codes; the long suffixes are noise.

    Instead we rebuild a clean binary tree of just the m base clusters
    by repeatedly merging sibling clusters (the pair whose
    library-code anchors share the deepest common prefix). The result
    is a balanced-ish binary tree on m leaves with codes of length
    ~ceil(log2(m)). Every word in a base cluster shares the same
    compact code (its cluster's path from the root of this tree),
    which makes "same cluster = same code" visually obvious to the
    reader.

    Returns:
        (k_cuts, compact_codes)
    """
    m = len(base_clusters)

    # Each cluster carries its anchor (LCP of library codes), its word
    # list, and a tree-node id we can later assign a path to.
    @dataclass
    class Node:
        node_id: int
        anchor: str
        words: list[str]
        children: list[int] | None = None  # None for leaves; [left, right] for internal

    nodes: dict[int, Node] = {}
    next_id = 0

    def new_node(anchor: str, words: list[str], children=None) -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        nodes[nid] = Node(node_id=nid, anchor=anchor, words=sorted(words), children=children)
        return nid

    # Initialize: one node per base cluster (leaves of the new tree)
    leaf_ids: list[int] = []
    for cl in base_clusters:
        anchor = _longest_common_prefix([library_codes[w] for w in cl])
        leaf_ids.append(new_node(anchor, cl))

    # Snapshot k_cuts dict
    out_cuts: dict[str, list[list[str]]] = {}
    if m in cuts:
        out_cuts[str(m)] = sorted(
            [nodes[nid].words for nid in leaf_ids],
            key=lambda g: (-len(g), g[0] if g else ""),
        )

    # Agglomerate upward, merging the pair of active nodes whose
    # anchors share the deepest common prefix.
    active: list[int] = list(leaf_ids)
    target_ks = set(cuts)

    while len(active) > 1:
        best_pair = (0, 1)
        best_lcp_len = -1
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                a = nodes[active[i]].anchor
                b = nodes[active[j]].anchor
                ll = 0
                while ll < len(a) and ll < len(b) and a[ll] == b[ll]:
                    ll += 1
                if ll > best_lcp_len:
                    best_lcp_len = ll
                    best_pair = (i, j)

        i, j = best_pair
        left_id, right_id = active[i], active[j]
        left, right = nodes[left_id], nodes[right_id]
        # Order children: smaller cluster on the left (cosmetic)
        if len(left.words) > len(right.words):
            left_id, right_id = right_id, left_id
            left, right = right, left
        merged_anchor = _longest_common_prefix([left.anchor, right.anchor])
        merged_words = sorted(left.words + right.words)
        merged_id = new_node(merged_anchor, merged_words, children=[left_id, right_id])
        active = [a for k, a in enumerate(active) if k != i and k != j]
        active.append(merged_id)

        if len(active) in target_ks:
            out_cuts[str(len(active))] = sorted(
                [nodes[nid].words for nid in active],
                key=lambda g: (-len(g), g[0] if g else ""),
            )

    # Walk the tree from the root, assigning binary paths to every node.
    # The root is `active[0]`; leaves are the original m base clusters.
    root_id = active[0]
    paths: dict[int, str] = {root_id: ""}
    stack = [root_id]
    while stack:
        nid = stack.pop()
        node = nodes[nid]
        path = paths[nid]
        if node.children:
            left_id, right_id = node.children
            paths[left_id] = path + "0"
            paths[right_id] = path + "1"
            stack.append(left_id)
            stack.append(right_id)

    # Compact per-word code = path of the leaf cluster the word lives in
    compact_codes: dict[str, str] = {}
    for nid in leaf_ids:
        path = paths[nid]
        for w in nodes[nid].words:
            compact_codes[w] = path

    return out_cuts, compact_codes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=500,
                        help="Top-N most frequent words to cluster (default: 500)")
    parser.add_argument("--m", type=int, default=500,
                        help="Brown clustering target number of terminal classes (default: 500)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Laplace smoothing parameter (default: 0.5)")
    parser.add_argument("--min-word-length", type=int, default=3,
                        help="Drop tokens shorter than this (default: 3)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Where to write viewer.json")
    parser.add_argument("--ap-news-dir", type=Path, default=None,
                        help="Use the AP news corpus at this directory "
                             "(plain text files, one article per file) "
                             "instead of the NLTK Brown corpus.")
    parser.add_argument("--ap-news-max-files", type=int, default=None,
                        help="Cap the number of AP news files read "
                             "(useful for smoke tests). Default: read all.")
    args = parser.parse_args()

    if args.ap_news_dir is not None:
        print(f"Loading AP news corpus from {args.ap_news_dir} "
              f"(min_word_length={args.min_word_length}, "
              f"max_files={args.ap_news_max_files})...", file=sys.stderr)
        sentences, freq = load_ap_news_sentences(
            args.ap_news_dir,
            min_word_length=args.min_word_length,
            max_files=args.ap_news_max_files,
        )
        corpus_meta = {
            "name": "AP News corpus",
            "source": (
                f"Local plain-text news corpus at {args.ap_news_dir.name}, "
                f"{args.ap_news_max_files or 'all'} files"
            ),
        }
    else:
        ensure_brown_corpus()
        print(f"Loading NLTK Brown corpus "
              f"(min_word_length={args.min_word_length})...", file=sys.stderr)
        sentences, freq = load_sentences(args.min_word_length)
        corpus_meta = {
            "name": "Brown corpus",
            "source": "NLTK brown corpus, all categories",
        }

    total_tokens = sum(freq.values())
    print(f"  {len(sentences):,} sentences, {total_tokens:,} tokens, "
          f"{len(freq):,} unique types", file=sys.stderr)

    print(f"Restricting to top {args.vocab_size} words...", file=sys.stderr)
    restricted, vocab = restrict_to_top_n(sentences, freq, args.vocab_size)
    print(f"  {len(restricted):,} sentences after restriction", file=sys.stderr)

    print(f"Building bigram corpus (alpha={args.alpha})...", file=sys.stderr)
    corpus = BigramCorpus(restricted, alpha=args.alpha, min_count=0)

    print(f"Running Brown clustering (m={args.m})... this may take a few minutes",
          file=sys.stderr)
    clustering = BrownClustering(corpus, m=args.m)
    clusters = clustering.train()
    library_codes = clustering.codes()
    print(f"  Done. {len(clusters)} terminal classes, {len(library_codes)} word codes",
          file=sys.stderr)

    print("Building clean merge tree and K-cuts...", file=sys.stderr)
    # Logarithmic-ish ladder of cut points; clamped to <= args.m below.
    candidate_cuts = [4, 8, 16, 32, 50, 75, 100, 150, 200, 300, args.m]
    requested_cuts = sorted({k for k in candidate_cuts if k <= args.m})
    k_cuts, compact_codes = build_merge_tree_and_cuts(
        clusters, library_codes, requested_cuts
    )
    code_lens = [len(c) for c in compact_codes.values()]
    print(f"  Compact codes: min={min(code_lens)} max={max(code_lens)} "
          f"median={sorted(code_lens)[len(code_lens)//2]} bits",
          file=sys.stderr)

    # Restrict frequencies dict to clustered vocab
    clustered_freq = {w: freq[w] for w in compact_codes if w in freq}

    viewer = {
        "corpus": {
            **corpus_meta,
            "total_tokens": total_tokens,
            "vocab_size": len(compact_codes),
            "min_word_length": args.min_word_length,
        },
        "params": {
            "m": args.m,
            "alpha": args.alpha,
        },
        "vocab": sorted(compact_codes.keys(), key=lambda w: -clustered_freq.get(w, 0)),
        "frequencies": clustered_freq,
        "codes": compact_codes,
        "k_cuts": k_cuts,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(viewer, f, indent=2)
    size_kb = args.output.stat().st_size / 1024
    print(f"Wrote {args.output} ({size_kb:.1f} KB)", file=sys.stderr)


if __name__ == "__main__":
    main()
