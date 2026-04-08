# brown-clustering

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Poetry](https://img.shields.io/badge/packaging-poetry-60A5FA.svg)](https://python-poetry.org/)
[![Algorithm](https://img.shields.io/badge/algorithm-Brown%201992-1a8917.svg)](https://aclanthology.org/J92-4003/)
[![Tokens](https://img.shields.io/badge/tokens-415M-1a8917.svg)](#highlights)
[![Articles](https://img.shields.io/badge/articles-804k-1a8917.svg)](#highlights)
[![Vocab](https://img.shields.io/badge/vocab-2000-1a8917.svg)](#highlights)
[![Classes](https://img.shields.io/badge/classes-500-1a8917.svg)](#highlights)
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)

Reproduction of the [Brown et al. (1992)](https://aclanthology.org/J92-4003/)
class-based n-gram clustering algorithm on a 415-million-token news corpus.

Companion code for a
[deep-dive article](https://craigtrim.com/articles/class-based-ngrams/)
on the paper and its long afterlife in NLP.

## Highlights

- **415,159,855 tokens**, 27,556,229 sentences, 637,900 unique word types,
  drawn from an 804,092-article news corpus (AP / Reuters / wire syndication,
  ca. 2013–2016).
- Top **2,000** most frequent words clustered into **500** terminal classes.
- End-to-end wall time on a 20-core workstation with 119 GB of RAM:
  a few minutes of tokenization followed by **~27 seconds** of actual
  Brown clustering.
- The algorithm reproduces every canonical cluster the paper reports.
  Months and weekdays land in one cluster. First names in another.
  Country and place names in a third. Reporting verbs, modal auxiliaries,
  family-role nouns, ordinals, physical locations: all recovered with no
  supervision, from raw co-occurrence counts alone.

## What this repo contains

```
brown-clustering/
├── README.md
├── pyproject.toml          # Poetry config
├── poetry.lock             # Pinned deps
├── precompute.py           # The pipeline
└── outputs/
    ├── apnews-full-v2000-m500.json   # The full-corpus clustering
    └── apnews-full-v2000-m500.log    # Run log (tokenization + clustering)
```

`outputs/apnews-full-v2000-m500.json` is a viewer-ready JSON artifact with
the vocabulary, frequencies, binary codes, and K-cluster cuts at
`K ∈ {4, 8, 16, 32, 50, 75, 100, 150, 200, 300, 500}`. See **Output schema**
below.

## The corpus is not in this repo

The 4.6 GB unzipped news corpus (and the 1.6 GB zip) is not checked in.
It is not ours to redistribute, and GitHub would reject it on size alone.

To reproduce the output from scratch, place the corpus at:

```
data/apnews-corpus/
    article_000001.txt
    article_000004.txt
    ...
```

The pipeline expects a flat directory of `.txt` files, one article per
file, plain text. Tokenization is deliberately simple and permissive
(lowercase, alphabetic only, configurable minimum word length) so this
can work with any plain-text news corpus you have lying around.

## Quick start

```bash
# Install Poetry if you do not have it
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install --no-root

# Run the pipeline on the full corpus
poetry run python precompute.py \
  --ap-news-dir data/apnews-corpus \
  --vocab-size 2000 \
  --m 500 \
  --output outputs/apnews-full-v2000-m500.json
```

Or against the NLTK Brown corpus (no local files needed, no `--ap-news-dir`
flag):

```bash
poetry run python precompute.py \
  --vocab-size 500 \
  --m 100 \
  --output outputs/brown-corpus-v500-m100.json
```

## Pipeline overview

`precompute.py` is intentionally small. It has three phases:

1. **Load and tokenize.** Stream the corpus from disk. For each article,
   collapse whitespace, split sentences on terminal punctuation, drop
   boilerplate bylines and datelines, and emit lowercase alphabetic
   tokens above a minimum length threshold. Output is a list of sentence
   token lists and a global frequency counter.

2. **Restrict and cluster.** Take the top *V* most frequent words as the
   active vocabulary, drop everything else from the sentence list, and
   pass the restricted corpus to the
   [`brown-clustering`](https://pypi.org/project/brown-clustering/)
   library, which runs the actual Brown 1992 algorithm with an *m*-word
   sliding window.

3. **Build a clean tree and K-cuts.** The library's raw codes are
   correct but pathologically long (median 80+ bits) because it absorbs
   leftover singletons through a linear tail. We rebuild a compact
   balanced-ish binary tree over just the *m* terminal classes by
   repeatedly merging sibling clusters (the pair whose anchors share
   the deepest common prefix), then walk it to assign short prefix
   codes to every word. The viewer JSON carries both the codes and
   a ladder of K-cluster cuts derived from the same tree.

## The actual clustering output

At **K = 50** on the AP corpus, the clusters are obvious without any
labels. Reproduced from `outputs/apnews-full-v2000-m500.json`:

| Theme | Sample members |
|---|---|
| Months + weekdays | `april august december february friday january july june march monday november october saturday september` |
| First names | `adam alex andrew andy anthony ben brown bush cameron charles chris clinton daniel david` |
| Country and place names | `afghanistan africa america angeles apple arsenal australia barcelona boston brazil britain california canada carolina` |
| Reporting verbs | `added admitted announced argued believes claimed confirmed declared denied discovered emerged explained filed found` |
| Modal / auxiliary verbs | `agreed attempted can cannot continued could decided declined did does expect failed managed may` |
| Human roles | `actor actress boss boy captain coach defender doctor driver fan girl governor leader man` |
| Prepositions | `above according across around below during following from inside leading near outside over parts` |
| Ordinals | `fifth final first fourth opening second third title` |
| Number words | `eight few five four multiple nine seven several six ten three two various` |

At **K = 100** the algorithm starts carving finer slices:

| Theme | Sample members |
|---|---|
| Family roles | `brother cent colleagues crew daughter family father fellow friend friends funeral girlfriend husband mother` |
| Progressive verbs | `acting allowing becoming being breaking bringing causing coming driving eating falling finding flying getting` |
| Physical locations | `air airlines airport army bank bay beach bridge bus center centre church city club` |
| News media and institutions | `bbc champion champions championship civil climate cnn county court crown cup daily district fox` |

No supervision. No part-of-speech tagger. No ontology. Just co-occurrence
counts from 415 million words of running news text and a mutual
information objective.

## Output schema

```json
{
    "corpus": {
        "name": "AP News corpus",
        "source": "Local plain-text news corpus at apnews-corpus, all files",
        "total_tokens": 415159855,
        "vocab_size": 2000,
        "min_word_length": 3
    },
    "params": {"m": 500, "alpha": 0.5},
    "vocab": ["the", "and", "that", "..."],
    "frequencies": {"the": 28513042, "...": "..."},
    "codes": {"monday": "0110101", "tuesday": "0110101", "...": "..."},
    "k_cuts": {
        "4":   [["..."], ["..."], ["..."], ["..."]],
        "8":   [...],
        "16":  [...],
        "32":  [...],
        "50":  [...],
        "75":  [...],
        "100": [...],
        "150": [...],
        "200": [...],
        "300": [...],
        "500": [...]
    }
}
```

`vocab` is ordered by frequency, descending. `codes` gives each word a
short binary path through the compact merge tree (words in the same
terminal cluster share identical codes). `k_cuts[k]` is a list of `k`
word lists, where each list is one cluster at that granularity. Cuts
are sorted by cluster size descending.

## Command-line reference

```
precompute.py [--ap-news-dir DIR] [--ap-news-max-files N]
              [--vocab-size V] [--m M] [--alpha A]
              [--min-word-length L] --output PATH
```

| Flag | Default | Purpose |
|---|---|---|
| `--ap-news-dir` | (none) | Directory of `.txt` files, one article per file. If omitted, uses the NLTK Brown corpus instead. |
| `--ap-news-max-files` | all | Cap on how many files to read. Useful for smoke tests. |
| `--vocab-size` | 500 | Top-N most frequent words to cluster. |
| `--m` | 500 | Brown clustering window size (terminal class count). |
| `--alpha` | 0.5 | Laplace smoothing parameter for the bigram counts. |
| `--min-word-length` | 3 | Drop tokens shorter than this. |
| `--output` | *(required)* | Where to write the JSON artifact. |

## Dependencies

- Python 3.12
- [`brown-clustering`](https://pypi.org/project/brown-clustering/) 0.1.6
  (the actual 1992 algorithm implementation)
- `nltk` 3.9 (only needed if you use the NLTK Brown corpus path)
- Transitively: `numpy`, `numba`, `tqdm`, `regex`, `joblib`

All pinned in `poetry.lock`. No GPU required, no CUDA, no accelerator.
The algorithm is pure Python arithmetic over a sparse class-bigram
matrix and finishes in under a minute at V = 2000 on a single CPU core.

## See also

- Brown, P.F., Della Pietra, V.J., deSouza, P.V., Lai, J.C., & Mercer, R.L.
  (1992).
  ["Class-Based n-gram Models of Natural Language."](https://aclanthology.org/J92-4003/)
  *Computational Linguistics*, 18(4), 467–479.
- ["The Hedge Fund That Started as a Clustering Algorithm"](https://craigtrim.com/articles/class-based-ngrams/)
  — long-form companion article on the paper, its authors, and its
  afterlife as the standard NLP feature between 1992 and 2013.
