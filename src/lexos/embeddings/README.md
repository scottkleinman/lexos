# README

This is the beginnings of a user guide for the `embeddings` module.

All examples below assume this small sample corpus and document labels:

```python
from lexos.embeddings import get_embedder

texts = [
    "Call me Ishmael. Some years ago—never mind how long precisely...",
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
    "Happy families are all alike; every unhappy family is unhappy in its own way.",
]
labels = ["moby_dick.txt", "pride_and_prejudice.txt", "anna_karenina.txt"]
```

## 1. spaCy (`backend="spacy"`)

Uses Lexos's core spacy dependency with zero extra installs. You can pass either a model name string or an already-loaded spacy.Language object to avoid loading the pipeline twice.

```python
import spacy

# Option A: Load by model name (use _md, _lg, or _trf for full word vectors)
spacy_embedder = get_embedder(
    backend="spacy",
    model="en_core_web_md",
    batch_size=32,
    normalize=True,
)

# Get a NumPy array of shape (3, 300)
vectors = spacy_embedder.embed(texts)

# Or get a DTM-equivalent pandas DataFrame with document labels
df_spacy = spacy_embedder.to_dataframe(texts, labels=labels)

# Option B: Reuse an existing spaCy Language instance
nlp = spacy.load("en_core_web_md")
spacy_embedder_reused = get_embedder(backend="spacy", model=nlp)
df_spacy_reused = spacy_embedder_reused.to_dataframe(texts, labels=labels)
```

## 2. FastEmbed / ONNX Runtime (`backend="fastembed"` or `"onnx"`)

Runs quantized ONNX models fast on CPU without requiring PyTorch (`pip install 'lexos[embeddings-onnx]'`).

```python
onnx_embedder = get_embedder(
    backend="fastembed",  # alias: "onnx"
    model_name="BAAI/bge-small-en-v1.5",
    batch_size=32,
    max_length=512,
    threads=4,  # Optional: limit CPU threads
    normalize=True,
)

# Shape: (3, 384)
vectors = onnx_embedder.embed(texts)
df_onnx = onnx_embedder.to_dataframe(texts, labels=labels)
```

## 3. Ollama (`backend="ollama"`)

Connects to a local or remote Ollama server (`pip install 'lexos[embeddings-ollama]'`). Make sure the model has been pulled first (e.g., `ollama pull nomic-embed-text`).

```python
ollama_embedder = get_embedder(
    backend="ollama",
    model="nomic-embed-text",
    host="http://localhost:11434",
    batch_size=32,
    truncate=True,
    options={"num_ctx": 4096},  # Optional: override context window size
    normalize=True,
)

# Shape: (3, 768)
vectors = ollama_embedder.embed(texts)
df_ollama = ollama_embedder.to_dataframe(texts, labels=labels)
```

## 4. SentenceTransformers (`backend="sentence_transformers"` or `"st"`)

Best out-of-the-box semantic embeddings when PyTorch is installed `(pip install 'lexos[embeddings-st]'`). Supports instruction prefixes via prompt.

```python
st_embedder = get_embedder(
    backend="sentence_transformers",  # aliases: "sentence-transformers", "st"
    model_name="all-MiniLM-L6-v2",
    batch_size=32,
    prompt=None,  # e.g., "passage: " for E5 models
    normalize=True,
)

# Shape: (3, 384)
vectors = st_embedder.embed(texts)
df_st = st_embedder.to_dataframe(texts, labels=labels)
```

## 5. HuggingFaceTransformers (`backend="transformers"` or `"hf"`)

Direct PyTorch + `AutoModel` access (`pip install 'lexos[embeddings-hf]'`), ideal for specialized historical or domain-specific checkpoints (e.g., `LatinBERT`, `MacBERTh)` with explicit pooling control.

```python
hf_embedder = get_embedder(
    backend="transformers",  # aliases: "hf", "huggingface"
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    pooling="mean",  # "mean" or "cls"
    batch_size=16,
    max_length=512,
    device=None,  # Auto-detects "cuda", "mps", or "cpu"
    normalize=True,
)

# Shape: (3, 384)
vectors = hf_embedder.embed(texts)
df_hf = hf_embedder.to_dataframe(texts, labels=labels)
```

## Drop-In DTM Workflow Example

Because every backend returns an identical DataFrame structure (`index=labels, columns=["dim_0", "dim_1", ...]`), downstream Lexos clustering or distance calculations work identically across all five backends:

```python
from scipy.spatial.distance import pdist, squareform
import pandas as pd

embedder = get_embedder("fastembed", model_name="BAAI/bge-small-en-v1.5")
dtm_equiv = embedder.to_dataframe(texts, labels=labels)

# Compute pairwise cosine distance matrix directly from the embedding DataFrame
dist_matrix = pd.DataFrame(
    squareform(pdist(dtm_equiv.values, metric="cosine")),
    index=dtm_equiv.index,
    columns=dtm_equiv.index,
)
print(dist_matrix)
```

## Long-Document Chunking Strategies

There are three built-in long-document chunking support (`"truncate"`, `"mean_pool_chunks"`, and `"expand"`).

Because different backends use different tokenizers (Hugging Face, ONNX, Ollama, spaCy), implementing a word-based sliding window chunker directly in `BaseEmbedder` keeps chunking backend-agnostic, deterministic, and independent of external tokenizer APIs:

1. `"truncate"` (Default): Passes documents straight through to the backend, letting the backend's native `max_length / truncate` handle cutoff.
2. `"mean_pool_chunks"`: Splits documents exceeding `chunk_size` words into overlapping windows (controlled by `chunk_overlap`), embeds all windows in a single flattened batch for speed, and computes the mean vector per document (re-normalizing afterward so unit length is preserved). Output shape remains (n_docs, n_dims).
3. `"expand"`: Splits long documents into overlapping windows and keeps each chunk as its own row in the output array and DataFrame (e.g., `doc_0_chunk_0`, `doc_0_chunk_1`), returning a (`expanded_texts`, `expanded_labels`) mapping cleanly.

## Example Usage with Long Documents

Because `BaseEmbedder` handles all three strategies, every backend (`spacy`, `fastembed`, `ollama`, `sentence_transformers`, `transformers`) automatically inherits them:

```python
from lexos.embeddings import get_embedder

long_novel = " ".join(["Call me Ishmael."] * 500)  # 1,500 words
short_poem = "Because I could not stop for Death – He kindly stopped for me."
texts = [long_novel, short_poem]
labels = ["moby_dick.txt", "dickinson.txt"]

# 1. Mean-pool chunks -> Keeps 1 row per document (shape: 2 x 384)
embedder_pooled = get_embedder(
    backend="fastembed",
    long_doc_strategy="mean_pool_chunks",
    chunk_size=350,
    chunk_overlap=50,
)
df_pooled = embedder_pooled.to_dataframe(texts, labels=labels)
# df_pooled.index -> ['moby_dick.txt', 'dickinson.txt']

# 2. Expand chunks -> Splits long_novel into rows, keeps short_poem intact
embedder_expanded = get_embedder(
    backend="fastembed",
    long_doc_strategy="expand",
    chunk_size=350,
    chunk_overlap=50,
)
df_expanded = embedder_expanded.to_dataframe(texts, labels=labels)
# df_expanded.index -> ['moby_dick.txt_chunk_0', 'moby_dick.txt_chunk_1', ..., 'dickinson.txt']
```

## TO DO

1. Add load and save methods
2. Write a pytest test suite with Pydantic validation edge cases and mocked backends.
