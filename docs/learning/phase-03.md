# Phase 3: embeddings and vector storage

Phase 2 could show you the chunks. It could not tell you which chunk was about the question. This phase turns each chunk into a vector, stores those vectors in Chroma, and returns the nearest ones. A language model still does not write an answer. That is phase 4.

Read [phase 2](phase-02.md) first if the words chunk, page number, and document id are not already familiar.

## What you can run

Install the CPU build of PyTorch before the project, on Windows and on macOS or Linux. The README has the commands. CI uses the same order. If you skip it, pip may fetch a CUDA wheel of PyTorch, which is large and useless without an NVIDIA GPU.

```bash
streamlit run app.py
pytest
```

`pytest` uses a fake embedder and a temporary Chroma directory. It does not download a model and it does not use the network. CI also sets `HF_HUB_OFFLINE=1`, so a test that accidentally constructs the real model fails instead of downloading.

The first real upload in the app downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. No key is required. The files are about 90 MB and are cached under your home directory after that. Search then works offline.

There is one integration test that loads the real model. It is marked `slow` and skipped unless you opt in:

```bash
RUN_SLOW_TESTS=1 pytest -m slow tests/test_embeddings_slow.py
```

## Where the new code lives

`src/research_assistant/embeddings.py` defines `Embedder` and `SentenceTransformerEmbedder`. The protocol is two methods: `embed_documents` for a batch of chunks, and `embed_query` for one question. Both return L2-normalised vectors from the same model. `load_sentence_transformer` is cached with `lru_cache`, so the second document in a session does not load the weights again.

`src/research_assistant/vector_store.py` is `ChromaVectorStore`. It opens `CHROMA_DIR`, keeps one collection named `research_chunks`, and records the embedding model name in the collection metadata. Upsert uses the chunk id, so writing the same chunk twice does not create a second row. `delete_document` removes every row with that document id. `replace_document` upserts the new chunks and deletes ids that belonged to the document but are not in the new set, which matters when the chunk size changes.

`src/research_assistant/runtime.py` is the only place that chooses those two classes. A FAISS store or another embedder would be swapped there. The Streamlit file would not change, because it only calls `embed_documents`, `embed_query`, `upsert` / `replace_document`, `delete_document`, `query`, and `list_documents`.

## What an embedding is

A chunk of text is a string. A similarity function on strings that only counts shared words misses "sunlight" and "photosynthesis" unless those exact tokens appear in the query. An embedding model reads the string and returns a list of numbers, a vector. The training objective, roughly, is that texts about the same thing land near each other in that space, and texts about different things land far apart.

`all-MiniLM-L6-v2` produces 384 numbers. It is a small transformer, trained to make sentence embeddings, and it runs on CPU in well under a second once the weights are loaded. It is not the strongest public model. It is the right default for a laptop and for learning the shape of the pipeline. Change `EMBEDDING_MODEL` if you want another sentence-transformers id. You must also point `CHROMA_DIR` at a new folder. The collection refuses to search a second model against vectors from the first.

The same model encodes the chunks and the query. A vector from model A and a vector from model B do not live in the same space. Their cosine can be a number, and that number does not mean "these texts are about the same thing". The store records the model name and raises `ModelMismatchError` if you open the folder with a different `EMBEDDING_MODEL`.

## Cosine similarity, and why the vectors are normalised

Cosine similarity is the cosine of the angle between two vectors:

```text
cosine(a, b) = dot(a, b) / (|a| * |b|)
```

It ignores how long each vector is and keeps only the direction. Two texts about plants can have different lengths and still point the same way. Values near 1 mean the same direction. Values near 0 mean unrelated. Values near -1 mean opposite directions. MiniLM similarities for ordinary English are usually between 0 and 1.

If every vector already has length 1, the denominators are 1, and cosine similarity is just the dot product. That is why `embed_documents` and `embed_query` normalise. The library flag `normalize_embeddings=True` does it, and the wrapper normalises again so a future model cannot quietly break the contract. A zero vector is left as it is. Normal text does not produce one.

Chroma is configured with `hnsw:space = cosine`. For these unit vectors its distance is `1 - cosine_similarity`. Identical direction has distance 0. Unrelated has distance about 1. The UI shows a score of `1 - distance`, so a bigger number is a closer chunk. The tests check that an exact vector comes back with distance 0 and score 1, and that an orthogonal vector has score 0.

## How Chroma stores and searches

Each chunk is one row: an id (the chunk id), the vector, the text, and metadata (`filename`, `page`, `doc_id`, `chunk_index`, `chunk_id`, and the PDF page count). The folder is a local database plus an HNSW index. HNSW (hierarchical navigable small world) is a graph of the vectors. Search starts at a coarse layer and walks towards the query. It is an approximate nearest-neighbour search: it is much faster than comparing the query with every row, and it can miss the true nearest row on a large index. At the size of a few papers the difference is not the thing that will make an answer wrong. The thing that will make an answer wrong is a bad chunk, a scanned page, or the wrong model.

Upsert on the chunk id is idempotent. Re-indexing still deletes the document's previous ids first when the set of ids might have changed, via `replace_document`. Otherwise a smaller chunk size would leave the old long chunks in the index beside the new short ones.

On startup the page calls `list_documents` and shows what is already in the folder. Removing a row in the UI calls `delete_document`, which deletes by `doc_id`. Refreshing the browser does not delete the index. Deleting the `data/chroma` directory does.

## Chroma, FAISS, and pgvector

| Store | What you get | What you take on |
| --- | --- | --- |
| Chroma | Vectors, text, and metadata in one local folder. A query returns all three. | A library with its own release pace. Not a multi-user database. HNSW is approximate. |
| FAISS | A very fast similarity index, including on CPU. | You store the metadata yourself. Persistence, delete-by-document, and filtering are your code. |
| pgvector | Vectors inside Postgres, with the rest of a real application's data and permissions. | You run Postgres. Too much machinery for a single-user learning app. |

Chroma is the right weight here. The class boundary is small on purpose: if a later phase needs FAISS, it implements the same methods and `runtime.py` constructs it. There is no plugin registry.

## What the page does now

Upload still checks the PDF the way phase 2 did. Chunks that have text are embedded in a batch and written to Chroma. A spinner covers that work, and the sidebar reports how many seconds it took. A PDF with no extractable text is not indexed. The same bytes are skipped. Search embeds the query and prints the top K hits with filename, page, and score. Top K starts from `TOP_K` and can be changed in the sidebar. Nothing in that path calls Gemini, Groq, or Ollama.

## Commit messages on this branch

| Commit | What it contains |
| --- | --- |
| `feat: embed text with a cached sentence-transformers model` | `embeddings.py`, the fake embedder, the dependency pins |
| `feat: persist chunks in chroma with cosine similarity` | `vector_store.py`, `runtime.py`, the search models |
| `test: exercise the vector store without downloading a model` | Chroma tests against a temporary directory, and the skipped real-model test |
| `feat: index uploads and search them in the sidebar` | The Streamlit page |
| `ci: install the cpu build of pytorch` | The workflow install order, and offline pytest |
| `docs: explain embeddings and the chroma index` | README, architecture, this file |

## Interview questions

**1. What is an embedding, in one minute?**

It is a list of numbers that stands in for a piece of text. The model is trained so that texts about the same thing have vectors with a small angle between them. Retrieval is then "which stored vectors point the same way as the query vector?", not "which stored strings contain these words?".

**2. Why cosine similarity, and why normalise?**

Cosine ignores the length of the vectors and keeps the angle. After L2 normalisation the cosine is the dot product, which is cheap. Chroma's cosine distance is one minus that similarity, so the UI converts it back to a score where higher means closer. If you forgot to normalise, a longer chunk could dominate a distance that was supposed to be about meaning.

**3. Why must the query and the documents use the same model?**

Each model has its own coordinate system. A 384-dimensional MiniLM vector and a vector from another model are not comparable, even when the lengths match. The collection stores the model name and refuses to open if `EMBEDDING_MODEL` disagrees. The practical consequence is: new model, new `CHROMA_DIR`, re-index.

**4. What does HNSW approximate, and when does that matter?**

Nearest-neighbour search means finding the stored vector with the smallest distance to the query. Comparing the query with every row is exact and gets slow as the index grows. HNSW builds a layered graph and walks it. The walk is faster and can miss the true nearest neighbour. For a folder of papers you will not feel that miss. For a million-document corpus you would measure recall of the index itself, which is separate from recall of the right passage.

**5. Why Chroma here, and not FAISS or pgvector?**

FAISS is the better index if all you need is speed and you are happy to store filenames and page numbers in your own table. pgvector is the better index if the vectors should live next to users, permissions, and the rest of a Postgres application. Chroma keeps the vector, the text, and the metadata in one local folder with a small API. That is the whole product at this stage. The store class is small enough to replace.

**6. What does upsert buy, and what does it not buy?**

Upsert on the chunk id means saving the same chunk twice leaves one row, with the latest text and vector. It does not delete a previous chunk whose id disappeared because you changed the chunk size. `replace_document` upserts the new ids and deletes the stale ones for that document. Delete-by-`doc_id` is what the Remove button uses.

**7. Why can the unit tests pass without downloading MiniLM?**

The tests pass vectors in directly, or they use `FakeEmbedder`, which hashes tokens into a fixed number of buckets and normalises. Chroma still runs for real, in a temporary directory, so add, upsert, delete, top K, metadata, and the model-mismatch guard are genuine. The fake embedder does not prove that MiniLM ranks "sunlight" near "photosynthesis". That is the optional slow test, and the manual check in the app.

**8. The search box returned a chunk. Is that an answer?**

No. It is the passage the index thinks is nearest. It can be the right page and still not be a sentence you would send to a user as the answer. Phase 4 puts that passage, marked as untrusted text, in front of the configured free model. Until then the UI is honest: it shows the chunk, the file, the page, and the score.
