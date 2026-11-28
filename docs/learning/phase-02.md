# Phase 2: PDF processing and chunking

Phase 1 gave the project a configuration object and a page that reports which free model is selected. This phase is the first time a PDF is opened. The text is cleaned, split into chunks, and held in the browser session. Nothing is embedded and nothing is sent to Gemini, Groq, or Ollama.

Read this after [phase 1](phase-01.md). The design context is still [the architecture note](../architecture.md).

## What you can run

```bash
streamlit run app.py
pytest
```

Set `LLM_PROVIDER=ollama` if you do not have a key yet. The upload path does not call a model. `pytest` builds its PDFs in memory with PyMuPDF and does not use the network.

Upload a PDF in the sidebar. The main column shows the filename, the page count (including blank pages), and the chunk count (blank pages produce none). Change chunk size or overlap and the counts update without reading the file again, because the cleaned pages stay in session state.

## Where the new code lives

`src/research_assistant/models.py` holds `Page`, `Document`, and `Chunk`. They are frozen Pydantic models. A document's `page_count` has to match its page list, and the pages have to be numbered `1..n` in order. That invariant is what makes a citation possible later: page 3 is the third page of the file, not the third page that happened to contain text.

`src/research_assistant/document_processor.py` does the work. `extract_document` reads bytes. `chunk_document` splits pages. `clean_extracted_text` is separate so the hyphenation rules can be tested without building a PDF.

`app.py` grew a sidebar. The provider panel from phase 1 is still there, and it still refuses to print a key.

## Why chunk size and overlap matter

A language model has a context window, and a retriever has a similarity function. Both of them work on pieces of text, not on a whole paper. The piece is the chunk.

**Chunk size** is the maximum number of characters in one piece. This project counts characters, not tokens. A token is roughly 3–4 characters of English, so the default of 800 characters is a few hundred tokens. That is a teaching default, not a tuned one.

Too small, and the chunk loses the sentence that explains the number. A retriever can return "the accuracy was 0.03" with no mention of the dataset. Too large, and the chunk mixes several topics. The nearest-neighbour score is then an average of those topics, and the passage you hand the model later is padded with text that did not answer the question. Larger chunks also cost more when a model is finally called, because you send more text per hit.

**Overlap** is the tail of one chunk copied onto the start of the next. It exists because a cut falls in the middle of a sentence. With overlap, that sentence appears whole in at least one of the two chunks. The default is 120 characters on an 800-character chunk, about 15 percent.

Too little overlap, and the boundary sentence is sliced. Too much overlap, and neighbouring chunks are almost the same passage. Retrieval then returns duplicates, and you have spent the overlap budget repeating text instead of covering the paper. Overlap must be smaller than the chunk size. If it is not, the window never moves forward. Phase 1 already rejects that configuration. The sidebar rejects it too.

Rough guidance for this project, until phase 8 measures it:

| Choice | When it is reasonable |
| --- | --- |
| 400–800 characters, overlap 10–20% | Short papers, definitions, a laptop demo |
| 800–1500 characters, overlap about 10–15% | Methods sections where a claim needs the sentence before it |
| Fixed size, small overlap | A baseline, so you can see what the recursive splitter is buying |
| Overlap above about 30% | Usually waste. You are storing the same sentence twice |

`CHUNK_STRATEGY=recursive` is the default. It tries to cut on a blank line, then a newline, then a sentence ending, then a space, and only then on a raw character. The cut is allowed to be a bit shorter than `CHUNK_SIZE` so it can land on one of those boundaries. The overlap is then also snapped to a boundary, so it may be shorter than the number you asked for. That is the point of the strategy.

`CHUNK_STRATEGY=fixed` ignores all of that and takes the next `CHUNK_SIZE` characters, stepping forward by `CHUNK_SIZE - CHUNK_OVERLAP`. Use it when you want to see the cost of a naive cut. The tests check that this overlap is exact.

LangChain's `RecursiveCharacterTextSplitter` (`langchain-text-splitters==1.2.0`) implements the recursive strategy. Writing that splitter yourself is easy to get slightly wrong: separators have to be tried in order, long pieces have to be split again with the next separator, and the overlap has to be applied after the merge. The library is small and does not pull in a model client. The fixed splitter is a short loop in `document_processor.py`, so the baseline stays readable. The rest of LangChain, the part that calls a model, is still phase 4.

## Chunks do not cross a page

A chunk has one `page_number`. If a sentence starts at the bottom of page 4 and ends on page 5, you get two chunks. Overlap is not copied across that boundary.

The loss is continuity. The retriever might return only the first half of the sentence. The gain is that the page number is true. Phase 5 is supposed to cite the filename and the page the text came from. A chunk that contained both pages would force the citation to pick one, or to show a range we have not designed. Keeping the cut at the page is the smaller lie.

`chunk_index` still counts from 0 across the whole document, in page order, so the chunks have a single sequence. `chunk_id` is the SHA-256 of the document id, the page, the index, the strategy, and the text. Change the overlap and the ids change, because the text changed. Load the same file with the same settings and the ids come back the same.

## How extraction works

`extract_document` never looks at the file extension.

1. Reject an empty buffer.
2. Reject a buffer longer than `MAX_UPLOAD_MB` mebibytes (`1024 * 1024` bytes). This happens before PyMuPDF is asked to parse, so a huge file does not become a parser problem.
3. Require the bytes to start with `%PDF`.
4. Open the stream with PyMuPDF 2.2. A failure here is reported as a corrupt file.
5. If the document needs a password, stop. There is no password box in this phase.
6. If `page_count` is above `MAX_PAGES` (default 200), stop before copying the text out.
7. Read each page with `get_text("text")`, then clean it.

Cleaning normalises newlines, collapses runs of spaces, and limits blank lines to one paragraph break. Hyphenation is conservative. A line that ends in a hyphen is joined to the next line only when both sides are lowercase letters. `informa-` plus `tion` becomes `information`. Prefixes such as `well`, `self`, and `co` keep the hyphen, so `well-` plus `known` becomes `well-known` rather than `wellknown`. `COVID-` plus `19` is left broken across the line, because the next character is a digit. PyMuPDF has a `TEXT_DEHYPHENATE` flag that joins all of those cases, including the ones we want to keep. We do not turn that flag on.

The document id is `hashlib.sha256` of the original bytes, not of the cleaned text and not of the filename. Two uploads of the same file, even under different names, produce the same id. The sidebar skips the second one and says which filename is already loaded. A different scan of the same paper is a different file and is kept. Hashing the rendered text would hide that difference, and it would also treat two different papers with the same extracted words as duplicates.

Blank pages stay in the `pages` list with empty text. They do not become chunks. A warning names them. If every page is empty, the warning says the file may be a scan and that this phase does not run OCR. The document is still listed, with a chunk count of zero, so you can see the file was read and then remove it.

## What extraction will get wrong

**Scanned PDFs.** A scan is a picture of a page. PyMuPDF returns no characters. OCR (Tesseract or a hosted vision model) is a different project. A hosted vision model would also send the page image to someone else, which breaks the "no paid services, and be honest about what leaves the machine" rule. OCR is out of scope until it can run locally and is measured.

**Tables.** `get_text("text")` reads cells in an order that often is not the reading order of the table. Numbers get separated from their column headers. We do not try to rebuild tables in this phase. If a result depends on a table, expect the chunk to be a weak representation of it.

**Two-column layouts.** Text can come out column by column, or interleaved, depending on how the PDF was written. Sorting by coordinates made a simple two-column sample worse in a trial (both columns landed on one line), so extraction does not pass `sort=True`. Do not trust the chunk order inside a page of a two-column paper. The page number is still right.

**Hyphenation at a real compound.** The prefix list is small. A compound we did not list, split at its hyphen at the end of a line, can be glued into one word. That is the conservative rule failing closed in the other direction. The learning trade-off is written down so you can change the list with your eyes open.

## Security notes for this phase

A PDF is a program the parser executes, in the practical sense that a malicious file can waste CPU or hit a parser bug. The controls here are boring and they are the ones that matter:

- The size cap is applied to `len(data)` before `pymupdf.open`.
- The header must be `%PDF`. Renaming `notes.txt` to `notes.pdf` does not get it parsed.
- Page count is capped.
- Encrypted files are rejected. We do not accept a password and then store it in the session.
- The filename is reduced to its last path segment. `../../secret.pdf` is stored as `secret.pdf`, and it is only a label. The bytes are never opened as a filesystem path.
- Parser failures become a one-line message. The raw bytes are not written into the warning.
- Logs record the filename, the page count, and the first 12 hex characters of the document id. They do not record the page text.
- The session is the only store. Refreshing the page drops the documents. Phase 3 is when a vector index appears, and that index will be gitignored the way `data/chroma` already is.

PyMuPDF is AGPL-3.0. For a local portfolio that is a reasonable dependency. If you later offer this app as a network service, read that licence before you ship. The import sits in one module so a replacement extractor has a single door.

## Commit messages on this branch

| Commit | What it contains |
| --- | --- |
| `feat: add document and chunk models` | `models.py`, `CHUNK_STRATEGY`, `MAX_PAGES`, the new dependency pins |
| `feat: extract pdf text and chunk it inside each page` | `document_processor.py` and the package exports |
| `test: cover extraction, bad files, and chunk metadata` | `tests/test_documents.py` and the new settings cases |
| `feat: upload pdfs and preview chunks in the sidebar` | `app.py` and the upload tests |
| `docs: explain chunking and the limits of pdf text` | README, architecture, this file |

Same convention as phase 1: a type, then an imperative summary. `feat` is something you can see or call. The tests and the notes are separate commits so a failure in the UI commit is not confused with a failure in the splitter.

## Interview questions

**1. Why not embed the whole PDF as one vector?**

A single vector is an average of the whole paper. A question about one method is closest to a paper that is mostly about something else, or it is closest to a paper that mentions the method in one paragraph the average washed out. Chunking is how retrieval can point at that paragraph. The cost is that you now have many vectors, and you have to keep the metadata that says which file and which page each vector came from.

**2. What does overlap actually buy, and when is it waste?**

It buys the sentence that would otherwise be cut in half, so at least one chunk contains it whole. It is waste when the overlap is so large that adjacent chunks are duplicates. Retrieval then fills `TOP_K` with near-copies of one passage and never reaches the next page. A useful range for this character-based splitter is about 10–20 percent of the chunk size, and the overlap must be strictly smaller than the chunk or the window does not advance.

**3. Why does a chunk refuse to cross a page boundary?**

Because the page number has to be true for a citation. If the chunk held the last line of page 4 and the first line of page 5, citing "page 4" would be wrong for half of the text. The trade-off is a sentence split at the page break, with no overlap healing it. That is the smaller error for a system whose next job is to show the page.

**4. How do you deduplicate uploads, and why hash the bytes rather than the filename or the extracted text?**

The document id is SHA-256 of the raw file. The same bytes under two names are one document, and the UI skips the second. The filename is a label the user can change without changing the paper. The extracted text is worse as an identity: cleaning and hyphenation would change it, two different scans of one paper can extract the same words, and two different papers can share a paragraph. The bytes are the thing the user actually uploaded.

**5. A scanned paper uploads, the page count is right, and the chunk count is zero. What happened?**

The pages contain images, not a text layer. PyMuPDF's text extraction returns an empty string. The app warns that there is no extractable text and that OCR is not part of this phase. Treating that as a crash would be wrong. Treating the empty string as a chunk would put a blank vector into the index in phase 3.

**6. Why check the `%PDF` header and the size before calling the parser?**

The extension is chosen by the sender. The header is the format's own magic. A size check first means a multi-hundred-megabyte upload is rejected without being handed to a native parser, which is where memory and bug risk live. `MAX_PAGES` is the same idea after the file has opened and before we copy every page into Python strings. None of this removes parser risk. It bounds it.

**7. Why use LangChain's splitter for one strategy and a hand-written loop for the other?**

The recursive splitter's value is the separator ladder and the overlap-after-merge behaviour, which is fiddly. Pinning `langchain-text-splitters` gets that without installing a chat model. The fixed window is the control in the experiment: ten lines, exact overlap, no library between you and the cut. If the recursive results are no better in phase 8, you can see that, because you still have the baseline.

**8. What will this extractor get wrong on a real paper, even when the tests pass?**

Two-column reading order, table cells separated from their headers, and a scanned page. The tests use PDFs that PyMuPDF itself wrote, with a text layer and one column. They prove page numbers, rejection of bad files, and overlap. They do not prove that a typeset journal page comes out in reading order. Say that limitation before you claim the assistant "read the paper".
