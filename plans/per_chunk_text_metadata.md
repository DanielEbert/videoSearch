# Per-Chunk Text Metadata

## Goal

Each video chunk (20s window) can carry a list of free-text metadata strings that describe
contextual attributes of that segment — e.g. `"weather: rainy"`, `"driver intention: turning
left"`, `"road condition: wet"`.  The metadata is fused into both the embedding (initial
embedding recall) and the reranker (final scoring) so that text queries can match on
*described* properties even when the visual signal is ambiguous.

## Current Architecture (reference)

```
Ingest pipeline
  video.mp4
    → chunk_video() → chunk_N/frames/*.jpg
     → embedder({"video": frames, "fps": 1.0}) → [N, 2048]
     → PostgreSQL INSERT (path, original, start, end, chunk_idx, embedding)

Query pipeline
  user text
     → embedder({"text": query}) → query_vec
     → vector search (query_vec, topk=K) → candidate rows
    → reranker({"query": query, "documents": [{"video": frames}]}) → scores[K]
```

Key observation: `Qwen3VLEmbedder.format_model_input` already accepts `text`, `image`, *and*
`video` in a single call (they are concatenated into the multimodal conversation content).
Similarly `Qwen3VLReranker.format_mm_instruction` forwards `doc_text` through to
`format_mm_content`.  **No model code changes are needed.**

## Metadata Schema

For every source video `foo.mp4` an **optional** file `foo.mp4.metadata.json` lives in the
same directory:

```jsonc
{
  "chunks": {
    "0": ["weather: sunny",              "driver intention: going straight"],
    "1": ["weather: rainy",              "road condition: wet"],
    "2": ["weather: foggy",  "driver intention: cautious turning"],
    "3": ["weather: cloudy"]
    // ... one entry per chunk index
  }
}
```

- Keys are chunk indices (integers, as produced by `chunk_video`).
- Values are `List[str]` — each string becomes a separate `<text>` block in the multimodal
  conversation.
- Missing file  → all chunks stay video-only (backward compatible).
- Missing chunk key → that chunk stays video-only.

*Alternative considered*: a single top-level JSON mapping `(video_path, chunk_idx)` to
lists.  The per-video approach is simpler to author and discover.

## Proposed Changes (all in `main.py`)

### 1. New helper — `load_video_metadata(src_path: str) -> Dict[int, List[str]]`

- Construct `metadata_path = src_path + ".metadata.json"`.
- Return `{}` if the file does not exist.
- Parse JSON, extract `data["chunks"]`, convert string keys to `int`.
- Log a warning for malformed entries and continue.

### 2. `cmd_ingest` — attach metadata to chunks

After `chunk_video()` returns and before building `all_chunks` dicts, load metadata once
per source video:

```python
meta_map = load_video_metadata(src)
for chunk_path, start, end, c_idx in src_chunks:
    text_meta = meta_map.get(c_idx, [])
    all_chunks.append({
        "path": chunk_path, "original": src,
        "start": round(start, 3), "end": round(end, 3), "chunk_idx": c_idx,
        "text_metadata": text_meta,          # <-- NEW
    })
```

**Embedder input** (line ~263) — add `"text"` key so the embedder sees video + text
together:

```python
batch_inputs = [
    {
        "video": sorted(str(f) for f in Path(c["path"]).glob("*.jpg")),
        "text": c["text_metadata"] or None,   # None → video-only for chunks w/o metadata
        "fps": 1.0,
    }
    for c in batch
]
```

**Table row** (line ~271) — store the metadata so the query stage can retrieve it:

```python
payload={
    "path": meta["path"], "original": meta["original"],
    "start": meta["start"], "end": meta["end"], "chunk_idx": meta["chunk_idx"],
    "text_metadata": meta["text_metadata"],   # <-- NEW
}
```

### 3. `cmd_query` — feed metadata into reranker

When constructing reranker document inputs (line ~324), lift `"text_metadata"` from each
candidate's payload:

```python
reranker_scores = reranker.process({
    "instruction": instruction,
    "query": {"text": user_query},
    "documents": [
        {
            "video": sorted(str(f) for f in Path(c["path"]).glob("*.jpg")),
            "text": c.get("text_metadata") or None,   # <-- NEW
        }
        for c in rerank_candidates
    ],
    "fps": 1.0,
})
```

### 4. CLI — no new flags needed

Metadata is auto-discovered from `<video_path>.metadata.json` in the same directory.
No new CLI arguments are required.  A `--metadata` flag could be added later if a
centralized metadata file is preferred.

## Data Flow After Change

```
Ingest
  video.mp4 + video.mp4.metadata.json
    → chunk_video() → chunk_N/frames/*.jpg + metadata_N = ["weather: rainy", ...]
     → embedder({"video": frames, "text": metadata_N, "fps": 1.0}) → multimodal vector
     → PostgreSQL INSERT (path, original, start, end, chunk_idx, text_metadata, embedding)

Query
  user text → embedder({"text": query}) → query_vec
     → vector ANN search → top-K (fused visual+text recall)
    → reranker({
          query: {text: query},
          documents: [{video: frames, text: ["weather: rainy", ...]}, ...]
      })
    → final scores
```

## Files Touched

| File        | Changes |
|-------------|---------|
| `main.py`   | `load_video_metadata()` helper; 3 call-sites in `cmd_ingest`; 1 call-site in `cmd_query` |
| *(none)*    | No model changes — embedder & reranker already support multimodal text+video inputs |

## Design Decisions / Trade-offs

1. **Why fuse metadata into the same embedding (vs. separate embedding)?**
   Qwen3-VL's native multimodal attention can cross-attend between the visual tokens and
   the textual metadata tokens in the same forward pass, producing a richer representation
   than post-hoc fusion would.  It also keeps the pipeline simple — one vector per chunk.

2. **Why include metadata in both recall *and* rerank stages?**
   Recall-only would miss text-matchable chunks; rerank-only could waste the reranker's
   capacity budget on visually-similar-but-semantically-wrong chunks.  Using metadata in
   both stages gives best precision at negligible cost (metadata strings are short, adding
   ~10-50 tokens per chunk).

3. **Why `List[str]` instead of a single joined string?**
   The embedder places each string as a separate `<text>` block in the multimodal
   conversation.  This preserves metadata structure; a single block (e.g.
   `"weather: rainy; driver: turning"`) would work but is less clean.  If metadata strings
   are long natural-language descriptions, joining them may be preferable to keep the
   conversation compact.

4. **Backward compatibility**: chunks with no metadata file (or no entry for a given
   index) behave exactly as today — embedder receives `text=None` and `format_model_input`
   skips text blocks, producing video-only embeddings.
