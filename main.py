"""
Video search demo: 2-stage CLI over a Qdrant vector DB.

Stage 1 - `ingest`: embed videos with Qwen3-VL-Embedding and upsert into Qdrant.
Stage 2 - `query` : user query -> fast embedding recall from Qdrant -> high-precision
           reranking with Qwen3-VL-Reranker over the top-k candidates.

Run `python main.py --help` for usage. Qdrant is expected to be running; see
`docker-compose up -d qdrant` (docker-compose.yml in repo root).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
from src.models.qwen3_vl_reranker import Qwen3VLReranker

# ==========================================
# Configuration (override via CLI flags / env)
# ==========================================
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))      # REST
QDRANT_GRPC_PORT = int(os.environ.get("QDRANT_GRPC_PORT", "6334"))  # gRPC
COLLECTION_NAME = "videos"
EMBEDDING_DIM = 2048  # Qwen3-VL-Embedding-2B output dim
DEFAULT_DATASET_DIR = "dataset"
DEFAULT_TOPK_RECALL = 5
DEFAULT_TOPK_RERANK = 3
DEFAULT_QUERY_INSTRUCTION = "Retrieve videos relevant to the user's query."
EMBEDDER_PATH = os.environ.get("EMBEDDER_PATH", "./models/Qwen3-VL-Embedding-2B")
RERANKER_PATH = os.environ.get("RERANKER_PATH", "./models/Qwen3-VL-Reranker-2B")

# ------------------------------------------ video chunking + downsampling
# The embedder's MAX_LENGTH=8192 caps the input sequence; a 4K 3-min dashcam clip
# at the model's defaults (fps=1, max_frames=64) emits tens of thousands of video
# placeholder tokens and trips a HF transformers token-count mismatch. We don't
# want to touch src/ constants (AGENTS.md flags them as intentionally divergent
# and MMEB-v2-reproducibility-relevant). Instead, normalize every input to the
# same small shape: slice each clip into overlapping 20s windows (hop=15s, so
# v1=0-20, v2=15-35, v3=30-50, ...) and downsample each chunk to a fixed frame
# size. A chunk becomes one Qdrant point, so retrieval lands on a specific time
# range rather than a whole long clip.
#
# Frame size: 512x288. Width/height are multiples of IMAGE_FACTOR=32, so Qwen3-VL
# grid math is exact; per-frame token cost = (512/32) * (288/32) = 144 tokens. At
# the embedder defaults (fps=1, max_frames=64) a 20s chunk yields 20 frames =>
# ~2,880 video tokens, comfortably under the embedder's 8192 *and* the reranker's
# 10240 budget. Chunk files are written under CHUNK_DIR (outside DEFAULT_DATASET_DIR
# so list_video_files won't recursively pick them up as source videos).
CHUNK_SECONDS = 20.0
CHUNK_HOP_SECONDS = 15.0
CHUNK_WIDTH = 512
CHUNK_HEIGHT = 288
CHUNK_FPS = 5  # output fps; 20s @ 5fps = 100 frames -> model caps via max_frames anyway
CHUNK_DIR = Path("chunks")
CHUNK_VIDEOS_SUBDIR = "videos"
# chunk filename:  <stem>__<NN>.mp4   where NN is the zero-padded window index
CHUNK_EXT = ".mp4"


# ==========================================
# Helpers
# ==========================================
def get_qdrant_client(prefer_grpc: bool = True) -> QdrantClient:
    """Connect to the Qdrant instance declared in docker-compose.yml."""
    if prefer_grpc:
        return QdrantClient(host=QDRANT_HOST, port=QDRANT_GRPC_PORT, prefer_grpc=True)
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def _check_qdrant_up(client: QdrantClient) -> None:
    """Ping Qdrant; fail fast with an actionable error if it is not running."""
    try:
        client.get_collections()
    except Exception as e:  # noqa: BLE001 - any failure means Qdrant is unreachable.
        print(
            f"[error] cannot reach Qdrant at {QDRANT_HOST}:{QDRANT_PORT}"
            f"{'(grpc)' if not isinstance(e, Exception) else ''}. "
            "Start it with: docker compose up -d qdrant"
        )
        print(f"  underlying error: {e}")
        sys.exit(1)



def _has_flash_attn() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False


def _attn_impl() -> str:
    """Pick a working attention impl: flash_attention_2 if available, else eager."""
    try:
        if torch.cuda.is_available() and _has_flash_attn():
            return "flash_attention_2"
    except Exception:
        pass
    return "eager"


def load_embedder() -> Qwen3VLEmbedder:
    print(f"Loading embedder from {EMBEDDER_PATH} ...")
    return Qwen3VLEmbedder(
        model_name_or_path=EMBEDDER_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation=_attn_impl(),
    )


def load_reranker() -> Qwen3VLReranker:
    print(f"Loading reranker from {RERANKER_PATH} ...")
    return Qwen3VLReranker(
        model_name_or_path=RERANKER_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation=_attn_impl(),
    )


def list_video_files(paths: List[str]) -> List[str]:
    """Resolve a mix of files and directories into a flat list of video paths.

    Skips the chunker's output directory (CHUNK_DIR) so re-running ingest on the
    default `dataset/` tree won't recursively pick up previously-generated chunks
    as if they were sources.
    """
    video_exts = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
    chunk_root = CHUNK_DIR.resolve()
    out: List[str] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            for f in sorted(path.iterdir()):
                if f.suffix.lower() in video_exts and f.resolve() != chunk_root and chunk_root not in f.resolve().parents:
                    out.append(str(f))
        elif path.is_file():
            out.append(str(path))
        else:
            print(f"[warn] path does not exist: {p}")
    return out


def _ffprobe_duration(path: str) -> float:
    """Return media duration in seconds via ffprobe; raise on failure."""
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        text=True,
    )
    return float(out.strip())


def chunk_video(src_path: str, out_dir: Path,
                chunk_seconds: float = CHUNK_SECONDS,
                hop_seconds: float = CHUNK_HOP_SECONDS,
                width: int = CHUNK_WIDTH, height: int = CHUNK_HEIGHT,
                fps: int = CHUNK_FPS) -> List[Tuple[str, float, float, int]]:
    """Slice one video into overlapping, downsampled windows.

    Returns a list of (chunk_path, start_sec, end_sec, chunk_idx). Windows are
    [0, chunk), [hop, hop+chunk), [2*hop, 2*hop+chunk), ...; the last window is
    dropped if its end <= duration (no zero-length tail). Each chunk is encoded
    as a small H.264 MP4 (libx264, veryfast, crf 28) so its on-disk size is tiny
    and its Qwen3-VL video-token cost (~144 tokens/frame * 20 frames = 2880)
    fits both the embedder (8192) and the reranker (10240) without touching src/.

    Existing chunks for `src_path` are reused: if `out_dir/<stem>__<NN>.mp4`
    already exists it is kept, so re-running ingest doesn't re-encode. Pass
    `--rechunk` (cmd_ingest) to wipe `out_dir` first.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(src_path).stem
    duration = _ffprobe_duration(src_path)

    # Window plan: starts at 0, hop, 2*hop, ...; drop windows whose end > duration
    # would leave a tail < chunk; keep the final partial window if there's any
    # uncovered content beyond the last full window's start (overlap is fine).
    starts: List[float] = []
    t = 0.0
    while t < duration:
        starts.append(t)
        # If the next hop would push us past duration, stop: we have a final
        # partial window covering [t, duration) instead of [t, t+chunk).
        if t + hop_seconds >= duration:
            break
        t += hop_seconds
    # Edge case: duration < chunk_seconds -> single window [0, duration).
    if not starts:
        starts = [0.0]

    chunks: List[Tuple[str, float, float, int]] = []
    for idx, start in enumerate(starts):
        end = min(start + chunk_seconds, duration)
        # drop a useless tail: any window shorter than 1s yields no frames and
        # just adds noise to the chunk DB. Can happen when duration is an exact
        # hop multiple (last hop landed on t==duration) or when the final
        # partial window is sub-1s.
        if end - start < 1.0:
            continue
        chunk_path = out_dir / f"{stem}__{idx:02d}{CHUNK_EXT}"
        if not chunk_path.exists():
            # Encode the window with a fast seek (-ss before -i) and a duration
            # limit (-t). Resize to width x height, force output fps, encode
            # H.264 with a small crf, drop audio (the embedder doesn't use it).
            subprocess.check_call([
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{start:.3f}",
                "-t", f"{end - start:.3f}",
                "-i", src_path,
                "-vf", f"scale={width}:{height},fps={fps}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                "-an",
                str(chunk_path),
            ])
        chunks.append((str(chunk_path), start, end, idx))
    return chunks



# ==========================================
# Stage 1: INGEST
# ==========================================
def cmd_ingest(args: argparse.Namespace) -> int:
    print("=" * 60)
    print("STAGE 1: INGEST - embed videos and upsert into Qdrant")
    print("=" * 60)

    # Default source: the bundled dataset/ directory (only when --video was not passed).
    sources = args.videos if args.videos else [DEFAULT_DATASET_DIR]
    video_paths = list_video_files(sources)
    if not video_paths:
        print("[error] no video files found; pass --video or rely on dataset/")
        return 1
    print(f"Found {len(video_paths)} source video(s) to ingest:")
    for v in video_paths:
        print(f"  - {v}")

    # Chunk each source into overlapping 20s windows (hop=15s), downsampled to
    # CHUNK_WIDTH x CHUNK_HEIGHT @ CHUNK_FPS. Reuse existing chunks unless
    # --rechunk was passed (in which case wipe CHUNK_DIR first).
    chunks_root = CHUNK_DIR / CHUNK_VIDEOS_SUBDIR
    if args.rechunk and chunks_root.exists():
        print(f"--rechunk: removing existing chunks at {chunks_root} ...")
        shutil.rmtree(chunks_root)
    chunks_root.mkdir(parents=True, exist_ok=True)

    all_chunks: List[Dict] = []  # each item: {path, original, start, end, idx}
    for src in video_paths:
        src_chunks = chunk_video(src, chunks_root)
        print(f"  {src}: {len(src_chunks)} chunk(s)")
        for chunk_path, start, end, c_idx in src_chunks:
            all_chunks.append({
                "path": chunk_path,
                "original": src,
                "start": round(start, 3),
                "end": round(end, 3),
                "chunk_idx": c_idx,
            })
    if not all_chunks:
        print("[error] no chunks produced; check that source videos are valid.")
        return 1
    print(f"Total chunks to embed: {len(all_chunks)} "
          f"(window={CHUNK_SECONDS}s, hop={CHUNK_HOP_SECONDS}s, "
          f"scale={CHUNK_WIDTH}x{CHUNK_HEIGHT}@{CHUNK_FPS}fps)")

    # Connect to Qdrant first; fail fast before the heavy model load.
    client = get_qdrant_client(prefer_grpc=not args.no_grpc)
    _check_qdrant_up(client)

    embedder = load_embedder()

    # (Re)create the collection sized to the embedder output dimension.
    if client.collection_exists(COLLECTION_NAME):
        if args.recreate or args.rechunk:
            print(f"Recreating collection '{COLLECTION_NAME}' ...")
            client.delete_collection(COLLECTION_NAME)
        else:
            print(f"Reusing existing collection '{COLLECTION_NAME}'.")
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        print(f"Created collection '{COLLECTION_NAME}' (dim={EMBEDDING_DIM}, cosine).")

    # Embed chunks in mini-batches. The embedder's `process` runs every input in
    # the supplied list through a single forward pass, so the full 48-chunk batch
    # OOMs a 3090 with eager attention (no flash_attn installed). MMEB does the
    # same thing at the harness level (eval_embedding.py:210 / eval_reranker.py:130),
    # so this matches the established pattern. 4 chunks/batch is a safe demo
    # default (~4 x 2,880 video tokens, padded to a few K, well under the 8192
    # per-sample cap and a few GB of activation memory).
    print(f"Embedding {len(all_chunks)} chunks in batches of {args.batch_size} ...")
    chunk_embeddings_parts: List[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, len(all_chunks), args.batch_size):
            batch = all_chunks[s:s + args.batch_size]
            batch_inputs = [{"video": c["path"]} for c in batch]
            print(f"  batch {s // args.batch_size + 1}/"
                  f"{(len(all_chunks) + args.batch_size - 1) // args.batch_size}: "
                  f"chunks {s}..{s + len(batch) - 1}")
            batch_emb = embedder.process(batch_inputs)  # torch.Tensor [B, dim]
            chunk_embeddings_parts.append(batch_emb.float().cpu())
    chunk_embeddings = torch.cat(chunk_embeddings_parts, dim=0)

    # Upsert each chunk as a point: id = sequential, vector = embedding, payload
    # carries enough to reconstruct where it came from and what time range it
    # covers. Qdrant point ids must be integers or UUIDs; we use a global
    # sequential idx across all sources.
    # Upsert each chunk as a typed PointStruct. The gRPC client refuses bare
    # dicts with int ids (it wants a typed PointId message); the REST client
    # accepts either, so typed is the safe common path. Payload carries enough
    # to reconstruct where the chunk came from and what time range it covers.
    points = [
        PointStruct(
            id=pid,
            vector=vec.tolist(),
            payload={
                "path": meta["path"],           # absolute path to the chunk file
                "original": meta["original"],   # absolute path to the source video
                "start": meta["start"],          # window start in seconds
                "end": meta["end"],              # window end in seconds
                "chunk_idx": meta["chunk_idx"],  # window index within the source
            },
        )
        for pid, (meta, vec) in enumerate(zip(all_chunks, chunk_embeddings))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Upserted {len(points)} chunk point(s) into '{COLLECTION_NAME}'.")
    print("Ingest complete. Now run: python main.py query \"<your query>\"")
    return 0


# ==========================================
# Stage 2: QUERY (recall + rerank)
# ==========================================
def cmd_query(args: argparse.Namespace) -> int:
    print("=" * 60)
    print("STAGE 2: QUERY - recall from Qdrant + rerank with Qwen3-VL-Reranker")
    print("=" * 60)

    user_query = args.query
    instruction = args.instruction
    topk_recall = args.topk_recall
    topk_rerank = min(args.topk_rerank, topk_recall)

    # Connect to Qdrant first; fail fast before the heavy model load.
    client = get_qdrant_client(prefer_grpc=not args.no_grpc)
    _check_qdrant_up(client)

    # Sanity: collection must exist (run ingest first).
    if not client.collection_exists(COLLECTION_NAME):
        print(f"[error] collection '{COLLECTION_NAME}' not found. "
              "Run `python main.py ingest` first.")
        return 1

    embedder = load_embedder()

    print(f"User searched for: '{user_query}'")
    query_input = [{"text": user_query, "instruction": instruction}]
    with torch.no_grad():
        query_embedding = embedder.process(query_input)  # torch.Tensor [1, dim]
    query_vec = query_embedding.float().cpu().tolist()[0]

    # ---- Phase 1: fast recall via Qdrant cosine search ----
    # qdrant-client >=1.10 renamed `search` -> `query_points`.
    print(f"Searching Qdrant for top-{topk_recall} candidates ...")
    resp = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=topk_recall,
        with_payload=True,
    )
    hits = resp.points
    candidates = [hit.payload for hit in hits]
    candidate_scores = [hit.score for hit in hits]
    print(f"Top {topk_recall} candidates from fast recall:")
    for p, s in zip(candidates, candidate_scores):
            print(f"  - {p['original']} [{p['start']:.1f}-{p['end']:.1f}s] "
                  f"(chunk {p['chunk_idx']}, qdrant score: {s:.4f})\n"
                  f"    chunk: {p['path']}")

    if not candidates:
        print("[error] no candidates returned; collection may be empty.")
        return 1

    # ---- Phase 2: high-precision reranking ----
    # Only rerank the top topk_rerank candidates (heavier cross-attention). The
    # candidates are already short downsampled chunk files, so the reranker's own
    # built-in fps/max_frames defaults (1.0 / 64) are safe and we don't need to
    # override them per-doc (the reranker reads top-level `fps`/`max_frames` from
    # its `inputs` dict at src/models/qwen3_vl_reranker.py:404; passing per-doc
    # keys would be ignored).
    rerank_candidates = candidates[:topk_rerank]
    rerank_paths = [c["path"] for c in rerank_candidates]
    print(f"Reranking top {len(rerank_paths)} candidate(s) with Qwen3-VL-Reranker ...")
    reranker = load_reranker()

    reranker_inputs = {
        "instruction": instruction,
        "query": {"text": user_query},
        "documents": [{"video": p} for p in rerank_paths],
    }
    with torch.no_grad():
        reranker_scores = reranker.process(reranker_inputs)  # List[float]

    final_results = list(zip(rerank_candidates, reranker_scores))
    final_results.sort(key=lambda x: x[1], reverse=True)

    print("\n--- FINAL SEARCH RESULTS ---")
    for rank, (meta, score) in enumerate(final_results, 1):
            print(f"Rank {rank}: {meta['original']} "
                  f"[{meta['start']:.1f}-{meta['end']:.1f}s, chunk {meta['chunk_idx']}] "
                  f"(Relevance Score: {score:.4f})\n"
                  f"     chunk: {meta['path']}")
    return 0


# ==========================================
# Argument parsing
# ==========================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "2-stage video search demo using Qwen3-VL-Embedding + Qwen3-VL-Reranker "
            "backed by a Qdrant vector DB (see docker-compose.yml)."
        )
    )
    sub = parser.add_subparsers(dest="stage", required=True, metavar="{ingest,query}")

    # ---- stage 1: ingest ----
    p_ingest = sub.add_parser("ingest", help="Embed videos and upsert into Qdrant.")
    p_ingest.add_argument(
        "--video", "-v", action="append", dest="videos", default=None,
        help="Path to a video file OR a directory of videos. Repeatable. "
             "If omitted, defaults to ./dataset.",
    )
    p_ingest.add_argument("--recreate", action="store_true",
                           help="Drop and recreate the Qdrant collection before ingesting.")
    p_ingest.add_argument("--rechunk", action="store_true",
                           help="Wipe chunks/ before re-encoding source videos into chunks. "
                                "Also drops the Qdrant collection (since the chunk ids change).")
    p_ingest.add_argument("--batch-size", "-b", type=int, default=4,
                           help="Number of chunks to embed per forward pass. Lower this if "
                                "you OOM on the embedder (no flash_attn -> eager attention is "
                                "O(L^2) in memory). 4 is a safe demo default on a 3090.")
    p_ingest.add_argument("--no-grpc", action="store_true",
                           help="Use Qdrant REST API instead of gRPC.")
    p_ingest.set_defaults(func=cmd_ingest)

    # ---- stage 2: query ----
    p_query = sub.add_parser("query", help="Recall top-k from Qdrant, then rerank.")
    p_query.add_argument("query", help="The user's free-text search query.")
    p_query.add_argument("--instruction", "-i", default=DEFAULT_QUERY_INSTRUCTION,
                          help="Instruction prefix for the embedder/reranker.")
    p_query.add_argument("--topk-recall", "-k", type=int, default=DEFAULT_TOPK_RECALL,
                          help="Number of candidates to pull from Qdrant (fast recall).")
    p_query.add_argument("--topk-rerank", type=int, default=DEFAULT_TOPK_RERANK,
                          help="Number of recall candidates to feed the reranker "
                               "(<= topk-recall).")
    p_query.add_argument("--no-grpc", action="store_true",
                          help="Use Qdrant REST API instead of gRPC.")
    p_query.set_defaults(func=cmd_query)

    return parser


def main(argv: List[str] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
