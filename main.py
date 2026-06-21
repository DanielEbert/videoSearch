"""
Video search demo: 2-stage CLI over PostgreSQL + pgvector.

Stage 1 - `ingest`: embed videos with Qwen3-VL-Embedding and store in PostgreSQL.
Stage 2 - `query` : user query -> fast embedding recall from PostgreSQL -> high-precision
           reranking with Qwen3-VL-Reranker over the top-k candidates.

Run `python main.py --help` for usage. PostgreSQL is expected to be running; see
`docker compose up -d postgres` (docker-compose.yml in repo root).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import psycopg2
import psycopg2.extras
import torch
from pgvector.psycopg2 import register_vector

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
from src.models.qwen3_vl_reranker import Qwen3VLReranker

# ==========================================
# Configuration
# ==========================================
PG_HOST = os.environ.get("PG_HOST", "localhost")
PG_PORT = int(os.environ.get("PG_PORT", "5432"))
PG_USER = os.environ.get("PG_USER", "videodb")
PG_PASSWORD = os.environ.get("PG_PASSWORD", "videodb")
PG_DATABASE = os.environ.get("PG_DATABASE", "videosearch")
TABLE_NAME = "videos"
EMBEDDING_DIM = 2048
DEFAULT_DATASET_DIR = "dataset"
DEFAULT_TOPK_RECALL = 5
DEFAULT_TOPK_RERANK = 3
DEFAULT_QUERY_INSTRUCTION = "Retrieve videos relevant to the user's query."
EMBEDDER_PATH = os.environ.get("EMBEDDER_PATH", "./models/Qwen3-VL-Embedding-2B")
RERANKER_PATH = os.environ.get("RERANKER_PATH", "./models/Qwen3-VL-Reranker-2B")

# 20s overlapping windows (hop=15s), downsampled to 512x288 (multiples of IMAGE_FACTOR=32).
# At 1 fps a chunk yields ~20 frames → ~2,880 tokens, comfortably under token limits.
CHUNK_SECONDS = 20.0
CHUNK_HOP_SECONDS = 15.0
CHUNK_WIDTH = 512
CHUNK_HEIGHT = 288
CHUNK_DIR = Path("chunks")
CHUNK_VIDEOS_SUBDIR = "videos"

def get_pg_connection():
    """Connect to the PostgreSQL instance declared in docker-compose.yml."""
    conn = psycopg2.connect(
        host=PG_HOST, port=PG_PORT,
        user=PG_USER, password=PG_PASSWORD,
        dbname=PG_DATABASE,
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def _check_pg_up(conn) -> None:
    """Ping PostgreSQL; fail fast with an actionable error if it is not running."""
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
    except Exception as e:
        print(
            f"[error] cannot reach PostgreSQL at {PG_HOST}:{PG_PORT}. "
            "Start it with: docker compose up -d postgres"
        )
        print(f"  underlying error: {e}")
        sys.exit(1)



def _attn_impl() -> str:
    try:
        if torch.cuda.is_available():
            import flash_attn  # noqa: F401
            return "flash_attention_2"
    except Exception:
        pass
    return "eager"


def load_embedder() -> Qwen3VLEmbedder:
    print(f"Loading embedder from {EMBEDDER_PATH} ...")
    return Qwen3VLEmbedder(
        model_name_or_path=EMBEDDER_PATH,
        dtype=torch.bfloat16,
        attn_implementation=_attn_impl(),
    )


def load_reranker() -> Qwen3VLReranker:
    print(f"Loading reranker from {RERANKER_PATH} ...")
    return Qwen3VLReranker(
        model_name_or_path=RERANKER_PATH,
        dtype=torch.bfloat16,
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


def chunk_video(
    src_path: str,
    out_dir: Path,
    chunk_seconds: float = CHUNK_SECONDS,
    hop_seconds: float = CHUNK_HOP_SECONDS,
    width: int = CHUNK_WIDTH,
    height: int = CHUNK_HEIGHT,
    max_frames: int = 64,
) -> List[Tuple[str, float, float, int]]:
    """GPU single-pass: NVDEC decodes I-frames only (~1 fps), split into overlapping windows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(src_path).stem
    duration = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", src_path], text=True).strip())
    # window plan
    starts: List[float] = []
    t = 0.0
    while t < duration:
        starts.append(t)
        if t + hop_seconds >= duration:
            break
        t += hop_seconds
    if not starts:
        starts = [0.0]
    # check which chunks already exist
    needed = []
    for idx, start in enumerate(starts):
        end = min(start + chunk_seconds, duration)
        if end - start < 1.0:
            continue
        if not (out_dir / f"{stem}__{idx:02d}_frames").exists():
            needed.append((idx, start, end, out_dir / f"{stem}__{idx:02d}_frames"))
    chunks: List[Tuple[str, float, float, int]] = []
    if not needed:
        for idx, start in enumerate(starts):
            end = min(start + chunk_seconds, duration)
            if end - start >= 1.0:
                chunks.append((str(out_dir / f"{stem}__{idx:02d}_frames"), start, end, idx))
        return chunks
    # single GPU decode pass: h264_cuvid -resize -discard nokey
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "cuda",
         "-c:v", "h264_cuvid", "-resize", f"{width}x{height}",
         "-discard", "nokey", "-vsync", "0", "-i", src_path,
         "-c:v", "mjpeg", "-q:v", "5", "-an", "-f", "image2pipe", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    data = proc.stdout.read()
    proc.wait()
    # split JPEGs on SOI marker
    jpegs: List[bytes] = []
    soi, pos = b"\xff\xd8", 0
    while True:
        start = data.find(soi, pos)
        if start < 0:
            break
        end = data.find(soi, start + 2)
        if end < 0:
            end = len(data)
        if len(data[start:end]) > 200:
            jpegs.append(data[start:end])
        pos = end
    total_frames = len(jpegs)
    # split frames into chunk directories
    for idx, start, end, chunk_dir in needed:
        first_frame = int(start)  # 1 fps -> 1 frame per second
        last_frame = min(int(end), total_frames)
        num_frames = min(last_frame - first_frame, max_frames)
        if num_frames <= 0:
            continue
        step = max(1, (last_frame - first_frame) // num_frames)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        for fi, frame_idx in enumerate(range(first_frame, last_frame, step)):
            if frame_idx >= total_frames or fi >= num_frames:
                break
            (chunk_dir / f"{fi:03d}.jpg").write_bytes(jpegs[frame_idx])
        chunks.append((str(chunk_dir), start, end, idx))
    return chunks



def cmd_ingest(args: argparse.Namespace) -> int:
    print("=" * 60)
    print("STAGE 1: INGEST - embed videos and store in PostgreSQL")
    print("=" * 60)
    sources = args.videos if args.videos else [DEFAULT_DATASET_DIR]
    video_paths = list_video_files(sources)
    if not video_paths:
        print("[error] no video files found; pass --video or rely on dataset/")
        return 1
    print(f"Found {len(video_paths)} source video(s) to ingest:")
    for v in video_paths:
        print(f"  - {v}")

    chunks_root = CHUNK_DIR / CHUNK_VIDEOS_SUBDIR
    if args.rechunk and chunks_root.exists():
        print(f"--rechunk: removing existing chunks at {chunks_root} ...")
        shutil.rmtree(chunks_root)
    chunks_root.mkdir(parents=True, exist_ok=True)

    all_chunks: List[Dict] = []
    for src in video_paths:
        src_chunks = chunk_video(src, chunks_root)
        print(f"  {Path(src).name}: {len(src_chunks)} chunk(s)")
        for chunk_path, start, end, c_idx in src_chunks:
            all_chunks.append({
                "path": chunk_path, "original": src,
                "start": round(start, 3), "end": round(end, 3), "chunk_idx": c_idx,
            })
    if not all_chunks:
        print("[error] no chunks produced; check that source videos are valid.")
        return 1
    print(f"Total chunks to embed: {len(all_chunks)} "
          f"(window={CHUNK_SECONDS}s, hop={CHUNK_HOP_SECONDS}s, "
          f"size={CHUNK_WIDTH}x{CHUNK_HEIGHT})")

    conn = get_pg_connection()
    _check_pg_up(conn)

    embedder = load_embedder()

    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (TABLE_NAME,))
        table_exists = cur.fetchone()[0] is not None
        if table_exists:
            if args.recreate or args.rechunk:
                print(f"Recreating table '{TABLE_NAME}' ...")
                cur.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
                table_exists = False
            else:
                print(f"Reusing existing table '{TABLE_NAME}'.")
        if not table_exists:
            cur.execute(f"""
                CREATE TABLE {TABLE_NAME} (
                    id SERIAL PRIMARY KEY,
                    embedding vector({EMBEDDING_DIM}),
                    path TEXT NOT NULL,
                    original TEXT NOT NULL,
                    start REAL NOT NULL,
                    "end" REAL NOT NULL,
                    chunk_idx INTEGER NOT NULL
                )
            """)
            print(f"Created table '{TABLE_NAME}' (dim={EMBEDDING_DIM}, cosine).")

    print(f"Embedding {len(all_chunks)} chunks in batches of {args.batch_size} ...")
    chunk_embeddings_parts: List[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, len(all_chunks), args.batch_size):
            batch = all_chunks[s:s + args.batch_size]
            batch_inputs = [{"video": sorted(str(f) for f in Path(c["path"]).glob("*.jpg")), "fps": 1.0} for c in batch]
            print(f"  batch {s // args.batch_size + 1}/"
                  f"{(len(all_chunks) + args.batch_size - 1) // args.batch_size}")
            batch_emb = embedder.process(batch_inputs)
            chunk_embeddings_parts.append(batch_emb.float().cpu())
    chunk_embeddings = torch.cat(chunk_embeddings_parts, dim=0)

    with conn.cursor() as cur:
        psycopg2.extras.execute_values(cur,
            f'INSERT INTO {TABLE_NAME} (embedding, path, original, start, "end", chunk_idx) VALUES %s',
            [(vec.tolist(), meta["path"], meta["original"], meta["start"], meta["end"], meta["chunk_idx"])
             for meta, vec in zip(all_chunks, chunk_embeddings)],
            template="(%s::vector, %s, %s, %s, %s, %s)",
        )
        num = len(all_chunks)
        print(f"Inserted {num} chunk row(s) into '{TABLE_NAME}'.")
        if num > 0 and EMBEDDING_DIM <= 2000:
            lists = max(1, min(int(num ** 0.5), 100))
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {TABLE_NAME}_embedding_idx
                ON {TABLE_NAME} USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = {lists})
            """)
            print(f"Created IVFFlat index on '{TABLE_NAME}' (lists={lists}).")
    conn.close()
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    print("=" * 60)
    print("STAGE 2: QUERY - recall from PostgreSQL + rerank with Qwen3-VL-Reranker")
    print("=" * 60)
    user_query, instruction = args.query, args.instruction
    topk_recall, topk_rerank = args.topk_recall, min(args.topk_rerank, args.topk_recall)

    conn = get_pg_connection()
    _check_pg_up(conn)
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (TABLE_NAME,))
        if cur.fetchone()[0] is None:
            print(f"[error] table '{TABLE_NAME}' not found. Run `python main.py ingest` first.")
            return 1

    embedder = load_embedder()
    print(f"User searched for: '{user_query}'")
    query_input = [{"text": user_query, "instruction": instruction}]
    with torch.no_grad():
        query_embedding = embedder.process(query_input)
    query_vec = query_embedding.float().cpu().tolist()[0]

    print(f"Searching PostgreSQL for top-{topk_recall} candidates ...")
    with conn.cursor() as cur:
        cur.execute(
            f'SELECT path, original, start, "end", chunk_idx, '
            f'1 - (embedding <=> %s::vector) AS score '
            f'FROM {TABLE_NAME} '
            f'ORDER BY embedding <=> %s::vector '
            f'LIMIT %s',
            (query_vec, query_vec, topk_recall),
        )
        rows = cur.fetchall()
    candidates = [
        {"path": r[0], "original": r[1], "start": r[2], "end": r[3], "chunk_idx": r[4], "score": r[5]}
        for r in rows
    ]
    print(f"Top {topk_recall} candidates:")
    for c in candidates:
        print(f"  - {c['original']} [{c['start']:.1f}-{c['end']:.1f}s] "
              f"(chunk {c['chunk_idx']}, score: {c['score']:.4f})\n    chunk: {c['path']}")
    if not candidates:
        print("[error] no candidates returned.")
        return 1

    rerank_candidates = candidates[:topk_rerank]
    rerank_paths = [c["path"] for c in rerank_candidates]
    print(f"Reranking top {len(rerank_paths)} candidate(s) ...")
    reranker = load_reranker()
    with torch.no_grad():
        reranker_scores = reranker.process({
            "instruction": instruction,
            "query": {"text": user_query},
            "documents": [{"video": sorted(str(f) for f in Path(p).glob("*.jpg"))} for p in rerank_paths],
            "fps": 1.0,
        })

    final_results = sorted(zip(rerank_candidates, reranker_scores), key=lambda x: x[1], reverse=True)
    print("\n--- FINAL SEARCH RESULTS ---")
    for rank, (meta, score) in enumerate(final_results, 1):
        print(f"Rank {rank}: {meta['original']} "
              f"[{meta['start']:.1f}-{meta['end']:.1f}s, chunk {meta['chunk_idx']}] "
              f"(Score: {score:.4f})\n     chunk: {meta['path']}")
    conn.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="2-stage video search: embed + upsert, query + rerank.")
    sub = p.add_subparsers(dest="stage", required=True, metavar="{ingest,query}")
    pi = sub.add_parser("ingest", help="Embed videos and store in PostgreSQL.")
    pi.add_argument("--video", "-v", action="append", dest="videos", default=None,
                    help="Video file or directory. Repeatable. Default: ./dataset.")
    pi.add_argument("--recreate", action="store_true",
                    help="Drop and recreate the table before ingesting.")
    pi.add_argument("--rechunk", action="store_true",
                    help="Wipe and recreate chunk frame directories.")
    pi.add_argument("--batch-size", "-b", type=int, default=4,
                    help="Chunks per embedding forward pass (default: 4).")
    pi.set_defaults(func=cmd_ingest)
    pq = sub.add_parser("query", help="Recall top-k from PostgreSQL, then rerank.")
    pq.add_argument("query", help="Free-text search query.")
    pq.add_argument("--instruction", "-i", default=DEFAULT_QUERY_INSTRUCTION)
    pq.add_argument("--topk-recall", "-k", type=int, default=DEFAULT_TOPK_RECALL)
    pq.add_argument("--topk-rerank", type=int, default=DEFAULT_TOPK_RERANK)
    pq.set_defaults(func=cmd_query)
    return p


def main(argv: List[str] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
