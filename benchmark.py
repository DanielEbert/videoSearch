"""
Benchmark ingestion and query throughput using pyinstrument.

Reports:
  - seconds of video ingested per minute (wall-clock)
  - queries per minute (wall-clock)
  - per-stage pyinstrument profiles saved as HTML reports.

Usage:
  # Full benchmark (ingest + query) on all videos under dataset/
  python benchmark.py

  # Ingest only, single video
  python benchmark.py --stage ingest --video dataset/dashcam/241220_125301_002_FH.MP4

  # Query only (requires prior ingest), 20 queries
  python benchmark.py --stage query --num-queries 20

  # Custom batch size, output dir
  python benchmark.py --batch-size 8 --output-dir benchmark_reports
"""

import argparse
import math
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from pyinstrument import Profiler
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from main import (
    CHUNK_DIR,
    CHUNK_FPS,
    CHUNK_HEIGHT,
    CHUNK_HOP_SECONDS,
    CHUNK_SECONDS,
    CHUNK_VIDEOS_SUBDIR,
    CHUNK_WIDTH,
    COLLECTION_NAME,
    DEFAULT_QUERY_INSTRUCTION,
    EMBEDDING_DIM,
    EMBEDDER_PATH,
    RERANKER_PATH,
    _attn_impl,
    _check_qdrant_up,
    chunk_video,
    get_qdrant_client,
    list_video_files,
    load_embedder,
    load_reranker,
)

# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------


@contextmanager
def timer_block(label: str):
    """Wall-clock timer for a block of code."""
    t0 = time.perf_counter()
    yield
    elapsed = time.perf_counter() - t0
    print(f"[timer] {label}: {elapsed:.2f}s")


def format_throughput(units_per_min: float, unit_name: str) -> str:
    if units_per_min < 0.01:
        sec_per_unit = 60 / units_per_min if units_per_min > 0 else float("inf")
        return f"{sec_per_unit:.1f}s per {unit_name}"
    elif units_per_min < 1:
        return f"{units_per_min:.2f} {unit_name}/min"
    elif units_per_min < 60:
        return f"{units_per_min:.1f} {unit_name}/min"
    else:
        return f"{units_per_min / 60:.1f} {unit_name}/s"


def save_profile(profiler: Profiler, path: str) -> None:
    html = profiler.output_html()
    Path(path).write_text(html, encoding="utf-8")
    file_size_kb = len(html.encode("utf-8")) / 1024
    print(f"[profile] saved {path} ({file_size_kb:.0f} KB)")


# ---------------------------------------------------------------------------
# Ingest benchmark
# ---------------------------------------------------------------------------


def bench_ingest(
    video_paths: List[str],
    batch_size: int = 4,
    output_dir: str = "benchmark_reports",
    prefer_grpc: bool = True,
):
    """Profile and time the full ingestion pipeline.

    Returns (total_video_seconds, elapsed_seconds, profile_path).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. Chunking (outside profile, single-threaded ffmpeg) ----
    chunks_root = CHUNK_DIR / CHUNK_VIDEOS_SUBDIR
    if chunks_root.exists():
        print(f"[bench] removing existing chunks at {chunks_root} ...")
        shutil.rmtree(chunks_root)
    chunks_root.mkdir(parents=True, exist_ok=True)

    total_video_seconds = 0.0
    all_chunks: List[Dict] = []
    with timer_block("chunking videos"):
        for src in video_paths:
            src_chunks = chunk_video(
                src,
                chunks_root,
                chunk_seconds=CHUNK_SECONDS,
                hop_seconds=CHUNK_HOP_SECONDS,
                width=CHUNK_WIDTH,
                height=CHUNK_HEIGHT,
                fps=CHUNK_FPS,
            )
            # Each chunk covers up to CHUNK_SECONDS of the source video
            for chunk_path, start, end, c_idx in src_chunks:
                total_video_seconds += end - start
                all_chunks.append(
                    {
                        "path": chunk_path,
                        "original": src,
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "chunk_idx": c_idx,
                    }
                )
            print(f"  {Path(src).name}: {len(src_chunks)} chunk(s)")
    print(f"Total video seconds to ingest: {total_video_seconds:.1f}s "
          f"({len(all_chunks)} chunks)")

    if not all_chunks:
        print("[error] no chunks produced; cannot benchmark ingestion.")
        return 0.0, 0.0, ""

    # ---- 2. Load embedder (one-time cost, outside profile) ----
    embedder = load_embedder()

    # ---- 3. Qdrant setup (outside profile) ----
    client = get_qdrant_client(prefer_grpc=prefer_grpc)
    _check_qdrant_up(client)

    bench_collection = f"{COLLECTION_NAME}_bench"
    if client.collection_exists(bench_collection):
        client.delete_collection(bench_collection)
    client.create_collection(
        collection_name=bench_collection,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )

    # ---- 4. Profile: embed + upsert ----
    print(f"\nEmbedding {len(all_chunks)} chunks in batches of {batch_size} ...")
    profiler = Profiler()
    t0 = time.perf_counter()
    profiler.start()

    chunk_embeddings_parts: List[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, len(all_chunks), batch_size):
            batch = all_chunks[s : s + batch_size]
            batch_inputs = [{"video": c["path"]} for c in batch]
            batch_emb = embedder.process(batch_inputs)
            chunk_embeddings_parts.append(batch_emb.float().cpu())
    chunk_embeddings = torch.cat(chunk_embeddings_parts, dim=0)

    points = [
        PointStruct(
            id=pid,
            vector=vec.tolist(),
            payload={
                "path": meta["path"],
                "original": meta["original"],
                "start": meta["start"],
                "end": meta["end"],
                "chunk_idx": meta["chunk_idx"],
            },
        )
        for pid, (meta, vec) in enumerate(zip(all_chunks, chunk_embeddings))
    ]
    client.upsert(collection_name=bench_collection, points=points)

    profiler.stop()
    ingest_elapsed = time.perf_counter() - t0

    profile_path = str(out / "ingest_profile.html")
    save_profile(profiler, profile_path)

    # Clean up benchmark collection
    client.delete_collection(bench_collection)

    return total_video_seconds, ingest_elapsed, profile_path


# ---------------------------------------------------------------------------
# Query benchmark
# ---------------------------------------------------------------------------


def bench_query(
    num_queries: int = 10,
    topk_recall: int = 8,
    topk_rerank: int = 5,
    instruction: str = DEFAULT_QUERY_INSTRUCTION,
    output_dir: str = "benchmark_reports",
    prefer_grpc: bool = True,
):
    """Profile and time the full query pipeline for ``num_queries`` iterations.

    Returns (num_queries, elapsed_seconds, profile_path).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Sample queries (from the README example session + a few more)
    queries = [
        "driving through a UK roundabout",
        "car stopped at a red traffic light in rain",
        "vehicle changing lanes on a highway",
        "pedestrian crossing the street",
        "parking a car in a tight space",
        "night driving with headlights on",
        "traffic jam on a motorway",
        "overtaking a slow vehicle",
        "driving past a speed camera",
        "turning right at an intersection",
        "reversing into a parking bay",
        "driving through road construction",
        "approaching a zebra crossing",
        "merging onto a dual carriageway",
        "driving past a petrol station",
        "stopping at a give way sign",
        "driving in heavy fog",
        "exiting a roundabout at the third exit",
        "waiting at temporary traffic lights",
        "driving under a railway bridge",
    ]
    queries = queries[:num_queries]

    # ---- 1. Load models (one-time cost, outside profile) ----
    embedder = load_embedder()
    reranker = load_reranker()

    # ---- 2. Qdrant setup ----
    client = get_qdrant_client(prefer_grpc=prefer_grpc)
    _check_qdrant_up(client)

    if not client.collection_exists(COLLECTION_NAME):
        print(
            f"[error] collection '{COLLECTION_NAME}' not found. "
            "Run `python main.py ingest` first (or use --stage ingest)."
        )
        return 0, 0.0, ""

    # ---- 3. Profile: N query cycles ----
    print(f"\nRunning {num_queries} full query cycles ...")
    profiler = Profiler()
    t0 = time.perf_counter()
    profiler.start()

    for i, user_query in enumerate(queries):
        query_input = [{"text": user_query, "instruction": instruction}]
        with torch.no_grad():
            query_embedding = embedder.process(query_input)
        query_vec = query_embedding.float().cpu().tolist()[0]

        resp = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            limit=topk_recall,
            with_payload=True,
        )
        hits = resp.points
        candidates = [h.payload for h in hits][:topk_rerank]

        if candidates:
            reranker_inputs = {
                "instruction": instruction,
                "query": {"text": user_query},
                "documents": [{"video": c["path"]} for c in candidates],
            }
            with torch.no_grad():
                reranker.process(reranker_inputs)

        if (i + 1) % 5 == 0:
            print(f"  query {i + 1}/{num_queries} ...")

    profiler.stop()
    query_elapsed = time.perf_counter() - t0

    profile_path = str(out / "query_profile.html")
    save_profile(profiler, profile_path)

    return len(queries), query_elapsed, profile_path


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark video ingestion & query throughput with pyinstrument.",
    )
    p.add_argument(
        "--stage",
        choices=["ingest", "query", "both"],
        default="both",
        help="Which stage(s) to benchmark (default: both).",
    )
    p.add_argument(
        "--video",
        "-v",
        action="append",
        dest="videos",
        default=None,
        help="Video file or directory. Repeatable. "
        "If omitted, falls back to dataset/ then dataset/dashcam/ (for ingest stage).",
    )
    p.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=4,
        help="Embedding batch size (default: 4).",
    )
    p.add_argument(
        "--num-queries",
        type=int,
        default=10,
        help="Number of queries to run for the query benchmark (default: 10).",
    )
    p.add_argument(
        "--topk-recall",
        type=int,
        default=8,
        help="Candidates to pull from Qdrant per query (default: 8).",
    )
    p.add_argument(
        "--topk-rerank",
        type=int,
        default=5,
        help="Candidates to feed the reranker (default: 5).",
    )
    p.add_argument(
        "--output-dir",
        default="benchmark_reports",
        help="Directory for pyinstrument HTML profiles (default: benchmark_reports).",
    )
    p.add_argument(
        "--no-grpc",
        action="store_true",
        help="Use Qdrant REST API instead of gRPC.",
    )
    p.add_argument(
        "--models-dir",
        default=None,
        help="Override EMBEDDER_PATH and RERANKER_PATH to <models-dir>/Qwen3-VL-{Embedding,Reranker}-2B.",
    )
    return p


def main(argv: List[str] = None) -> int:
    global EMBEDDER_PATH, RERANKER_PATH  # noqa: PLW0603

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.models_dir:
        base = Path(args.models_dir)
        EMBEDDER_PATH = str(base / "Qwen3-VL-Embedding-2B")
        RERANKER_PATH = str(base / "Qwen3-VL-Reranker-2B")

    prefer_grpc = not args.no_grpc
    stage = args.stage
    do_ingest = stage in ("ingest", "both")
    do_query = stage in ("query", "both")

    # ---- Ingest benchmark ----
    ingest_throughput = None
    if do_ingest:
        sources = args.videos if args.videos else ["dataset"]
        video_paths = list_video_files(sources)
        if not video_paths:
            # Try dataset/dashcam/ (README default); list_video_files is flat, non-recursive.
            sources = ["dataset/dashcam"]
            video_paths = list_video_files(sources)
        if not video_paths:
            print("[error] no video files found; pass --video or place .mp4/.mkv/.mov/.avi/.webm "
                  "files under dataset/ or dataset/dashcam/.")
            return 1
        print("=" * 60)
        print("BENCHMARK: INGESTION")
        print(f"Sources: {len(video_paths)} video(s)")
        print(f"Batch size: {args.batch_size}")
        print("=" * 60)

        total_sec, elapsed_s, profile_path = bench_ingest(
            video_paths=video_paths,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            prefer_grpc=prefer_grpc,
        )
        if total_sec > 0 and elapsed_s > 0:
            sec_per_min = total_sec / (elapsed_s / 60)
            ingest_throughput = sec_per_min
            print("\n--- INGESTION RESULTS ---")
            print(f"  Video duration ingested : {total_sec:.1f}s "
                  f"({total_sec / 60:.1f} min of content)")
            print(f"  Wall-clock elapsed      : {elapsed_s:.1f}s "
                  f"({elapsed_s / 60:.2f} min)")
            print(f"  Throughput             : "
                  f"{format_throughput(sec_per_min, 'video-seconds')}")
            print(f"  Pyinstrument profile   : {profile_path}")

    # ---- Query benchmark ----
    if do_query:
        print("\n" + "=" * 60)
        print("BENCHMARK: QUERY")
        print(f"Queries to run: {args.num_queries}")
        print(f"Top-k recall : {args.topk_recall}")
        print(f"Top-k rerank : {args.topk_rerank}")
        print("=" * 60)

        n_queries, elapsed_s, profile_path = bench_query(
            num_queries=args.num_queries,
            topk_recall=args.topk_recall,
            topk_rerank=args.topk_rerank,
            output_dir=args.output_dir,
            prefer_grpc=prefer_grpc,
        )
        if n_queries > 0 and elapsed_s > 0:
            qpm = n_queries / (elapsed_s / 60)
            print("\n--- QUERY RESULTS ---")
            print(f"  Queries executed   : {n_queries}")
            print(f"  Wall-clock elapsed : {elapsed_s:.1f}s "
                  f"({elapsed_s / 60:.2f} min)")
            print(f"  Throughput         : {format_throughput(qpm, 'queries')}")
            print(f"  Avg latency/query  : {elapsed_s / n_queries:.2f}s")
            print(f"  Pyinstrument profile: {profile_path}")

    # ---- Summary ----
    if do_ingest and do_query and ingest_throughput is not None:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"  Ingestion : {format_throughput(ingest_throughput, 'video-seconds ingested')}")
        # Re-read the last query throughput from the variable — it's local, so we
        # report ingest only here. Query was already printed above.

    return 0


if __name__ == "__main__":
    sys.exit(main())
