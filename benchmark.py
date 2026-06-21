"""Benchmark ingestion and query throughput using pyinstrument.

Usage:
  python benchmark.py                                    # full benchmark (ingest + query)
  python benchmark.py --stage ingest --video <path>       # ingest only
  python benchmark.py --stage query --num-queries 20      # query only (requires prior ingest)
"""
import argparse
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from pyinstrument import Profiler
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from main import (
    CHUNK_DIR, CHUNK_HEIGHT, CHUNK_HOP_SECONDS, CHUNK_SECONDS,
    CHUNK_VIDEOS_SUBDIR, CHUNK_WIDTH, COLLECTION_NAME,
    DEFAULT_QUERY_INSTRUCTION, EMBEDDING_DIM,
    EMBEDDER_PATH, RERANKER_PATH,
    _attn_impl, _check_qdrant_up, chunk_video,
    get_qdrant_client, list_video_files, load_embedder, load_reranker,
)

class GPUMonitor:
    """Samples GPU utilisation + VRAM via nvidia-smi in a daemon thread."""

    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self._stop = threading.Event()
        self.samples: List[Tuple[float, int, int, int]] = []
        self.peak_gpu_util = 0
        self.peak_mem_used = 0

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi",
                     "--query-gpu=utilization.gpu,utilization.memory,memory.used",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=2).strip()
                parts = out.split(", ")
                gpu_util, mem_util, mem_used = int(parts[0]), int(parts[1]), int(parts[2])
                ts = time.perf_counter()
                self.samples.append((ts, gpu_util, mem_util, mem_used))
                if gpu_util > self.peak_gpu_util:
                    self.peak_gpu_util = gpu_util
                if mem_used > self.peak_mem_used:
                    self.peak_mem_used = mem_used
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._stop.clear()
        t = threading.Thread(target=self._poll, daemon=True)
        t.start()
        self._thread = t

    def stop(self) -> str:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        return self.summary()

    def summary(self) -> str:
        if not self.samples:
            return "GPU: no samples"
        avg_util = sum(s[1] for s in self.samples) / len(self.samples)
        avg_mem_util = sum(s[2] for s in self.samples) / len(self.samples)
        return (f"GPU: avg_util={avg_util:.0f}% peak_util={self.peak_gpu_util}% "
                f"avg_mem_util={avg_mem_util:.0f}% peak_mem={self.peak_mem_used}MB/24576MB "
                f"(samples={len(self.samples)})")

    @contextmanager
    def region(self, label: str):
        region_start = len(self.samples)
        yield
        region_samples = self.samples[region_start:]
        if region_samples:
            avg_util = sum(s[1] for s in region_samples) / len(region_samples)
            peak_util = max(s[1] for s in region_samples)
            peak_mem = max(s[3] for s in region_samples)
            print(f"[gpu] {label}: avg_util={avg_util:.0f}% peak_util={peak_util}% "
                  f"peak_mem={peak_mem}MB ({len(region_samples)} samples)")
        else:
            print(f"[gpu] {label}: no samples")


@contextmanager
def timer_block(label: str):
    t0 = time.perf_counter()
    yield
    print(f"[timer] {label}: {time.perf_counter() - t0:.2f}s")


def _save_profile(profiler: Profiler, path: str) -> None:
    html = profiler.output_html()
    Path(path).write_text(html, encoding="utf-8")
    print(f"[profile] saved {path} ({len(html.encode('utf-8')) / 1024:.0f} KB)")


def _fmt_tput(units_per_min: float, unit_name: str) -> str:
    if units_per_min < 0.01:
        return f"{60 / units_per_min:.1f}s per {unit_name}" if units_per_min > 0 else f"inf per {unit_name}"
    if units_per_min < 1:
        return f"{units_per_min:.2f} {unit_name}/min"
    if units_per_min < 60:
        return f"{units_per_min:.1f} {unit_name}/min"
    return f"{units_per_min / 60:.1f} {unit_name}/s"


# ---------------------------------------------------------------------------
# Ingest benchmark
# ---------------------------------------------------------------------------


def bench_ingest(
    video_paths: List[str],
    batch_size: int = 4,
    output_dir: str = "benchmark_reports",
    prefer_grpc: bool = True,
):
    """Profile and time the full ingestion pipeline."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    chunks_root = CHUNK_DIR / CHUNK_VIDEOS_SUBDIR
    if chunks_root.exists():
        print(f"[bench] removing existing chunks at {chunks_root} ...")
        shutil.rmtree(chunks_root)
    chunks_root.mkdir(parents=True, exist_ok=True)

    embedder = load_embedder()

    client = get_qdrant_client(prefer_grpc=prefer_grpc)
    _check_qdrant_up(client)
    bench_collection = f"{COLLECTION_NAME}_bench"
    if client.collection_exists(bench_collection):
        client.delete_collection(bench_collection)
    client.create_collection(
        collection_name=bench_collection,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE))

    gpu_mon = GPUMonitor(interval=0.1)
    gpu_mon.start()

    print(f"\nChunking + embedding {len(video_paths)} video(s) ...")
    profiler = Profiler()
    t0 = time.perf_counter()
    profiler.start()

    total_video_seconds = 0.0
    all_chunks: List[Dict] = []
    with timer_block("chunking videos"):
        for src in video_paths:
            src_chunks = chunk_video(src, chunks_root,
                                     chunk_seconds=CHUNK_SECONDS,
                                     hop_seconds=CHUNK_HOP_SECONDS,
                                     width=CHUNK_WIDTH, height=CHUNK_HEIGHT)
            for chunk_path, start, end, c_idx in src_chunks:
                total_video_seconds += end - start
                all_chunks.append({
                    "path": chunk_path, "original": src,
                    "start": round(start, 3), "end": round(end, 3), "chunk_idx": c_idx,
                })
            print(f"  {Path(src).name}: {len(src_chunks)} chunk(s)")
    print(f"Total video seconds to ingest: {total_video_seconds:.1f}s "
          f"({len(all_chunks)} chunks)")

    if not all_chunks:
        print("[error] no chunks produced; cannot benchmark ingestion.")
        profiler.stop(); gpu_mon.stop()
        return 0.0, 0.0, ""

    print(f"\nEmbedding {len(all_chunks)} chunks in batches of {batch_size} ...")
    t_embed_total, t_transfer_total = 0.0, 0.0
    num_batches = (len(all_chunks) + batch_size - 1) // batch_size
    chunk_embeddings_parts: List[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, len(all_chunks), batch_size):
            batch = all_chunks[s:s + batch_size]
            batch_inputs = [{"video": sorted(str(f) for f in Path(c["path"]).glob("*.jpg"))} for c in batch]
            with gpu_mon.region(f"ingest embed batch {s // batch_size + 1}/{num_batches}"):
                t_e = time.perf_counter()
                batch_emb = embedder.process(batch_inputs)
                t_embed_total += time.perf_counter() - t_e
            t_t = time.perf_counter()
            chunk_embeddings_parts.append(batch_emb.float().cpu())
            t_transfer_total += time.perf_counter() - t_t

    with gpu_mon.region("ingest cat + build points + upsert"):
        chunk_embeddings = torch.cat(chunk_embeddings_parts, dim=0)
        points = [
            PointStruct(id=pid, vector=vec.tolist(), payload={
                "path": meta["path"], "original": meta["original"],
                "start": meta["start"], "end": meta["end"], "chunk_idx": meta["chunk_idx"],
            })
            for pid, (meta, vec) in enumerate(zip(all_chunks, chunk_embeddings))
        ]
        client.upsert(collection_name=bench_collection, points=points)

    profiler.stop()
    ingest_elapsed = time.perf_counter() - t0
    gpu_summary = gpu_mon.stop()
    _save_profile(profiler, str(out / "ingest_profile.html"))
    client.delete_collection(bench_collection)

    print(f"\n[ingest breakdown] embed={t_embed_total:.2f}s "
          f"transfer={t_transfer_total:.2f}s "
          f"other={ingest_elapsed - t_embed_total - t_transfer_total:.2f}s")
    print(gpu_summary)
    return total_video_seconds, ingest_elapsed, str(out / "ingest_profile.html")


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
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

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
    ][:num_queries]

    embedder = load_embedder()
    reranker = load_reranker()
    client = get_qdrant_client(prefer_grpc=prefer_grpc)
    _check_qdrant_up(client)

    if not client.collection_exists(COLLECTION_NAME):
        print(f"[error] collection '{COLLECTION_NAME}' not found. Run `python main.py ingest` first.")
        return 0, 0.0, ""

    print("\n--- Warmup (not timed) ---")
    _run_one_query(queries[0], embedder, reranker, client, instruction, topk_recall, topk_rerank)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print("--- Warmup done ---")

    gpu_mon = GPUMonitor(interval=0.1)
    gpu_mon.start()

    print(f"\nRunning {num_queries} full query cycles ...")
    profiler = Profiler()
    t0 = time.perf_counter()
    profiler.start()

    t_embed_total, t_qdrant_total, t_rerank_total = 0.0, 0.0, 0.0
    for i, user_query in enumerate(queries):
        ta = time.perf_counter()
        query_input = [{"text": user_query, "instruction": instruction}]
        with torch.no_grad():
            query_embedding = embedder.process(query_input)
        query_vec = query_embedding.float().cpu().tolist()[0]
        t_embed_total += time.perf_counter() - ta

        tb = time.perf_counter()
        resp = client.query_points(collection_name=COLLECTION_NAME, query=query_vec,
                                   limit=topk_recall, with_payload=True)
        candidates = [h.payload for h in resp.points][:topk_rerank]
        t_qdrant_total += time.perf_counter() - tb

        if candidates:
            with gpu_mon.region(f"rerank query {i + 1}/{num_queries}"):
                tc = time.perf_counter()
                with torch.no_grad():
                    reranker.process({
                        "instruction": instruction,
                        "query": {"text": user_query},
                        "documents": [{"video": sorted(str(f) for f in Path(c["path"]).glob("*.jpg"))} for c in candidates],
                    })
                t_rerank_total += time.perf_counter() - tc

        if (i + 1) % 5 == 0:
            print(f"  query {i + 1}/{num_queries} ...")

    profiler.stop()
    query_elapsed = time.perf_counter() - t0
    gpu_summary = gpu_mon.stop()
    _save_profile(profiler, str(out / "query_profile.html"))

    print(f"\n[query breakdown] embed={t_embed_total:.2f}s "
          f"qdrant={t_qdrant_total:.2f}s rerank={t_rerank_total:.2f}s "
          f"overhead={query_elapsed - t_embed_total - t_qdrant_total - t_rerank_total:.2f}s")
    print(gpu_summary)
    return len(queries), query_elapsed, str(out / "query_profile.html")


def _run_one_query(user_query, embedder, reranker, client, instruction, topk_recall, topk_rerank):
    query_embedding = embedder.process([{"text": user_query, "instruction": instruction}])
    query_vec = query_embedding.float().cpu().tolist()[0]
    resp = client.query_points(collection_name=COLLECTION_NAME, query=query_vec,
                               limit=topk_recall, with_payload=True)
    candidates = [h.payload for h in resp.points][:topk_rerank]
    if candidates:
        reranker.process({
            "instruction": instruction, "query": {"text": user_query},
            "documents": [{"video": sorted(str(f) for f in Path(c["path"]).glob("*.jpg"))} for c in candidates],
        })


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark video ingestion & query throughput.")
    p.add_argument("--stage", choices=["ingest", "query", "both"], default="both")
    p.add_argument("--video", "-v", action="append", dest="videos", default=None,
                   help="Video file or directory. Repeatable.")
    p.add_argument("--batch-size", "-b", type=int, default=4)
    p.add_argument("--num-queries", type=int, default=10)
    p.add_argument("--topk-recall", type=int, default=8)
    p.add_argument("--topk-rerank", type=int, default=5)
    p.add_argument("--output-dir", default="benchmark_reports")
    p.add_argument("--no-grpc", action="store_true", help="Use Qdrant REST API instead of gRPC.")
    p.add_argument("--models-dir", default=None,
                   help="Override EMBEDDER_PATH and RERANKER_PATH to <models-dir>/Qwen3-VL-{Embedding,Reranker}-2B.")
    return p


def main(argv: List[str] = None) -> int:
    global EMBEDDER_PATH, RERANKER_PATH  # noqa: PLW0603

    args = build_parser().parse_args(argv)
    if args.models_dir:
        base = Path(args.models_dir)
        EMBEDDER_PATH = str(base / "Qwen3-VL-Embedding-2B")
        RERANKER_PATH = str(base / "Qwen3-VL-Reranker-2B")
    prefer_grpc = not args.no_grpc

    if args.stage in ("ingest", "both"):
        sources = args.videos if args.videos else ["dataset"]
        video_paths = list_video_files(sources)
        if not video_paths:
            video_paths = list_video_files(["dataset/dashcam"])
        if not video_paths:
            print("[error] no video files found.")
            return 1
        print("=" * 60 + "\nBENCHMARK: INGESTION")
        print(f"Sources: {len(video_paths)} video(s) | Batch size: {args.batch_size}")
        print("=" * 60)

        total_sec, elapsed_s, path = bench_ingest(video_paths, args.batch_size,
                                                   args.output_dir, prefer_grpc)
        if total_sec > 0 and elapsed_s > 0:
            sec_per_min = total_sec / (elapsed_s / 60)
            print(f"\n--- INGESTION RESULTS ---")
            print(f"  Video ingested : {total_sec:.1f}s ({total_sec/60:.1f} min)")
            print(f"  Wall-clock     : {elapsed_s:.1f}s ({elapsed_s/60:.2f} min)")
            print(f"  Throughput     : {_fmt_tput(sec_per_min, 'video-seconds')}")
            print(f"  Profile        : {path}")

    if args.stage in ("query", "both"):
        print("\n" + "=" * 60 + "\nBENCHMARK: QUERY")
        print(f"Queries: {args.num_queries} | Recall: {args.topk_recall} | Rerank: {args.topk_rerank}")
        print("=" * 60)
        n_queries, elapsed_s, path = bench_query(
            num_queries=args.num_queries, topk_recall=args.topk_recall,
            topk_rerank=args.topk_rerank, output_dir=args.output_dir,
            prefer_grpc=prefer_grpc)
        if n_queries > 0 and elapsed_s > 0:
            qpm = n_queries / (elapsed_s / 60)
            print(f"\n--- QUERY RESULTS ---")
            print(f"  Queries executed : {n_queries}")
            print(f"  Wall-clock       : {elapsed_s:.1f}s ({elapsed_s/60:.2f} min)")
            print(f"  Throughput       : {_fmt_tput(qpm, 'queries')}")
            print(f"  Avg latency      : {elapsed_s/n_queries:.2f}s")
            print(f"  Profile          : {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
