# AGENTS.md

Notes for OpenCode agents working in this repo (Qwen3-VL-Embedding / Qwen3-VL-Reranker official implementation). Read this before acting; most facts here are not obvious from filenames.

## Toolchain & environment

- `uv`-managed project, NOT pip/conda. Use `uv sync` to install, `uv pip install ...` for extras, `uv run <cmd>` to execute. A prebuilt `.venv/` may already exist; prefer `uv run` over `source .venv/bin/activate` when invoking scripts so the lockfile is respected.
- Python `>=3.11` (declared in `pyproject.toml`). Lockfile pins to the aliyun PyPI mirror (`mirrors.aliyun.com/pypi/simple`); do not switch to PyPI blindly or hash checks can fail.
- `flash-attn` is **not** in `pyproject.toml` deps. It is installed separately by `scripts/setup_environment.sh` via `uv pip install flash-attn --no-build-isolation` (long source build). Every model load in `src/` and `main.py` hardcodes `attn_implementation="flash_attention_2"`, so on a machine without flash-attn the default code paths will fail to load. If you cannot install flash-attn, pass `attn_implementation="eager"` (or `sdpa`) explicitly when constructing `Qwen3VLEmbedder` / `Qwen3VLReranker` / `MMEBEmbeddingModel`.
- First-time setup: `bash scripts/setup_environment.sh` (refuses to run if a venv/conda env is already active; deactivate first). It installs uv, runs `uv sync`, then installs flash-attn.

## Layout / entrypoints

- `main.py` — standalone runnable demo: embed a small video DB, then rerank top-k with the reranker. Requires `./models/Qwen3-VL-Embedding-2B` and `./models/Qwen3-VL-Reranker-2B` on disk (see Download below) and at least one GPU. Treat it as a smoke test, not the production entrypoint.
- `src/models/qwen3_vl_embedding.py` — `Qwen3VLEmbedder` (dual-tower, last-token pooling of `[EOS]`, normalized embeddings). `.process(inputs, normalize=True)` returns a tensor `[N, dim]`.
- `src/models/qwen3_vl_reranker.py` — `Qwen3VLReranker` (single-tower cross-attention, pointwise). `.process(inputs)` returns a Python `list[float]` of relevance scores (it calls `.tolist()` internally — code in `main.py` relies on this).
- `src/evaluation/mmeb_v2/` — the real MMEB-v2 harness, adapted from VLM2Vec. Uses `torchrun` + DDP; entrypoints are `eval_embedding.py` and `eval_reranker.py` invoked as modules (`-m src.evaluation.mmeb_v2.eval_embedding`). Do not try to run them as plain scripts — they assume `dist` is initialized by `torchrun`.
- Code is run from the repo as a namespace package `src.*`. There is no `[tool.hatch]`/`[build-system]` in `pyproject.toml`; do not assume `pip install -e .` is the workflow — `uv sync` + `uv run` is.

## Models on disk

- `pyproject.toml` does not pull model weights. Weights must be downloaded to `./models/<name>` (e.g. `models/Qwen3-VL-Embedding-2B`) before `main.py` or eval scripts will work. `models/` is gitignored.
- Download via `huggingface-cli download Qwen/Qwen3-VL-Embedding-2B --local-dir ./models/Qwen3-VL-Embedding-2B` (after `uv pip install huggingface-hub`) or `modelscope download ... --local_dir ...` (after `uv pip install modelscope`). The HF mirror endpoint may be required in CN; see `data/evaluation/mmeb_v2/download_data.sh` for the pattern (`HF_ENDPOINT=https://hf-mirror.com`).

## Evaluation: MMEB-v2

Required order and prerequisites — easy to get wrong:

1. Download data once: `bash data/evaluation/mmeb_v2/download_data.sh`. This script downloads `hfd.sh` from `hf-mirror.com` and pulls `TIGER-Lab/MMEB-V2`, then untars `image-tasks/`, `video-tasks/frames/`, and `visdoc-tasks/`. Requires `git-lfs` and `wget`. The untar steps are mandatory — eval dataset configs point at `image-tasks/`, `video_cls/`, `video_ret/`, etc. that only exist after untarring. Run from the `data/evaluation/mmeb_v2/` dir (the script `cd`s to its own dir).
2. Embedding eval: `bash scripts/evaluation/mmeb_v2/eval_embedding.sh <model_path>` (e.g. `Qwen/Qwen3-VL-Embedding-2B` or a local `./models/...` path). The wrapper `cd`s to repo root, then loops over modalities `image|video|visdoc` using `scripts/evaluation/mmeb_v2/<modality>.yaml`, and writes per-modality outputs under `results/evaluation/mmeb_v2/<model_basename>/<modality>/`. At the end it calls `python -m src.evaluation.mmeb_v2.gather_results` to aggregate. Requires GPUs and `torchrun`.
3. Reranker eval **depends on a completed embedding eval**: `bash scripts/evaluation/mmeb_v2/eval_reranker.sh <reranker_path> <encode_output_path>` where `<encode_output_path>` is the directory produced in step 2 (e.g. `results/evaluation/mmeb_v2/Qwen3-VL-Embedding-2B`). It reuses the cached top-k candidates from there; do not skip step 2.
4. Both scripts default `BATCH_SIZE=16`, `TOPK=100` (rerank). Override by editing the script — there is no CLI flag for them. Multi-node is controlled via env vars `MASTER_ADDR`, `MASTER_PORT`, `RANK`, `WORLD_SIZE`; single-node defaults are fine.
5. Call with no args to see usage (the scripts print it and exit 1).

## Conventions worth preserving

- `MAX_LENGTH` / pixel / `fps` / `max_frames` constants are duplicated between `src/models/qwen3_vl_embedding.py` and `qwen3_vl_reranker.py` (notably `MAX_LENGTH` is 8192 for embedder, 10240 for reranker). When changing one, decide whether the other should change too — they were intentionally divergent.
- The embedder pooling is last-non-pad token (`_pooling_last`), not mean-pool. Don't "fix" this.
- Reranker `.process()` returns floats (Python list), embedder `.process()` returns a torch tensor. Keep that asymmetry when refactoring `main.py` or callers.
- All vision input goes through `qwen_vl_utils.process_vision_info`; local paths are rewritten to `file://<abs path>` inside `format_model_input`. Don't bypass this or URLs/paths will break.
- `examples/*.ipynb` reference vLLM >= 0.14.0 usage; vLLM is **not** a `pyproject.toml` dependency — install it in a separate env before opening those notebooks.

## What this repo does NOT have

- No tests, no `pytest`, no `unittest` directory. Do not invent a test command. If you add tests, also add the runner to `pyproject.toml` and update this file.
- No linter/formatter/typecheck config (no `ruff.toml`, no `mypy.ini`, no `.pre-commit-config.yaml`, no CI workflow). Don't claim to "run lint" — there is nothing to run.
- No `AGENTS.md`/`CLAUDE.md`/`.cursorrules` before this file. Nothing to reconcile.
