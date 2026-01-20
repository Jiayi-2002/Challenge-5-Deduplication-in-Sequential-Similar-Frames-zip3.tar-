# Challenge 5 — Deduplication in Sequential/Similar Frames (zip3.tar)

## 1) Thought process

`zip3.tar` contains anime screenshot frames with strong temporal locality: many consecutive frames are visually near-identical (same shot with minor motion/subtitle changes). Deduplication reduces redundancy by keeping only one representative per near-duplicate group. The bonus requirement is best-frame selection: keep the sharpest/highest-quality image within each group.

## 2) Strategy (filtering / detection / grouping)

**Definitions**
- Duplicate: same visual content (identical or almost identical).
- Near-duplicate: same shot with small changes (mouth/eye motion, tiny camera shifts, subtitles on/off, compression differences).

**Detection**
- Use perceptual hash `pHash` (64-bit) and Hamming distance.
- Two frames are considered near-duplicates if `distance <= phash_th` (default `10`).

**Locality**
- Frames are sorted by extracted frame id from filename suffix `_<number>`.
- For each frame, compare only against the previous `window` frames (default `8`) to match “sequential frames” and avoid `O(N^2)`.

**Grouping**
- Within each sequence, create edges for similar pairs (within the window) and use Union-Find to form connected components. Each component is one duplicate group.

**Sequence partition (important)**
- Dedup is done within each sequence id parsed from the filename prefix (e.g. `anime-screenshot-v2-632_1195.webp` → `anime-screenshot-v2-632`). This prevents incorrect cross-sequence comparisons that can happen if different sequences share the same frame numbers.

## 3) Bonus: quality / clarity selection

“Highest clarity / quality” is approximated by a lightweight, explainable score:
- Sharpness: variance of Laplacian on grayscale (higher ⇒ sharper).
- Resolution: larger area is generally preferred.
- Score: `Q = log(1 + lap_var) + 0.25 * log(1 + area)`.

Within each duplicate group, keep the image with maximum `Q` and remove the rest.

## 4) Design decisions & trade-offs

- **Speed vs recall**: limiting comparisons to a sliding window makes runtime scale roughly `O(N * window)` but may miss duplicates far apart. This matches the “sequential frames” framing of the challenge.
- **No heavy models**: CLIP/embeddings could improve robustness but increase compute, dependencies, and complexity. For this dataset, `pHash + locality` is a strong baseline.
- **Quality heuristic limitations**: Laplacian variance can be influenced by subtitles/strong edges; therefore parameters are exposed for tuning and the pipeline supports manual auditing.

## 5) References / tools

- `ImageHash` for `phash`
- `opencv-python` for Laplacian variance
- `Pillow` for image I/O
- `tqdm` for progress reporting

No pretrained models are used. LLM usage (if any) is limited to code drafting and documentation, not to inference on images.

## 6) How to run (end-to-end)

This repo uses uv (`pyproject.toml` + `uv.lock`).

Install dependencies:
- `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex`
- `uv sync`

Run on one or more tar files:
- `uv run python run.py --tar zip3.tar --out_dir outputs --window 8 --phash_th 10 --copy-files`

Inputs:
- `--tar`: one or more `.tar` files (e.g. `zip3.tar`)
- `--index_parquet`: accepted for interface compatibility, unused for Challenge 5

Outputs (per tar, e.g. `zip3.tar` → `outputs/zip3/`):
- `outputs/zip3/extracted/` extracted images
- `outputs/zip3/result/summary.json` key stats + params + runtime
- `outputs/zip3/result/duplicate_groups.json` group membership + per-image quality
- `outputs/zip3/result/keep_list.txt` / `remove_list.txt`
- `outputs/zip3/result/kept/` and `outputs/zip3/result/removed/` (when `--copy-files`)

Optional manual audit contact sheets:
- `uv run python -c "from pathlib import Path; from zip3_dedup.audit import write_audit_sheets; write_audit_sheets(groups_json=Path('outputs/zip3/result/duplicate_groups.json'), out_dir=Path('outputs/zip3/audit'), n_groups=30, max_per_group=12, seed=0)"`
