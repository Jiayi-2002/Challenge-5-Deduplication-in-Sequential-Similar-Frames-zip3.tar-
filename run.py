import argparse
import time
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).parent / "src"))

from zip3_dedup.dedup import deduplicate_images
from zip3_dedup.tar_utils import safe_extract_tar


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Challenge 5 pipeline end-to-end.")
    p.add_argument(
        "--tar",
        "--tars",
        dest="tars",
        nargs="+",
        required=True,
        help="One or more .tar files (e.g. zip3.tar).",
    )
    p.add_argument(
        "--index_parquet",
        "--index-parquet",
        default=None,
        help="Index parquet path (not used in challenge 5; accepted for interface compatibility).",
    )
    p.add_argument("--out_dir", "--out-dir", default="outputs", help="Output directory.")
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--phash_th", "--phash-th", type=int, default=10)

    copy_group = p.add_mutually_exclusive_group()
    copy_group.add_argument("--copy_files", "--copy-files", dest="copy_files", action="store_true")
    copy_group.add_argument("--no_copy_files", "--no-copy-files", dest="copy_files", action="store_false")
    p.set_defaults(copy_files=True)

    return p.parse_args()


def _as_paths(values: List[str]) -> List[Path]:
    return [Path(v) for v in values]


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_parquet: Optional[Path] = Path(args.index_parquet) if args.index_parquet else None
    if index_parquet is not None:
        print(f"index_parquet provided (unused for Challenge 5): {index_parquet}")

    tars = _as_paths(args.tars)
    start = time.perf_counter()

    for tar_path in tars:
        if tar_path.suffix.lower() != ".tar":
            raise ValueError(f"Expected .tar file, got: {tar_path}")

        job_name = tar_path.stem
        job_dir = out_dir / job_name
        extracted_dir = job_dir / "extracted"
        results_dir = job_dir / "result"

        print(f"\n=== {job_name} ===")
        safe_extract_tar(tar_path, extracted_dir)
        result = deduplicate_images(
            extracted_dir,
            results_dir,
            window=int(args.window),
            phash_th=int(args.phash_th),
            copy_files=bool(args.copy_files),
            quiet=False,
        )
        s = result.summary
        print(
            f"stats: total={s['total_images']} kept={s['kept_images']} removed={s['removed_images']} "
            f"removed_ratio={s['removed_ratio']:.3f} groups={s['num_duplicate_groups']} "
            f"runtime_sec={s['runtime_sec']:.1f}"
        )
        print(f"outputs: {results_dir}")

    elapsed = time.perf_counter() - start
    print(f"\nAll done in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
