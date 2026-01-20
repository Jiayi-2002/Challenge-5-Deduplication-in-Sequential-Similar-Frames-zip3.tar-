import json
import math
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm


IMG_SUFFIX = {".webp", ".jpg", ".jpeg", ".png"}
MIN_GROUP_SIZE = 2


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_imread_gray(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def laplacian_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def phash_64(path: Path) -> imagehash.ImageHash:
    img = Image.open(path).convert("RGB")
    return imagehash.phash(img)


def hamming(a: imagehash.ImageHash, b: imagehash.ImageHash) -> int:
    return a - b


def extract_frame_id(path: Path) -> int:
    m = re.search(r"_(\d+)(?:\.[a-zA-Z0-9]+)$", path.name)
    return int(m.group(1)) if m else -1


def extract_sequence_id(path: Path) -> str:
    m = re.match(r"^(.+?)_\d+(?:\.[a-zA-Z0-9]+)$", path.name)
    return m.group(1) if m else path.stem


def list_images(img_dir: Path) -> List[Path]:
    return [
        p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_SUFFIX
    ]


def relpath_under(base: Path, path: Path) -> Path:
    return path.relative_to(base)


def seq_key(base_dir: Path, path: Path) -> Tuple[str, str]:
    rel_parent = str(relpath_under(base_dir, path).parent).replace("\\", "/")
    return rel_parent, extract_sequence_id(path)


@dataclass(frozen=True)
class Quality:
    score: float
    lap_var: float
    w: int
    h: int


def quality_score(path: Path, bad_files: List[Tuple[str, str]]) -> Quality:
    try:
        gray = safe_imread_gray(path)
    except Exception as exc:
        bad_files.append((str(path), f"imread_gray_error: {exc}"))
        return Quality(score=-1e18, lap_var=0.0, w=0, h=0)

    if gray is None:
        bad_files.append((str(path), "imread_gray_failed"))
        return Quality(score=-1e18, lap_var=0.0, w=0, h=0)

    h, w = gray.shape[:2]
    area = w * h
    lv = laplacian_var(gray)
    score = math.log(1.0 + lv) + 0.25 * math.log(1.0 + area)
    return Quality(score=score, lap_var=lv, w=w, h=h)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def build_duplicate_groups_for_sequence(
    paths: List[Path],
    window: int,
    phash_th: int,
    bad_files: List[Tuple[str, str]],
) -> List[List[int]]:
    if len(paths) < 2:
        return []

    hashes: List[Optional[imagehash.ImageHash]] = [None] * len(paths)
    uf = UnionFind(len(paths))

    for i in range(len(paths)):
        try:
            hashes[i] = phash_64(paths[i])
        except Exception as exc:
            bad_files.append((str(paths[i]), f"phash_error: {exc}"))
            hashes[i] = None
            continue

        start = max(0, i - window)
        for j in range(start, i):
            if hashes[j] is None:
                continue
            if hamming(hashes[i], hashes[j]) <= phash_th:
                uf.union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(len(paths)):
        if hashes[i] is None:
            continue
        root = uf.find(i)
        groups.setdefault(root, []).append(i)

    dup_groups = [g for g in groups.values() if len(g) >= MIN_GROUP_SIZE]
    dup_groups.sort(key=lambda g: g[0])
    return dup_groups


def select_best_in_group(
    paths: List[Path],
    idxs: List[int],
    quality_cache: Dict[Path, Quality],
    bad_files: List[Tuple[str, str]],
) -> Tuple[int, List[Dict[str, Any]]]:
    best_local_i = idxs[0]
    best_score = -1e18
    members: List[Dict[str, Any]] = []

    for local_i in idxs:
        p = paths[local_i]
        q = quality_cache.get(p)
        if q is None:
            q = quality_score(p, bad_files)
            quality_cache[p] = q

        members.append(
            {"path": str(p), "Q": q.score, "lap_var": q.lap_var, "w": q.w, "h": q.h}
        )
        if q.score > best_score:
            best_score = q.score
            best_local_i = local_i

    return best_local_i, members


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def copy_if_enabled(src: Path, dst: Path, copy_files: bool) -> None:
    if not copy_files:
        return
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


@dataclass(frozen=True)
class DedupResult:
    summary: Dict[str, Any]


def deduplicate_images(
    img_dir: Path,
    out_dir: Path,
    *,
    window: int = 8,
    phash_th: int = 10,
    copy_files: bool = True,
    quiet: bool = False,
) -> DedupResult:
    start_t = time.perf_counter()

    paths = list_images(img_dir)
    if not paths:
        raise ValueError(f"No images found under: {img_dir}")

    by_seq: Dict[Tuple[str, str], List[Path]] = {}
    for p in paths:
        by_seq.setdefault(seq_key(img_dir, p), []).append(p)
    for _, seq_paths in by_seq.items():
        seq_paths.sort(key=lambda p: (extract_frame_id(p), p.name))

    kept_root = out_dir / "kept"
    removed_root = out_dir / "removed"
    ensure_dir(out_dir)
    ensure_dir(kept_root)
    ensure_dir(removed_root)

    bad_files: List[Tuple[str, str]] = []
    quality_cache: Dict[Path, Quality] = {}

    removed: set[Path] = set()
    groups_detail: List[Dict[str, Any]] = []
    group_sizes: List[int] = []

    seq_items = list(by_seq.items())
    seq_iter: Any = seq_items if quiet else tqdm(seq_items, desc="Process sequences")
    for (rel_parent, seq_id), seq_paths in seq_iter:
        dup_groups = build_duplicate_groups_for_sequence(
            seq_paths, window=window, phash_th=phash_th, bad_files=bad_files
        )
        for idxs in dup_groups:
            best_local_i, members = select_best_in_group(
                seq_paths, idxs, quality_cache=quality_cache, bad_files=bad_files
            )
            best_path = seq_paths[best_local_i]
            for local_i in idxs:
                p = seq_paths[local_i]
                if p != best_path:
                    removed.add(p)
            group_sizes.append(len(idxs))
            groups_detail.append(
                {
                    "group_id": len(groups_detail),
                    "sequence": {"rel_parent": rel_parent, "seq_id": seq_id},
                    "rule": {
                        "window": window,
                        "phash_th": phash_th,
                        "best_by": "Q=log(1+laplacian_var)+0.25*log(1+area)",
                    },
                    "kept_path": str(best_path),
                    "members": members,
                }
            )

    kept: List[Path] = []
    removed_list: List[Path] = []
    for p in sorted(paths):
        if p in removed:
            removed_list.append(p)
        else:
            kept.append(p)

    kept_iter: Any = kept if quiet else tqdm(kept, desc="Write kept")
    for p in kept_iter:
        rel = relpath_under(img_dir, p)
        copy_if_enabled(p, kept_root / rel, copy_files=copy_files)

    removed_iter: Any = removed_list if quiet else tqdm(removed_list, desc="Write removed")
    for p in removed_iter:
        rel = relpath_under(img_dir, p)
        copy_if_enabled(p, removed_root / rel, copy_files=copy_files)

    kept_rel = [str(relpath_under(img_dir, p)).replace("\\", "/") for p in kept]
    removed_rel = [str(relpath_under(img_dir, p)).replace("\\", "/") for p in removed_list]

    avg_group = float(sum(group_sizes) / max(1, len(group_sizes)))
    max_group = int(max(group_sizes) if group_sizes else 0)
    remove_ratio = float(len(removed_list) / max(1, len(paths)))

    summary = {
        "img_dir": str(img_dir),
        "out_dir": str(out_dir),
        "total_images": len(paths),
        "kept_images": len(kept),
        "removed_images": len(removed_list),
        "removed_ratio": remove_ratio,
        "num_duplicate_groups": len(groups_detail),
        "avg_group_size": avg_group,
        "max_group_size": max_group,
        "bad_files": {"count": len(bad_files)},
        "params": {"window": window, "phash_th": phash_th, "copy_files": copy_files},
    }

    write_json(out_dir / "duplicate_groups.json", groups_detail)
    write_text(out_dir / "keep_list.txt", "\n".join(kept_rel) + ("\n" if kept_rel else ""))
    write_text(out_dir / "remove_list.txt", "\n".join(removed_rel) + ("\n" if removed_rel else ""))
    write_json(out_dir / "summary.json", summary)

    if bad_files:
        bad_lines = [f"{reason}\t{path}" for (path, reason) in bad_files]
        write_text(out_dir / "bad_files.txt", "\n".join(bad_lines) + "\n")

    elapsed = time.perf_counter() - start_t
    if not quiet:
        print(
            f"Dedup done. total={len(paths)} kept={len(kept)} removed={len(removed_list)} "
            f"ratio={remove_ratio:.3f} groups={len(groups_detail)} bad={len(bad_files)} "
            f"time={elapsed:.1f}s"
        )

    summary_with_time = dict(summary)
    summary_with_time["runtime_sec"] = elapsed
    return DedupResult(summary=summary_with_time)

