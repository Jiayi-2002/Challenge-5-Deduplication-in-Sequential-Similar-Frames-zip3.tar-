import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont


def load_groups(groups_json: Path) -> List[Dict[str, Any]]:
    return json.loads(groups_json.read_text(encoding="utf-8"))


def try_load_font(size: int) -> ImageFont.ImageFont:
    for name in ["arial.ttf", "msyh.ttc", "simhei.ttf"]:
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def resize_to_width(im: Image.Image, width: int) -> Image.Image:
    w, h = im.size
    if w <= 0 or h <= 0:
        return im
    scale = width / float(w)
    nh = max(1, int(round(h * scale)))
    return im.resize((width, nh), Image.BILINEAR)


def open_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def pick_group_images(
    group: Dict[str, Any], max_per_group: int
) -> Tuple[Path, List[Tuple[Path, bool, float]]]:
    kept_path = Path(group["kept_path"])
    members = group["members"]

    removed: List[Tuple[Path, bool, float]] = []
    kept_member: Tuple[Path, bool, float] | None = None

    for m in members:
        p = Path(m["path"])
        q = float(m.get("Q", float("nan")))
        if str(p) == str(kept_path):
            kept_member = (p, True, q)
        else:
            removed.append((p, False, q))

    removed.sort(key=lambda t: (-(t[2] if not math.isnan(t[2]) else -1e18), str(t[0])))

    chosen: List[Tuple[Path, bool, float]] = []
    if kept_member is not None:
        chosen.append(kept_member)
    chosen.extend(removed[: max(0, max_per_group - len(chosen))])
    return kept_path, chosen


def make_sheet(
    title: str,
    items: List[Tuple[Path, bool, float]],
    out_path: Path,
    thumb_w: int,
    cols: int,
) -> None:
    pad = 10
    header_h = 60
    label_h = 42

    font_title = try_load_font(18)
    font_small = try_load_font(14)

    thumbs: List[Tuple[Image.Image, str]] = []
    max_thumb_h = 1

    for p, is_kept, q in items:
        try:
            im = resize_to_width(open_rgb(p), thumb_w)
        except Exception:
            im = Image.new("RGB", (thumb_w, int(thumb_w * 9 / 16)), (80, 20, 20))
        max_thumb_h = max(max_thumb_h, im.size[1])

        tag = "KEPT" if is_kept else "REM"
        q_str = "Q=nan" if math.isnan(q) else f"Q={q:.3f}"
        label = f"{tag} | {p.name}\n{q_str}"
        thumbs.append((im, label))

    rows = (len(thumbs) + cols - 1) // cols
    cell_w = thumb_w
    cell_h = max_thumb_h + label_h

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)

    draw.text((pad, 10), title, fill=(235, 235, 235), font=font_title)

    for idx, (im, label) in enumerate(thumbs):
        r = idx // cols
        c = idx % cols
        x = pad + c * (cell_w + pad)
        y = header_h + pad + r * (cell_h + pad)

        sheet.paste(im, (x, y))
        lb_y = y + max_thumb_h
        draw.rectangle((x, lb_y, x + cell_w, lb_y + label_h), fill=(28, 28, 28))
        draw.text((x + 4, lb_y + 2), label, fill=(220, 220, 220), font=font_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def write_audit_sheets(
    *,
    groups_json: Path,
    out_dir: Path,
    n_groups: int = 30,
    max_per_group: int = 12,
    thumb_w: int = 360,
    cols: int = 4,
    seed: int = 0,
) -> None:
    groups = load_groups(groups_json)
    if not groups:
        raise ValueError(f"No groups found in: {groups_json}")

    rng = random.Random(seed)
    n = min(int(n_groups), len(groups))
    sample = rng.sample(groups, n)

    for g in sample:
        gid = g.get("group_id", "NA")
        seq = g.get("sequence", {})
        seq_id = seq.get("seq_id", "")
        rel_parent = seq.get("rel_parent", "")
        size = len(g.get("members", []))

        kept_path, items = pick_group_images(g, max_per_group=int(max_per_group))
        title = f"group={gid} size={size} seq_id={seq_id} rel_parent={rel_parent} kept={kept_path.name}"
        out_path = (
            out_dir / f"group_{int(gid):05d}_{seq_id}.jpg"
            if str(gid).isdigit()
            else out_dir / f"group_{gid}.jpg"
        )
        make_sheet(title=title, items=items, out_path=out_path, thumb_w=int(thumb_w), cols=int(cols))

