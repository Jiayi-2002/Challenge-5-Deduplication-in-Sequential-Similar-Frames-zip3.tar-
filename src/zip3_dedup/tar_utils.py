import tarfile
from pathlib import Path


def safe_extract_tar(tar_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            member_path = out_dir / member.name
            resolved = member_path.resolve()
            if not str(resolved).startswith(str(out_dir.resolve())):
                raise ValueError(f"Unsafe path in tar: {member.name}")
        tf.extractall(out_dir)

