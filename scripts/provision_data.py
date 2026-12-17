"""Restore exact private snapshot files from the original archive; never download or publish."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True, type=Path)
    args = p.parse_args()
    manifest = json.loads(Path("configs/source_snapshot.json").read_text(encoding="utf-8"))
    with ZipFile(args.archive) as archive:
        verified = {}
        for rel, digest in manifest["files"].items():
            path = Path(rel)
            if not rel.startswith("data/") or ".." in path.parts:
                raise ValueError("unsafe manifest path")
            matches = [
                name for name in archive.namelist() if name.endswith("/" + rel) or name == rel
            ]
            if len(matches) != 1:
                raise ValueError(f"missing or ambiguous {rel}")
            content = archive.read(matches[0])
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"hash mismatch for {rel}")
            verified[path] = content
        for path, content in verified.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    print(f"Verified and restored {len(verified)} private snapshot files")


if __name__ == "__main__":
    main()
