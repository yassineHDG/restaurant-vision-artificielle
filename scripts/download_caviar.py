"""Download CAVIAR front-view clips + XML ground truth and record SHA-256 checksums.

The project policy (DATASETS.md) requires an explicit licence review before any
download, hence the mandatory ``--accept-license`` flag.

    uv run python scripts/download_caviar.py --accept-license            # 7 test + 7 train clips
    uv run python scripts/download_caviar.py --accept-license --all      # 26 clips (~170 MB)
    uv run python scripts/download_caviar.py --accept-license --clips OneShopOneWait2front
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from public_datasets.caviar import CLIPS, TEST_CLIPS, clip_urls  # noqa: E402

DEFAULT_DEST = ROOT / "data" / "datasets" / "caviar" / "raw"
CORE_TRAIN = [
    "OneShopOneWait1front", "EnterExitCrossingPaths1front", "OneStopNoEnter1front",
    "OneStopMoveNoEnter1front", "ThreePastShop1front", "WalkByShop1front", "ShopAssistant1front",
]
LICENSE = (
    "CAVIAR: public data, Creative Commons BY-SA (official page). Acknowledge the EC funded "
    "CAVIAR project/IST 2001 37540, http://homepages.inf.ed.ac.uk/rbf/CAVIAR/"
)


def _download(url: str, target: Path, retries: int = 3) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"  déjà présent: {target.name}")
        return
    temporary = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "restaurant-vision/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as handle:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
            temporary.replace(target)
            print(f"  ok: {target.name} ({target.stat().st_size / 1e6:.1f} Mo)")
            return
        except Exception as exc:  # network errors are retried
            print(f"  essai {attempt}/{retries} échoué pour {url}: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Téléchargement impossible: {url}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--all", action="store_true", help="all 26 front-view clips")
    parser.add_argument("--clips", default="", help="comma-separated scenario names")
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    parser.add_argument("--gt-only", action="store_true", help="only the XML files")
    args = parser.parse_args(argv)
    print(LICENSE)
    if not args.accept_license:
        print("Relisez la licence puis relancez avec --accept-license.")
        return 2
    if args.clips:
        names = [item.strip() for item in args.clips.split(",") if item.strip()]
    elif args.all:
        names = list(CLIPS)
    else:
        names = CORE_TRAIN + sorted(TEST_CLIPS)
    unknown = [name for name in names if name not in CLIPS]
    if unknown:
        print("Clips inconnus:", unknown)
        return 2
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    checksums_path = dest.parent / "checksums.json"
    checksums = json.loads(checksums_path.read_text(encoding="utf-8")) if checksums_path.exists() else {}
    for name in names:
        print(name)
        urls = clip_urls(name)
        files = [("ground_truth", dest / CLIPS[name])]
        if not args.gt_only:
            files.insert(0, ("video", dest / f"{name}.mpg"))
        for kind, target in files:
            _download(urls[kind], target)
            checksums[target.name] = {
                "url": urls[kind], "bytes": target.stat().st_size, "sha256": _sha256(target),
                "split": "test" if name in TEST_CLIPS else "train",
            }
    checksums_path.write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    print(f"Checksums: {checksums_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
