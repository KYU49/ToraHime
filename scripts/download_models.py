#!/usr/bin/env python3
"""Download Mitsume-v1 and Nagamochi-v1-stage2 models for local ToraHime testing.

Model weights are NOT bundled in the ToraHime git repository. Review upstream licenses:
- Mitsume (sizumita/mitsume-v1-*): Apache-2.0
- Nagamochi (Miwa-Keita/nagamochi-v1-stage2-gguf): Weights/RWKV-7 Apache-2.0, tokenizer CC BY-SA 4.0
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

MITSUME_FILES = ["config.json", "vocab.json", "model.safetensors"]
MITSUME_REPOS = {
    "nano": "sizumita/mitsume-v1-nano",
    "xsmall": "sizumita/mitsume-v1-xsmall",
    "small": "sizumita/mitsume-v1-small",
    "medium": "sizumita/mitsume-v1-medium",
}

NAGAMOCHI_GGUF_REPO = "Miwa-Keita/nagamochi-v1-stage2-gguf"
NAGAMOCHI_GGUF_FILE = "model-Q5_K_M.gguf"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "ToraHime-ModelDownloader/0.1"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                print(f"\r       {done / 1e6:6.1f} / {total / 1e6:6.1f} MB ({pct:5.1f}%)", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download ToraHime conversion models from Hugging Face")
    parser.add_argument(
        "--out",
        default=os.path.expanduser("~/.cache/torahime/models"),
        help="Output directory (default: ~/.cache/torahime/models)",
    )
    parser.add_argument(
        "--mitsume",
        choices=list(MITSUME_REPOS.keys()) + ["none"],
        default="nano",
        help="Mitsume model size (default: nano)",
    )
    parser.add_argument(
        "--nagamochi",
        choices=["q5_k_m", "none"],
        default="q5_k_m",
        help="Nagamochi GGUF variant (default: q5_k_m)",
    )
    parser.add_argument(
        "--full-lexicon",
        action="store_true",
        help="Also download optional 151 MB full lexicon.dict (not needed when using bundled lexicon_lite.dict)",
    )
    parser.add_argument("--print-adb", action="store_true", help="Print adb push commands for Android")
    args = parser.parse_args()

    base = Path(args.out)
    print("=== ToraHime (寅姫) Model Downloader ===")
    print("Licenses:")
    print("  Mitsume   : Apache-2.0 (https://huggingface.co/sizumita)")
    print("  Nagamochi : Apache-2.0 weights/RWKV-7, CC BY-SA 4.0 tokenizer (https://huggingface.co/Miwa-Keita)")
    print()

    if args.mitsume != "none":
        repo = MITSUME_REPOS[args.mitsume]
        mdir = base / f"mitsume-{args.mitsume}"
        files = list(MITSUME_FILES)
        if args.full_lexicon:
            files.append("lexicon.dict")
        for fname in files:
            url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
            download_file(url, mdir / fname)

    if args.nagamochi != "none":
        ndir = base / "nagamochi-gguf"
        url = f"https://huggingface.co/{NAGAMOCHI_GGUF_REPO}/resolve/main/{NAGAMOCHI_GGUF_FILE}"
        download_file(url, ndir / NAGAMOCHI_GGUF_FILE)

    print(f"\nDone! Models saved under: {base}")
    if args.print_adb:
        print("\nOptional Android adb push (for offline sideloading):")
        if args.mitsume != "none":
            print(f"  adb shell mkdir -p /data/data/icu.ejapon.torahime/files/models/mitsume-{args.mitsume}")
            print(f"  adb push {base / f'mitsume-{args.mitsume}'}/. /sdcard/Download/torahime/mitsume-{args.mitsume}/")
        if args.nagamochi != "none":
            print(f"  adb push {base / 'nagamochi-gguf' / NAGAMOCHI_GGUF_FILE} /sdcard/Download/torahime/nagamochi-gguf/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
