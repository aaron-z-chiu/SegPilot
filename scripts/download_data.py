"""Download Oxford archives or fast.ai's published, checked redistribution."""
import argparse
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path
from torchvision.datasets import OxfordIIITPet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.runtime import file_hash, writable_path, write_json

MIRROR = "https://s3.amazonaws.com/fast-ai-imageclas/oxford-iiit-pet.tgz"


def fastai(root):
    root = writable_path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "oxford-iiit-pet.tgz"
    if not archive.exists() or archive.stat().st_size != 811706944:
        subprocess.run(["curl.exe", "-sS", "-L", "--fail", "--retry", "3", "--connect-timeout", "20",
                        MIRROR, "-o", str(archive)], check=True)
    with archive.open("rb") as stream:
        prefix = hashlib.md5(stream.read(2**20)).hexdigest()
    if archive.stat().st_size != 811706944 or prefix != "e4db5c768afd933bb91f5f594d7417a4":
        raise ValueError("Mirror archive differs from fast.ai's published size/first-MiB checksum")
    full_hash = file_hash(archive)
    if full_hash != "3f1b76957366427dd5c12e3d48488be28dabd99a403bdb2b5100a83b9fd162d4":
        raise ValueError("Mirror archive differs from the full SHA256 pinned during initial verification")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            writable_path(root / member.name)
        tar.extractall(root, members=members, filter="data")
    write_json("experiments/dataset-download.json", {
        "source": MIRROR, "source_type": "fast.ai published redistribution (Oxford host TLS failure)",
        "archive_bytes": archive.stat().st_size, "first_mib_md5": prefix,
        "archive_sha256": full_hash,
        "checksum_reference": "https://raw.githubusercontent.com/fastai/fastai/master/fastai/data/download_checks.py",
        "note": "Repacked archive; not claimed byte-identical to Oxford's two original archives."})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data")
    parser.add_argument("--source", choices=("oxford", "fastai"), default="oxford")
    args = parser.parse_args()
    writable_path(args.root)
    if args.source == "fastai":
        fastai(args.root)
        print("Validated and extracted fast.ai's published Oxford Pet mirror")
        return
    OxfordIIITPet._RESOURCES = [(url.replace("http://", "https://"), md5)
                               for url, md5 in OxfordIIITPet._RESOURCES]
    dataset = OxfordIIITPet(args.root, split="trainval", target_types="segmentation", download=True)
    print(f"Official trainval images: {len(dataset)}")


if __name__ == "__main__":
    main()
