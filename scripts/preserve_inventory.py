"""Record and verify original experimental artifacts without modifying them."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.runtime import file_hash, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = Path("experiments/continuation_20261104/original-artifact-inventory.json")
    if args.verify:
        import json
        inventory = json.loads(output.read_text())
        for path, expected in inventory["sha256"].items():
            assert Path(path).is_file() and file_hash(path) == expected, f"Original artifact changed: {path}"
        write_json(output.parent / "original-artifacts-preserved.json", {"status": "passed", "files_verified": len(inventory["sha256"])})
        print(f"All {len(inventory['sha256'])} original artifacts preserved")
        return
    if output.exists():
        raise FileExistsError("Original inventory already exists")
    paths = []
    for folder in ("configs", "experiments", "results", "figures", "checkpoints"):
        for path in Path(folder).rglob("*"):
            if path.is_file() and not any(part.startswith("continuation") for part in path.parts):
                paths.append(path)
    paths += [Path("requirements-lock.txt"), Path("data/splits/pets_split2026_labels42.json")]
    write_json(output, {"sha256": {p.as_posix(): file_hash(p) for p in sorted(paths)}})
    print(f"Recorded {len(paths)} original artifacts")


if __name__ == "__main__":
    main()
