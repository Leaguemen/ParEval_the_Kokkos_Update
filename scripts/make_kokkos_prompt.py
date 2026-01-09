import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Remove items with parallelism_model == 'serial' from a JSON array file.")
    ap.add_argument("input", type=Path, help="Path to input JSON (must be a top-level list).")
    ap.add_argument("-o", "--output", type=Path, help="Path to output JSON. If omitted, requires --inplace.")
    ap.add_argument("--inplace", action="store_true", help="Overwrite the input file in-place.")
    args = ap.parse_args()

    if not args.inplace and args.output is None:
        ap.error("Either provide --output or use --inplace.")

    in_path = args.input
    out_path = in_path if args.inplace else args.output

    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise SystemExit("Input JSON must be a top-level list.")

    before = len(data)
    kept = [item for item in data if item.get("parallelism_model") != "serial"]
    after = len(kept)
    removed = before - after

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(kept, f, indent=2)

    print(f"Removed {removed} items; kept {after}; wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())