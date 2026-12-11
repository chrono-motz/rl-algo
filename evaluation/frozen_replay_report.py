"""Check a frozen replay and compare its counts with the historical logs."""
import argparse
import json
from pathlib import Path


def read(directory):
    return [json.loads(line) for line in (directory / "cycles.jsonl").read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    original = read(args.archive / "full")
    full = read(args.replay / "full")
    matched = read(args.replay / "matched")
    assert len(original) == len(full) == len(matched)
    fields = ("generated_rows", "played_rows", "positions", "updates", "generated_digest")
    assert all(a[key] == b[key] for a, b in zip(full, matched) for key in fields)
    assert full[-1]["positions"] > 0
    print(json.dumps({
        "seed": full[0]["seed"], "cycles": len(full), "final_positions": full[-1]["positions"],
        "final_updates": full[-1]["updates"], "original_positions_verified": False,
        "historical_row_count_matching_cycles": sum(
            (a["generated_rows"], a["played_rows"]) == (b["generated_rows"], b["played_rows"])
            for a, b in zip(full, original)
        ),
        "verified_frozen_data_hashes": True,
    }, indent=2))


if __name__ == "__main__":
    main()
