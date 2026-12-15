"""Validate the structure and local references of the evidence register."""
import argparse
import json
from datetime import date
from pathlib import Path, PurePosixPath

KINDS = {"synthetic", "experimental", "simulation", "inventory"}
STATUSES = {"reported", "independently_verified"}


def local_file_exists(root, name):
    if not isinstance(name, str) or not name or "\\" in name:
        return False
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        return False
    resolved = (root / name).resolve()
    return resolved.is_relative_to(root.resolve()) and resolved.is_file()


def validate(entries, root):
    errors = []
    if not isinstance(entries, list) or not entries:
        return ["Register must be a nonempty array"]
    seen = set()
    for index, entry in enumerate(entries):
        prefix = f"entry {index + 1}"
        if not isinstance(entry, dict):
            errors.append(f"{prefix} must be an object")
            continue
        identifier = entry.get("id")
        if not isinstance(identifier, str) or not identifier.strip():
            errors.append(f"{prefix} needs a nonempty id")
        elif identifier in seen:
            errors.append(f"{prefix} has duplicate id {identifier}")
        else:
            seen.add(identifier)
        if not isinstance(entry.get("kind"), str) or entry["kind"] not in KINDS:
            errors.append(f"{prefix} has an invalid kind")
        if not isinstance(entry.get("status"), str) or entry["status"] not in STATUSES:
            errors.append(f"{prefix} has an invalid status")
        if not isinstance(entry.get("scope"), str) or not entry["scope"].strip():
            errors.append(f"{prefix} needs a scope")
        if not local_file_exists(root, entry.get("source")):
            errors.append(f"{prefix} source must reference an existing repository file")
        if entry.get("status") == "independently_verified":
            verification = entry.get("verification_source")
            if not local_file_exists(root, verification) or verification == entry.get("source"):
                errors.append(f"{prefix} needs a separate local verification report")
            if not isinstance(entry.get("reviewer"), str) or not entry["reviewer"].strip():
                errors.append(f"{prefix} needs a reviewer")
            try:
                date.fromisoformat(entry.get("review_date", ""))
            except (TypeError, ValueError):
                errors.append(f"{prefix} needs an ISO review_date")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        entries = json.loads((args.root / "docs/evidence_register.json").read_text())
        errors = validate(entries, args.root)
    except (OSError, ValueError) as exc:
        errors = [str(exc)]
    if errors:
        for error in errors:
            print(error)
        return 1
    print(f"Evidence register structure valid ({len(entries)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
