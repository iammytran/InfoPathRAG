import argparse
from pathlib import Path


def load_keep_names(list_path: Path) -> set[str]:
    keep = set()
    for raw_line in list_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        keep.add(Path(line).name)
    return keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--list-file",
        type=Path,
        default=Path("/workspace/InfoPathRAG/datasets/InfoVQA/val_extra.txt"),
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("/workspace/InfoPathRAG/datasets/InfoVQA/all_infographicsvqa_images"),
    )
    parser.add_argument("--apply", action="store_true", help="Actually delete files")
    args = parser.parse_args()

    if not args.list_file.is_file():
        raise FileNotFoundError(f"List file not found: {args.list_file}")
    if not args.dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {args.dir}")

    keep_files = load_keep_names(args.list_file)
    files = [p for p in args.dir.iterdir() if p.is_file()]

    keep_found = [p for p in files if p.name in keep_files]
    to_delete = [p for p in files if p.name not in keep_files]
    missing = sorted(keep_files - {p.name for p in keep_found})

    print(f"List count:  {len(keep_files)}")
    print(f"Total files: {len(files)}")
    print(f"Kept found:  {len(keep_found)}")
    print(f"To delete:   {len(to_delete)}")
    if missing:
        print(f"Missing ({len(missing)}): {', '.join(missing[:20])}")

    if not args.apply:
        print("\n[DRY RUN] No files deleted. Re-run with --apply to delete.")
        return

    for p in to_delete:
        p.unlink()
    print(f"\nDeleted {len(to_delete)} files.")


if __name__ == "__main__":
    main()