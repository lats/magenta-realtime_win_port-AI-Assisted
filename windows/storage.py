# SPDX-License-Identifier: Apache-2.0
"""D:-only project storage and verified migration of the old model directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

WINDOWS_DIR = Path(__file__).resolve().parent


def is_d_drive(path):
    return path.drive.lower() in ("d:", r"\\?\d:")


def require_d_drive(path):
    """The caller supplies an absolute, resolved Windows path."""
    if not is_d_drive(path):
        raise ValueError(f"Project storage must be on D:, not {path}")
    return path


def d_path(path):
    return require_d_drive(Path(path).expanduser().resolve())


INI_NAME = "mrt-storage.ini"


def parse_storage_ini(text):
    """One section and one key; same format as the native Windows host."""
    section = False
    value = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.lower() == "[storage]" and not section:
            section = True
            continue
        key, sep, candidate = line.partition("=")
        if not section or value is not None or not sep or key.strip().lower() != "data_root":
            raise ValueError("Expected [storage] and a single data_root in mrt-storage.ini")
        value = candidate.strip()
        if not value:
            raise ValueError("Empty data_root in mrt-storage.ini")
    if value is None:
        raise ValueError("Missing data_root in mrt-storage.ini")
    return value


def ini_path():
    path = WINDOWS_DIR / INI_NAME
    d_path(path)
    if path.is_symlink() or path.is_junction() or (path.exists() and not path.is_file()):
        raise ValueError("mrt-storage.ini must be an ordinary file on D:")
    return path


def data_root():
    d_path(WINDOWS_DIR)
    config = ini_path()
    proposed = os.environ.get("MRT_DATA_ROOT") or None
    if proposed is None and config.exists():
        if not config.is_file() or config.stat().st_size > 16384:
            raise ValueError("Invalid mrt-storage.ini file")
        proposed = parse_storage_ini(config.read_text(encoding="utf-8-sig"))
    if proposed is None:
        proposed = WINDOWS_DIR.parent.parent / "MagentaRTWindows"
    path = Path(proposed).expanduser()
    if not path.is_absolute() or not is_d_drive(path):
        raise ValueError("Project storage must be an absolute D: path")
    return d_path(path)


def ensure_ini(root):
    # Exclusive creation, never overwrite a user's selected root.
    config = ini_path()
    try:
        with config.open("x", encoding="utf-8") as handle:
            handle.write("; Project storage must be an absolute D: path. Restart the host after editing.\n"
                         "[storage]\ndata_root = " + str(root) + "\n")
    except FileExistsError:
        pass


def storage_environment(root):
    """Shared routing manifest is also compiled into the native Windows host."""
    layout = json.loads((WINDOWS_DIR / "storage-layout.json").read_text(encoding="utf-8"))
    return {name: str(root if relative == "." else root / relative)
            for name, relative in layout.items()}


def configure_storage():
    root = data_root()
    values = storage_environment(root)
    # Validate even existing cache subdirectories, including symlink/junction
    # redirections, before creating anything or importing CUDA libraries.
    for path in values.values():
        d_path(path)
    for path in set(values.values()):
        Path(path).mkdir(parents=True, exist_ok=True)
        d_path(path)
    ensure_ini(root)
    os.environ.update(values)
    return root, values


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def is_link(path):
    return path.is_symlink() or path.is_junction()


def check_path_components(path):
    for part in (path, *path.parents):
        if is_link(part):
            raise ValueError(f"Refusing to migrate through symbolic link or junction: {part}")


def scan_tree(root):
    """Enumerate ordinary files/directories; reject reparse links and special files."""
    check_path_components(root)
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")
    dirs = []
    files = []
    def walk_error(exc):
        raise exc
    for current, dirnames, filenames in os.walk(root, followlinks=False, onerror=walk_error):
        for name in dirnames + filenames:
            path = Path(current) / name
            if is_link(path):
                raise ValueError(f"Refusing to migrate symbolic link or junction: {path}")
            relative = path.relative_to(root)
            if path.is_dir():
                dirs.append(relative)
            elif path.is_file():
                files.append(relative)
            else:
                raise ValueError(f"Not an ordinary file: {path}")
    return sorted(dirs), sorted(files)


def metadata(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ino


def migrate(source, target, *, keep_source=False, dry_run=False):
    """Copy, verify every byte, then remove only the verified source files.

    This requires all model workers/downloads to be stopped. No overwrite
    of a conflicting destination or recursive deletion of unknown data.
    """
    source, target = source.absolute(), target.absolute()
    check_path_components(source)
    check_path_components(target)
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Source and target must be separate directories")
    if not source.exists():
        print(f"No old project data found at {source}")
        return
    dirs, files = scan_tree(source)
    # Reject destination conflicts/links before copying any data.
    for relative in dirs:
        dest = target / relative
        check_path_components(dest)
        if dest.exists() and not dest.is_dir():
            raise FileExistsError(f"Destination is not a directory: {dest}")
    for relative in files:
        src, dest = source / relative, target / relative
        check_path_components(dest)
        if dest.exists() and (not dest.is_file() or sha256(src) != sha256(dest)):
            raise FileExistsError(f"Conflicting destination; source left intact: {dest}")
    total = sum((source / name).stat().st_size for name in files)
    print(f"{len(files)} files, {total / (1024 ** 3):.2f} GiB: {source} -> {target}")
    if dry_run:
        print("Dry run: no files changed.")
        return

    # Copy new files using an exclusive temporary path beside the intended
    # destination. A failed copy never replaces an existing destination.
    target.mkdir(parents=True, exist_ok=True)
    for relative in dirs:
        (target / relative).mkdir(parents=True, exist_ok=True)
    snapshots = {}
    for relative in files:
        src, dest = source / relative, target / relative
        snapshots[relative] = metadata(src)
        if not dest.exists():
            print(f"Copying {relative}", flush=True)
            partial = dest.with_name(dest.name + ".mrt-migration-partial")
            if partial.exists() or is_link(partial):
                raise FileExistsError(f"Previous partial copy exists; inspect/remove it first: {partial}")
            created = False
            try:
                with src.open("rb") as original, partial.open("xb") as output:
                    created = True
                    shutil.copyfileobj(original, output, length=16 * 1024 * 1024)
                shutil.copystat(src, partial)
                if sha256(src) != sha256(partial):
                    raise IOError(f"Copy checksum mismatch: {relative}")
                if dest.exists():
                    raise FileExistsError(f"Destination appeared during migration: {dest}")
                partial.rename(dest)
            except BaseException:
                if created:
                    partial.unlink(missing_ok=True)
                raise
        elif sha256(src) != sha256(dest):
            raise IOError(f"Destination checksum changed: {relative}")
        if metadata(src) != snapshots[relative]:
            raise IOError(f"Source changed during copy: {relative}")

    if scan_tree(source) != (dirs, files):
        raise IOError("Source tree changed during migration; all source files retained")
    for relative, snapshot in snapshots.items():
        if metadata(source / relative) != snapshot:
            raise IOError(f"Source changed during migration: {relative}")
    print("All copied/existing destination files verified by SHA-256.")
    if keep_source:
        print("Source retained by request.")
        return
    for relative in files:
        (source / relative).unlink()
    for relative in sorted(dirs, key=lambda path: len(path.parts), reverse=True):
        (source / relative).rmdir()
    source.rmdir()
    print(f"Migration complete. Removed verified source data from {source}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env", help="Create D: directories and emit process-scoped environment JSON")
    check = sub.add_parser("check", help="Require a project path to resolve onto D:")
    check.add_argument("path")
    move = sub.add_parser("migrate", help="Migrate earlier project data to D:")
    move.add_argument("--source", type=Path, help="Specific old project directory; default LOCALAPPDATA/MagentaRTWindows")
    move.add_argument("--dry-run", action="store_true")
    move.add_argument("--keep-source", action="store_true")
    args = parser.parse_args()
    try:
        if os.name != "nt":
            raise ValueError("D:-drive storage commands require Windows")
        if args.command == "env":
            _, values = configure_storage()
            print(json.dumps(values))
        elif args.command == "check":
            d_path(args.path)
        else:
            root = data_root()
            source = args.source if args.source is not None else Path(os.environ["LOCALAPPDATA"]) / "MagentaRTWindows"
            if source.resolve().drive.lower() != "c:" or source.name.lower() not in ("magentartwindows", "mrt"):
                raise ValueError(f"Expected a specific old C: MagentaRTWindows or MRT project folder: {source}")
            migrate(source, root, keep_source=args.keep_source, dry_run=args.dry_run)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Storage error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
