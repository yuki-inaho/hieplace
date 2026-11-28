"""Deterministic source distributions and checked, non-overwriting restoration.

Only the declared project surface is packaged. Byte hashes detect accidental
corruption; authenticating an archive additionally requires a trusted receipt.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile

import zstandard as zstd

_PREFIX = "hieplace"
_SUPPORTED_PREFIXES = {_PREFIX, "hieplace_repro"}
DEFAULT_ARCHIVE = Path("dist") / f"{_PREFIX}.tar.zst"
_MANIFEST = "SHA256SUMS"
_EPOCH = 1795824000  # 2026-11-28 00:00:00 UTC
_LEVEL = 12
_MAX_FILE_BYTES = 128 * 1024**2
_MAX_ARCHIVE_BYTES = 512 * 1024**2
_MAX_MEMBERS = 100_000
_DIRECTORIES = {"src", "rust", "tests", "scripts", "data", "docs", "results", "evidence"}
_ROOT_FILES = {
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".gitignore",
    "experiments.toml",
    "rust-toolchain.toml",
    "justfile",
}
_EXCLUDED_PARTS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "target",
    "build",
    "dist",
    "node_modules",
}
_BINARY_SUFFIXES = {".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib", ".o", ".a", ".rlib", ".whl", ".zst"}


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _safe_path(name: str) -> PurePosixPath:
    """Reject paths with ambiguous or unsafe spellings."""
    if any(char in name for char in ("\\", ":", "\x00", "\r", "\n", "\u2028", "\u2029")):
        raise ValueError(f"unsafe archive member path: {name!r}")
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        raise ValueError(f"unsafe archive member path: {name!r}")
    return path


def _data_selection(root: Path) -> tuple[set[str], set[str]]:
    manifest = root / "data" / "manifest.json"
    if manifest.is_symlink():
        raise ValueError("symlink is not permitted: data/manifest.json")
    if not manifest.exists():
        return set(), set()
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))["boards"]
        names, directories = set(), set()
        for entry in entries:
            name = entry["name"]
            directory = PurePosixPath(entry["local_directory"])
            if (
                not isinstance(name, str)
                or "/" in name
                or "\\" in name
                or len(directory.parts) != 3
                or directory.parts[:2] != ("data", "sources")
                or directory.parts[-1] in (".", "..")
            ):
                raise ValueError("invalid selected data source path")
            names.add(name)
            directories.add(directory.as_posix())
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "data/manifest.json must declare selected board names and local directories"
        ) from exc
    return names, directories


def _included(relative: Path, selected: set[str], source_dirs: set[str]) -> bool:
    parts = relative.parts
    if parts[0] in _ROOT_FILES and len(parts) != 1:
        return False
    if any(part in _EXCLUDED_PARTS for part in parts):
        return False
    if relative.suffix in _BINARY_SUFFIXES or re.fullmatch(r"core(?:\.\d+)?", relative.name):
        return False
    if relative.name.endswith(".core") or re.search(r"\.so(?:\.\d+)*$", relative.name):
        return False
    if parts[0] == "rust" and len(parts) > 1:
        return parts[1] == "src" or (len(parts) == 2 and parts[1] in ("Cargo.toml", "Cargo.lock"))
    if len(parts) >= 3 and parts[:2] == ("data", "sources"):
        return "/".join(parts[:3]) in source_dirs
    if len(parts) >= 3 and parts[:2] == ("data", "boards"):
        return len(parts) == 3 and relative.stem in selected and relative.suffix == ".json"
    return True


def _collect_payload(root: Path, output: Path) -> dict[str, bytes]:
    selected, source_dirs = _data_selection(root)
    payload: dict[str, bytes] = {}
    total = 0
    pending = [root / name for name in sorted(_DIRECTORIES | _ROOT_FILES, reverse=True)]
    while pending:
        path = pending.pop()
        relative = path.relative_to(root)
        if not _included(relative, selected, source_dirs) or path.absolute() == output:
            continue
        if path.is_symlink():
            raise ValueError(f"symlink is not permitted: {relative}")
        if not path.exists():
            continue
        if path.is_dir():
            pending.extend(sorted(path.iterdir(), reverse=True))
            continue
        if not path.is_file():
            raise ValueError(f"unsupported project file: {relative}")
        name = relative.as_posix()
        _safe_path(name)
        if path.stat().st_size > _MAX_FILE_BYTES:
            raise ValueError(f"included file exceeds {_MAX_FILE_BYTES} bytes: {relative}")
        data = path.read_bytes()
        total += len(data)
        if len(data) > _MAX_FILE_BYTES or total > _MAX_ARCHIVE_BYTES:
            raise ValueError("project payload exceeds configured archive size limit")
        payload[name] = data
    if not payload:
        raise ValueError("no distributable project files found")
    return payload


def pack_project(root: Path, output: Path) -> dict:
    """Create a normalized tar.zst and return its external SHA-256 receipt.

    Existing output archives may be replaced atomically, but are never inputs.
    The project files and their timestamps are not changed.
    """
    root, output = Path(root).absolute(), Path(output).absolute()
    if root.is_symlink() or output.is_symlink():
        raise ValueError("symlink project roots or outputs are not permitted")
    if not root.is_dir():
        raise ValueError("project root must be an existing directory")
    if not output.name.endswith(".tar.zst"):
        raise ValueError("output must use the .tar.zst extension")
    payload = _collect_payload(root, output)
    source_bytes = sum(map(len, payload.values()))
    manifest = "".join(f"{_digest(payload[name])}  {name}\n" for name in sorted(payload)).encode(
        "utf-8"
    )
    entries = {**payload, _MANIFEST: manifest}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name in sorted(entries):
            content = entries[name]
            info = tarfile.TarInfo(f"{_PREFIX}/{name}")
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode, info.mtime, info.size = 0o644, _EPOCH, len(content)
            archive.addfile(info, io.BytesIO(content))
    compressed = zstd.ZstdCompressor(
        level=_LEVEL, threads=0, write_checksum=True, write_content_size=True
    ).compress(buffer.getvalue())
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".hieplace-pack-", dir=output.parent)
    try:
        with os.fdopen(fd, "wb") as target:
            target.write(compressed)
        os.replace(temporary_name, output)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    return {
        "archive": str(output),
        "sha256": _digest(compressed),
        "size_bytes": len(compressed),
        "payload_files": len(payload),
        "source_bytes": source_bytes,
        "format": "tar.zst",
        "prefix": f"{_PREFIX}/",
        "compression_level": _LEVEL,
        "fixed_mtime": _EPOCH,
        "manifest_sha256": _digest(manifest),
    }


def _read_checked_payload(archive_path: Path) -> tuple[str, dict[str, bytes], bytes]:
    prefix = None
    try:
        with archive_path.open("rb") as source:
            with zstd.ZstdDecompressor().stream_reader(source, read_across_frames=True) as decoded:
                raw = decoded.read(_MAX_ARCHIVE_BYTES + 1)
        if len(raw) > _MAX_ARCHIVE_BYTES:
            raise ValueError("decompressed archive exceeds size limit")
        entries: dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
            for info in archive:
                path = _safe_path(info.name)
                if len(path.parts) < 2 or path.parts[0] not in _SUPPORTED_PREFIXES:
                    raise ValueError(f"archive member has invalid prefix: {info.name!r}")
                if prefix is None:
                    prefix = path.parts[0]
                elif path.parts[0] != prefix:
                    raise ValueError(f"archive member has a different prefix: {info.name!r}")
                relative = PurePosixPath(*path.parts[1:]).as_posix()
                if info.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
                    raise ValueError("archive members must be regular files; links are forbidden")
                if relative in entries:
                    raise ValueError(f"duplicate archive member: {relative}")
                if info.size < 0 or info.size > _MAX_FILE_BYTES:
                    raise ValueError(f"archive member exceeds size limit: {relative}")
                if len(entries) >= _MAX_MEMBERS:
                    raise ValueError("archive has too many members")
                source = archive.extractfile(info)
                if source is None:
                    raise ValueError(f"unreadable archive member: {relative}")
                content = source.read()
                if len(content) != info.size:
                    raise ValueError(f"truncated archive member: {relative}")
                entries[relative] = content
            if any(raw[archive.offset :]):
                raise ValueError("unexpected nonzero trailing archive data")
    except (zstd.ZstdError, tarfile.TarError, EOFError) as exc:
        raise ValueError(f"invalid tar.zst archive: {exc}") from exc
    for name in entries:
        for parent in PurePosixPath(name).parents:
            if parent.as_posix() in entries:
                raise ValueError(f"archive file/parent path collision: {name}")
    manifest = entries.pop(_MANIFEST, None)
    if prefix is None or manifest is None:
        raise ValueError("archive is missing SHA256SUMS manifest")
    expected: dict[str, str] = {}
    try:
        for line in manifest.decode("utf-8").splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            if match is None:
                raise ValueError("invalid SHA256SUMS manifest line")
            digest, relative = match.groups()
            _safe_path(relative)
            if relative in expected or relative == _MANIFEST:
                raise ValueError("duplicate or recursive SHA256SUMS manifest entry")
            expected[relative] = digest
    except UnicodeDecodeError as exc:
        raise ValueError("SHA256SUMS manifest must be UTF-8") from exc
    if expected.keys() != entries.keys():
        raise ValueError("SHA256SUMS manifest and archive members differ")
    for name, content in entries.items():
        if _digest(content) != expected[name]:
            raise ValueError(f"SHA256 checksum mismatch: {name}")
    return prefix, entries, manifest


def unpack_archive(archive: Path, destination: Path) -> dict:
    """Verify every payload before creating the archive's project directory.

    Existing projects and symlink destinations are refused. Payload files use
    exclusive creation and are never executed. On an I/O failure after checks,
    a partially written new destination may remain; no pre-existing project is
    changed.
    """
    archive, destination = Path(archive).absolute(), Path(destination).absolute()
    if archive.is_symlink() or destination.is_symlink():
        raise ValueError("symlink archives or destinations are not permitted")
    if destination.exists() and not destination.is_dir():
        raise ValueError("destination must be a directory")
    prefix, payload, manifest = _read_checked_payload(archive)
    target_root = destination / prefix
    if target_root.exists() or target_root.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing project: {target_root}")
    # Only after every path and checksum is verified do we create the target.
    destination.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(exist_ok=False)
    for name, content in sorted({**payload, _MANIFEST: manifest}.items()):
        target = target_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
        target.chmod(0o644)
    return {
        "destination": str(destination),
        "root": str(target_root),
        "verified_files": len(payload),
        "sha256": _digest(archive.read_bytes()),
        "manifest_sha256": _digest(manifest),
    }
