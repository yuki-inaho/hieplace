"""Distribution contracts specified before archive implementation."""

import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

import pytest
import zstandard as zstd

from hieplace.archive import pack_project, unpack_archive


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    files = {
        "README.md": b"portable project\n",
        "pyproject.toml": b"[project]\nname='sample'\n",
        "src/hieplace/example.py": b"VALUE = 42\n",
        "rust/src/lib.rs": b"// Rust source\n",
        "rust/Cargo.toml": b"[package]\nname='sample'\n",
        "rust/Cargo.lock": b"# pinned\n",
        "results/measurement.json": b'{"cost": 1.25}\n',
        "data/manifest.json": json.dumps(
            {"boards": [{"name": "selected", "local_directory": "data/sources/selected"}]}
        ).encode(),
        "data/sources/selected/LICENSE": b"open license\n",
        "data/sources/unselected/large.kicad_pcb": b"not selected\n",
        "data/boards/selected.json": b"{}\n",
        "data/boards/unselected.json": b"{}\n",
        "src/hieplace/_native.so": b"machine specific\n",
        "src/hieplace/__pycache__/cached.pyc": b"cache\n",
        "rust/target/build.bin": b"build output\n",
        "evidence/core.123": b"core dump\n",
        ".venv/bin/python": b"environment\n",
        "dist/previous.tar.zst": b"prior archive\n",
    }
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return root


def read_members(path):
    with path.open("rb") as source:
        with zstd.ZstdDecompressor().stream_reader(source) as decoded:
            with tarfile.open(fileobj=decoded, mode="r|") as archive:
                return [
                    (info, archive.extractfile(info).read() if info.isfile() else b"")
                    for info in archive
                ]


def write_members(path, entries):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for info, content in entries:
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content) if info.isfile() else None)
    path.write_bytes(zstd.ZstdCompressor(level=12).compress(output.getvalue()))


def test_pack_roundtrip_preserves_payload_and_normalizes_metadata(project, tmp_path):
    output = tmp_path / "delivery.tar.zst"
    receipt = pack_project(project, output)
    entries = read_members(output)
    names = [info.name for info, _ in entries]
    assert names == sorted(names)
    assert all(name.startswith("hieplace/") for name in names)
    assert "hieplace/SHA256SUMS" in names
    assert "hieplace/src/hieplace/example.py" in names
    assert not any(
        word in name
        for name in names
        for word in (
            "unselected",
            "__pycache__",
            "_native.so",
            "target/",
            "core.123",
            ".venv",
            "previous.tar.zst",
        )
    )
    assert all(info.uid == info.gid == 0 and info.uname == info.gname == "" for info, _ in entries)
    assert all(info.mtime == 1795824000 and info.mode == 0o644 for info, _ in entries)
    assert receipt["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    restored = unpack_archive(output, tmp_path / "restored")
    root = Path(restored["root"])
    assert root == tmp_path / "restored" / "hieplace"
    assert (root / "src/hieplace/example.py").read_bytes() == b"VALUE = 42\n"
    assert restored["verified_files"] == receipt["payload_files"]


def test_pack_is_byte_identical_despite_source_mtime_changes(project, tmp_path):
    first, second = tmp_path / "one.tar.zst", tmp_path / "two.tar.zst"
    pack_project(project, first)
    for path in project.rglob("*"):
        if path.is_file():
            os.utime(path, (100, 200))
    pack_project(project, second)
    assert first.read_bytes() == second.read_bytes()


def test_unpack_accepts_legacy_prefix_but_rejects_mixed_roots(project, tmp_path):
    archive = tmp_path / "legacy.tar.zst"
    pack_project(project, archive)
    entries = read_members(archive)
    for info, _ in entries:
        info.name = info.name.replace("hieplace/", "hieplace_repro/", 1)
    write_members(archive, entries)

    result = unpack_archive(archive, tmp_path / "restored")
    assert Path(result["root"]) == tmp_path / "restored" / "hieplace_repro"
    assert result["verified_files"] == len(entries) - 1

    entries[0][0].name = entries[0][0].name.replace("hieplace_repro/", "hieplace/", 1)
    write_members(archive, entries)
    with pytest.raises(ValueError, match="different prefix"):
        unpack_archive(archive, tmp_path / "mixed")
    assert not (tmp_path / "mixed").exists()


def test_archive_itself_is_never_added(project):
    output = project / "docs" / "delivery.tar.zst"
    pack_project(project, output)
    original = output.read_bytes()
    pack_project(project, output)
    assert original == output.read_bytes()
    assert not any(info.name.endswith("delivery.tar.zst") for info, _ in read_members(output))


def test_pack_rejects_symlink_in_included_tree(project, tmp_path):
    (project / "src" / "linked.py").symlink_to(project / "README.md")
    with pytest.raises(ValueError, match="[Ss]ymlink|symbolic"):
        pack_project(project, tmp_path / "delivery.tar.zst")


def test_unpack_detects_modified_payload_without_writing_destination(project, tmp_path):
    output = tmp_path / "delivery.tar.zst"
    pack_project(project, output)
    entries = read_members(output)
    entries = [
        (info, b"changed\n" if info.name.endswith("README.md") else content)
        for info, content in entries
    ]
    write_members(output, entries)
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="[Hh]ash|SHA256|checksum"):
        unpack_archive(output, destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    "member_name",
    [
        "../escaped",
        "/absolute",
        "hieplace/../../escaped",
        "hieplace/a/../escaped",
        "other/file",
        "hieplace/a\\escaped",
    ],
)
def test_unpack_rejects_unsafe_paths(tmp_path, member_name):
    archive = tmp_path / "attack.tar.zst"
    write_members(archive, [(tarfile.TarInfo(member_name), b"untrusted")])
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="path|prefix|member"):
        unpack_archive(archive, destination)
    assert not destination.exists()


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_unpack_rejects_links(tmp_path, kind):
    info = tarfile.TarInfo("hieplace/linked")
    info.type = kind
    info.linkname = "../../outside"
    archive = tmp_path / "attack.tar.zst"
    write_members(archive, [(info, b"")])
    with pytest.raises(ValueError, match="regular|link|member"):
        unpack_archive(archive, tmp_path / "restored")


def test_unpack_rejects_unlisted_and_duplicate_members(project, tmp_path):
    archive = tmp_path / "delivery.tar.zst"
    pack_project(project, archive)
    entries = read_members(archive)
    write_members(archive, entries + [(tarfile.TarInfo("hieplace/unlisted.txt"), b"extra")])
    with pytest.raises(ValueError, match="manifest|SHA256|member"):
        unpack_archive(archive, tmp_path / "extra")
    write_members(archive, entries + [entries[-1]])
    with pytest.raises(ValueError, match="duplicate"):
        unpack_archive(archive, tmp_path / "duplicate")


def test_unpack_never_overwrites_existing_project(project, tmp_path):
    archive = tmp_path / "delivery.tar.zst"
    pack_project(project, archive)
    destination = tmp_path / "restored"
    unpack_archive(archive, destination)
    with pytest.raises(FileExistsError):
        unpack_archive(archive, destination)
    assert (destination / "hieplace/README.md").read_bytes() == b"portable project\n"


@pytest.mark.parametrize(
    "member_name", ["hieplace/C:/escaped", "hieplace/sub/C:escaped"]
)
def test_unpack_rejects_drive_paths_before_manifest_validation(tmp_path, member_name):
    archive = tmp_path / "attack.tar.zst"
    write_members(archive, [(tarfile.TarInfo(member_name), b"untrusted")])
    with pytest.raises(ValueError, match="path"):
        unpack_archive(archive, tmp_path / "restored")


def test_unpack_rejects_file_parent_collisions_before_writing(tmp_path):
    contents = {"a": b"parent", "a/b": b"child"}
    manifest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in contents.items()
    ).encode()
    contents["SHA256SUMS"] = manifest
    archive = tmp_path / "attack.tar.zst"
    write_members(
        archive,
        [(tarfile.TarInfo(f"hieplace/{name}"), data) for name, data in contents.items()],
    )
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="parent|collision"):
        unpack_archive(archive, destination)
    assert not destination.exists()
