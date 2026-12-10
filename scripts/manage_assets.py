#!/usr/bin/env python3
"""Download, verify and connect pinned assets without importing model code."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO / "config/reproducibility/assets_manifest.json"
CHUNK_SIZE = 8 * 1024 * 1024


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {".", ".."} for part in path.parts)
        or "\\" in value
        or ":" in value
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError(f"Unsafe relative path: {value!r}")
    return path


def asset_path(root: Path, name: str) -> Path:
    # Existing files may be read through a symlink (e.g. a linked model folder); see writable().
    return root / relative_path(name)


def writable(root: Path, dest: Path) -> Path:
    """New files are written only inside the asset root, never through a link out of it."""
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Missing asset in a linked folder: {dest}; complete it at the link target")
    return dest


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != "trex.assets.v1":
        raise ValueError("Unsupported asset manifest schema")
    components = manifest.get("components")
    if not isinstance(components, dict) or not components:
        raise ValueError("Manifest has no components")
    seen = set()
    for name, component in components.items():
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
            raise ValueError(f"Invalid component name: {name}")
        if not component.get("files"):
            raise ValueError(f"Component has no files: {name}")
        members = set()
        for entry in component["files"]:
            relative_path(entry["path"])
            if entry["path"] in seen:
                raise ValueError(f"Duplicate asset path: {entry['path']}")
            seen.add(entry["path"])
            if type(entry["size"]) is not int or entry["size"] < 0:
                raise ValueError("Asset size must be a nonnegative integer")
            if not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]):
                raise ValueError("Invalid SHA256")
            if "archive_member" in entry:
                member = entry["archive_member"]
                relative_path(member)
                if member in members or not component.get("archive_url"):
                    raise ValueError("Duplicate archive member or missing archive URL")
                members.add(member)
    return manifest


def selected_components(manifest: dict, names: list[str] | None) -> dict:
    all_components = manifest["components"]
    names = list(dict.fromkeys(names or all_components))
    unknown = set(names) - set(all_components)
    if unknown:
        raise ValueError(f"Unknown components: {', '.join(sorted(unknown))}")
    return {name: all_components[name] for name in names}


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def check_file(path: Path, entry: dict, *, size_only: bool = False) -> None:
    if not path.is_file():
        raise ValueError(f"Missing asset: {path}")
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Size mismatch: {path}")
    if not size_only and digest_file(path) != entry["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path}")


def verify(root: Path, components: dict, *, size_only: bool = False) -> None:
    errors = []
    for name, component in components.items():
        for entry in component["files"]:
            try:
                check_file(asset_path(root, entry["path"]), entry, size_only=size_only)
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        print(f"Checked {name}: {len(component['files'])} files", flush=True)
    if errors:
        raise ValueError("Asset verification failed:\n" + "\n".join(errors))
    print(
        "Sizes verified (content not hashed)."
        if size_only
        else "All SHA256 hashes verified.",
        flush=True,
    )


def install_stream(stream, dest: Path, entry: dict) -> None:
    """Commit a complete verified file; refuse replacement, including races."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".trex-asset-", dir=dest.parent)
    temporary = Path(temporary)
    try:
        digest = hashlib.sha256()
        size = 0
        with os.fdopen(fd, "wb") as out:
            for block in iter(lambda: stream.read(CHUNK_SIZE), b""):
                size += len(block)
                if size > entry["size"]:
                    raise ValueError(f"Download exceeds expected size: {entry['path']}")
                digest.update(block)
                out.write(block)
        if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Downloaded bytes do not match manifest: {entry['path']}")
        # link() is atomic and refuses to replace a concurrently created file.
        os.link(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)


def open_url(url: str):
    parsed = urllib.parse.urlsplit(url)
    local_test = parsed.scheme == "http" and parsed.hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }
    if (
        (parsed.scheme != "https" and not local_test)
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Downloads require HTTPS (HTTP loopback is allowed for tests)")
    return urllib.request.urlopen(url, timeout=120)


def fetch_archive(root: Path, url: str, entries: list[dict]) -> None:
    wanted = {entry["archive_member"]: entry for entry in entries}
    with closing(open_url(url)) as response, tarfile.open(
        fileobj=response, mode="r|*"
    ) as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name not in wanted:
                continue
            entry = wanted.pop(name)
            if not member.isfile() or member.size != entry["size"]:
                raise ValueError(f"Invalid archive member: {name}")
            with closing(archive.extractfile(member)) as stream:
                install_stream(stream, writable(root, asset_path(root, entry["path"])), entry)
            print(f"Downloaded {entry['path']}", flush=True)
            if not wanted:
                break
    if wanted:
        raise ValueError(f"Archive missing declared members: {', '.join(wanted)}")


def fetch(
    root: Path, components: dict, *, base_url: str | None, source_dir: Path | None
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    # Check every existing file before transferring any missing ones.
    for component in components.values():
        for entry in component["files"]:
            dest = asset_path(root, entry["path"])
            if dest.exists() or dest.is_symlink():
                check_file(dest, entry)
    for component in components.values():
        archived = []
        for entry in component["files"]:
            dest = asset_path(root, entry["path"])
            if dest.exists():
                continue
            if "text" in entry:
                stream = io.BytesIO(entry["text"].encode())
            elif source_dir is not None:
                stream = asset_path(source_dir, entry["path"]).open("rb")
            elif base_url:
                stream = open_url(
                    base_url.rstrip("/")
                    + "/"
                    + urllib.parse.quote(entry["path"], safe="/")
                )
            elif "archive_member" in entry:
                archived.append(entry)
                continue
            elif entry.get("url"):
                stream = open_url(entry["url"])
            else:
                raise ValueError(f"No download source for {entry['path']}")
            with closing(stream):
                install_stream(stream, writable(root, dest), entry)
            print(f"Downloaded {entry['path']}", flush=True)
        if archived:
            fetch_archive(root, component["archive_url"], archived)
    print(
        "Fetch complete; every existing and downloaded file passed SHA256 verification.",
        flush=True,
    )


def import_zip(root: Path, archive_path: Path, components: dict) -> None:
    """Import only manifest-declared regular files from an asset ZIP (see build-zip)."""
    with zipfile.ZipFile(archive_path) as archive:
        members = {}
        for info in archive.infolist():
            name = info.filename.rstrip("/")
            relative_path(name)
            if name == "T-REX-assets" and info.is_dir():
                continue
            if not name.startswith("T-REX-assets/"):
                raise ValueError(f"Unexpected ZIP root: {info.filename}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"ZIP symlinks are not accepted: {info.filename}")
            if name in members:
                raise ValueError(f"Duplicate ZIP member: {name}")
            members[name] = info
        entries = [entry for c in components.values() for entry in c["files"]]
        for entry in entries:
            name = "T-REX-assets/" + entry["path"]
            info = members.get(name)
            if info is None or info.is_dir() or info.file_size != entry["size"]:
                raise ValueError(f"Missing or invalid ZIP asset: {entry['path']}")
            dest = asset_path(root, entry["path"])
            if dest.exists() or dest.is_symlink():
                check_file(dest, entry)
        for entry in entries:
            dest = asset_path(root, entry["path"])
            if dest.exists():
                continue
            with archive.open(members["T-REX-assets/" + entry["path"]]) as source:
                install_stream(source, writable(root, dest), entry)
            print(f"Imported {entry['path']}", flush=True)
    print("ZIP import complete; all selected file hashes verified.", flush=True)


def configure(
    root: Path,
    manifest: dict,
    complexa: Path,
    community: Path,
    env_out: Path,
) -> None:
    """Connect asset files to existing backend checkouts; no environment installs."""
    required = ["af2", "proteinmpnn", "targets"]
    # Complexa checkpoints (Complexa search modes) and the Qwen snapshot (local Qwen
    # profiles) are optional: each is connected when all its files are present, so an
    # interrupted download does not block setup without that component.
    def installed(name):
        return all(asset_path(root, e["path"]).exists() or asset_path(root, e["path"]).is_symlink()
                   for e in manifest["components"][name]["files"])
    with_qwen = installed("qwen")
    optional = [name for name in ("complexa", "qwen", "qwen4")
                if name in manifest["components"] and installed(name)]
    components = selected_components(manifest, required + optional)
    for path in (complexa, community):
        if not path.is_dir():
            raise ValueError(f"Backend checkout does not exist: {path}")
    verify(root, components)
    links = {}
    for name, component in components.items():
        for entry in component["files"]:
            source = asset_path(root, entry["path"])
            basename = source.name
            destinations = []
            if name == "complexa" and basename.endswith(".ckpt"):
                destinations = [complexa / "ckpts" / basename]
            elif name == "af2" and (basename.endswith(".npz") or basename == "LICENSE"):
                destinations = [
                    repo / "community_models/ckpts/AF2" / basename
                    for repo in (complexa, community)
                ]
            elif name == "proteinmpnn" and basename.endswith(".pt"):
                folder = ("soluble_model_weights" if source.parent.name == "soluble_model_weights"
                          else "vanilla_model_weights")
                destinations = [
                    repo
                    / "community_models/ProteinMPNN"
                    / folder
                    / basename
                    for repo in (complexa, community)
                ]
            for dest in destinations:
                if dest.exists() or dest.is_symlink():
                    check_file(dest, entry)
                else:
                    if not any(
                        dest.parent.resolve().is_relative_to(checkout)
                        for checkout in (complexa, community)
                    ):
                        raise ValueError(
                            f"Backend asset destination escapes checkouts: {dest}"
                        )
                    links[dest] = source
    if env_out in links:
        raise ValueError("Environment file conflicts with an asset link")
    values = {
        "TREX_REPO_ROOT": REPO,
        "TREX_ASSET_ROOT": root,
        "TREX_TARGET_ASSET_ROOT": root / "targets",
        "TREX_COMPLEXA_REPO": complexa,
        "TREX_LEGACY_COMPLEXA_REPO": community,
    }
    if with_qwen:
        values["TREX_QWEN_MODEL_PATH"] = root / "checkpoints/Qwen3.6-27B-FP8"
        values["TREX_MODEL_MANIFEST"] = REPO / "config/trex/qwen3_6_27b_fp8_model_manifest.json"
    content = "# Asset paths only; configure backend executables separately.\n"
    content += (
        "\n".join(
            f"export {key}={shlex.quote(str(value))}" for key, value in values.items()
        )
        + "\n"
    )
    if env_out.exists() or env_out.is_symlink():
        if (
            env_out.is_symlink()
            or not env_out.is_file()
            or env_out.read_text() != content
        ):
            raise ValueError(f"Refusing to overwrite environment file: {env_out}")
    created = []
    try:
        for dest, source in links.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(source)
            created.append(dest)
        if not env_out.exists():
            env_out.parent.mkdir(parents=True, exist_ok=True)
            with env_out.open("x") as stream:
                created.append(env_out)
                stream.write(content)
    except OSError:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    print(f"Created {len(links)} asset links. Environment: {env_out}")
    print(
        "Backend Python environments, binaries and the LLM server still require installation."
    )


def build_zip(root: Path, components: dict, out: Path, *, manifest_path: Path) -> dict:
    """Write a mirror ZIP of a verified asset folder (for import-zip): sorted members, fixed timestamps."""
    verify(root, components)
    entries = sorted((e for c in components.values() for e in c["files"]), key=lambda e: e["path"])
    sums = "".join(f"{e['sha256']}  {e['path']}\n" for e in entries).encode()
    extra = [("SHA256SUMS", sums), ("manifest.json", manifest_path.read_bytes())]
    if out.exists():
        raise ValueError(f"Refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    def info(name):
        member = zipfile.ZipInfo("T-REX-assets/" + name, date_time=(1980, 1, 1, 0, 0, 0))
        member.external_attr = (stat.S_IFREG | 0o644) << 16
        member.compress_type = zipfile.ZIP_DEFLATED
        return member
    with zipfile.ZipFile(partial, "w", allowZip64=True, compresslevel=1) as archive:
        for name, data in extra:
            archive.writestr(info(name), data)
        for entry in entries:
            with asset_path(root, entry["path"]).open("rb") as source, \
                    archive.open(info(entry["path"]), "w", force_zip64=True) as target:
                for block in iter(lambda: source.read(CHUNK_SIZE), b""):
                    target.write(block)
    partial.rename(out)
    return {"filename": out.name, "size": out.stat().st_size, "sha256": digest_file(out),
            "manifest_files": len(entries), "total_archive_files": len(entries) + len(extra)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("list", "fetch", "verify", "configure", "import-zip", "build-zip"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        if command != "list":
            sub.add_argument("--root", type=Path, required=True)
        if command != "configure":
            sub.add_argument(
                "--component",
                action="append",
                help="Repeat to select components; default: all",
            )
        if command == "verify":
            sub.add_argument(
                "--size-only",
                action="store_true",
                help="Fast presence/size check; does not verify content",
            )
        if command == "fetch":
            sources = sub.add_mutually_exclusive_group()
            sources.add_argument(
                "--base-url",
                help="Published mirror root, preferably pinned to a release revision",
            )
            sources.add_argument(
                "--source-dir",
                type=Path,
                help="Copy from a local portable asset bundle",
            )
        if command == "import-zip":
            sub.add_argument("--archive", type=Path, required=True)
        if command == "build-zip":
            sub.add_argument("--out", type=Path, required=True)
        if command == "configure":
            sub.add_argument("--complexa-repo", type=Path, required=True)
            sub.add_argument("--community-repo", type=Path, required=True)
            sub.add_argument("--env-out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        components = selected_components(manifest, getattr(args, "component", None))
        if args.command == "list":
            for name, component in components.items():
                size = sum(f["size"] for f in component["files"])
                print(
                    f"{name:12s} {len(component['files']):3d} files {size / 1e9:8.3f} GB  {component.get('license', '')}"
                )
            print(manifest.get("scope", ""))
        elif args.command == "fetch":
            fetch(
                args.root.resolve(),
                components,
                base_url=args.base_url,
                source_dir=args.source_dir,
            )
        elif args.command == "import-zip":
            import_zip(args.root.resolve(), args.archive, components)
        elif args.command == "build-zip":
            print(json.dumps(build_zip(
                args.root.resolve(), components, args.out.absolute(), manifest_path=args.manifest), indent=1))
        elif args.command == "verify":
            verify(args.root.resolve(), components, size_only=args.size_only)
        else:
            configure(
                args.root.resolve(),
                manifest,
                args.complexa_repo.resolve(),
                args.community_repo.resolve(),
                args.env_out.absolute(),
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        tarfile.TarError,
        zipfile.BadZipFile,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Asset setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
