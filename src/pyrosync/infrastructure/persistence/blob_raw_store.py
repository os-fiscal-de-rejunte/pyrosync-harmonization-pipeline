"""Immutable SHA-256 raw payload archive store with path-traversal protection."""

from __future__ import annotations

import hashlib
import hmac
import os
import shutil
import uuid
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from pyrosync.domain.exceptions import BlobIntegrityError
from pyrosync.domain.ports.repositories import RawBlobStorePort

_CHUNK_SIZE = 65_536


class RawBlobStore(RawBlobStorePort):
    """Stores and verifies immutable raw API payloads under a confined root directory."""

    def __init__(self, raw_blobs_dir: Path) -> None:
        self._root = raw_blobs_dir.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(self, relative_key: str) -> Path:
        stripped = relative_key.strip()
        if not stripped or "\x00" in stripped:
            raise BlobIntegrityError("Raw blob relative_key must be non-empty without null bytes")
        has_drive_prefix = len(stripped) >= 2 and stripped[1] == ":" and stripped[0].isalpha()
        rel_path = Path(stripped)
        if (
            has_drive_prefix
            or rel_path.is_absolute()
            or rel_path.drive != ""
            or rel_path.root != ""
            or ".." in rel_path.parts
        ):
            raise BlobIntegrityError(f"Unsafe raw blob relative_key: {relative_key!r}")
        resolved = (self._root / rel_path).resolve()
        if not resolved.is_relative_to(self._root) or resolved == self._root:
            raise BlobIntegrityError(f"Raw blob key escapes root directory: {relative_key!r}")
        return resolved

    def _resolve_uri_or_key(self, uri: str) -> Path:
        if "\x00" in uri:
            raise BlobIntegrityError("Raw blob URI must not contain null bytes")
        if len(uri) >= 2 and uri[1] == ":" and uri[0].isalpha():
            candidate_path = Path(uri)
            if not candidate_path.is_absolute():
                raise BlobIntegrityError(f"Unsafe drive-relative path: {uri!r}")
            candidate = candidate_path.resolve()
        else:
            parsed = urlparse(uri)
            if parsed.scheme == "file":
                if parsed.netloc not in {"", "localhost"}:
                    raise BlobIntegrityError(f"Unsupported non-local file URI host: {uri!r}")
                candidate = Path(url2pathname(parsed.path)).resolve()
            elif parsed.scheme == "":
                candidate_path = Path(uri)
                candidate = (
                    candidate_path.resolve()
                    if candidate_path.is_absolute()
                    else self._resolve_safe_path(uri)
                )
            else:
                raise BlobIntegrityError(f"Unsupported raw blob URI scheme: {uri!r}")

        if not candidate.is_relative_to(self._root):
            raise BlobIntegrityError(f"Raw blob URI resolves outside store root: {uri!r}")
        return candidate

    def put_bytes(self, relative_key: str, data: bytes) -> tuple[str, str]:
        dest = self._resolve_safe_path(relative_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        tmp_path = dest.parent / f".tmp_{uuid.uuid4().hex}_{dest.name}"
        try:
            tmp_path.write_bytes(data)
            os.replace(tmp_path, dest)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return dest.as_uri(), digest

    def put_file(self, relative_key: str, src_path: Path) -> tuple[str, str]:
        if not src_path.is_file():
            raise BlobIntegrityError(f"Source file does not exist: {src_path}")
        dest = self._resolve_safe_path(relative_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        hasher = hashlib.sha256()
        tmp_path = dest.parent / f".tmp_{uuid.uuid4().hex}_{dest.name}"
        try:
            with src_path.open("rb") as src_f, tmp_path.open("wb") as dst_f:
                while chunk := src_f.read(_CHUNK_SIZE):
                    hasher.update(chunk)
                    dst_f.write(chunk)
                dst_f.flush()
            shutil.copystat(src_path, tmp_path)
            os.replace(tmp_path, dest)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return dest.as_uri(), hasher.hexdigest()

    def verify_checksum(self, uri: str, expected_sha256: str) -> bool:
        target = self._resolve_uri_or_key(uri)
        if not target.is_file():
            return False
        hasher = hashlib.sha256()
        with target.open("rb") as f:
            while chunk := f.read(_CHUNK_SIZE):
                hasher.update(chunk)
        return hmac.compare_digest(hasher.hexdigest().lower(), expected_sha256.strip().lower())
