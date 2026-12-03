"""The pictures a store-owned canvas holds: stored, served and swept by content hash.

A canvas artifact keeps its images in ``<slug>/assets/<sha256>.<ext>``. The name is the
SHA-256 of the bytes, so the same picture added twice is one file, and a canvas document
(the current one or any kept version) refers to it as ``assets/<name>``. A name is never
rewritten, so an old version keeps showing its picture.

An asset is deleted only by :func:`sweep_canvas_assets`, and only when neither the current
document nor any kept version names it and it is older than a grace period, so a picture
uploaded a moment before its canvas is saved is not collected under the save.

Each function here is an ``ArtifactStore`` method: the class binds it by name.

Instance fields read: ``_lock``, ``_owner_only``.
Instance fields written: none.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kiro_crew import platform_compat
from kiro_crew.artifact_store.images import _sniff_image_dimensions
from kiro_crew.artifact_store.model import (
    ArtifactError,
    ArtifactNotFoundError,
    ArtifactValidationError,
)
from kiro_crew.artifact_store.rules import _validate_slug
from kiro_crew.artifacts_disk import (
    _VERSION_FILE_RE,
    _fence_refusal,
    _owner_only_tmp_opener,
    _write_tmp_then_publish,
)
from kiro_crew.messaging.raster import SNIFF_BYTES, sniff_raster_mime

if TYPE_CHECKING:
    from kiro_crew.artifacts import ArtifactStore

logger = logging.getLogger("kiro_crew.artifacts")

#: One picture's size limit, in bytes.
MAX_CANVAS_ASSET_BYTES = 10 * 1024 * 1024

#: How long an unreferenced asset is left alone, in seconds.
ASSET_SWEEP_GRACE_SECONDS = 24 * 60 * 60

#: The pictures a canvas may hold. SVG is markup, not a raster, and is refused.
_ASSET_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}
_EXT_MIME = {ext: mime for mime, ext in _ASSET_EXT.items()}

#: A stored asset's name: 64 hex digits and one of the allowed extensions, compared whole with fullmatch.
ASSET_NAME_RE = re.compile(r"[0-9a-f]{64}\.(?:png|jpg|webp|gif)")

#: How a canvas document names an asset.
_REFERENCE_RE = re.compile(r"assets/([0-9a-f]{64}\.(?:png|jpg|webp|gif))")

ASSETS_DIR = "assets"


def _canvas_dir(store: ArtifactStore, slug: str) -> Path:
    """The directory of a store-owned canvas; raises when *slug* is anything else."""
    slug = _validate_slug(slug)
    meta = store._load_meta(slug)
    if meta.kind != "canvas":
        raise ArtifactValidationError(f"artifact {slug!r} is not a canvas")
    if meta.source_path and not meta.source_copy_only:
        raise ArtifactValidationError(
            f"canvas {slug!r} is linked to a file; images for a linked canvas are not supported yet"
        )
    return store._artifact_dir(slug)


def add_canvas_asset(self: ArtifactStore, slug: str, data: bytes) -> dict[str, Any]:
    """Store *data* as a picture of canvas *slug*; return how a document names it.

    The type comes from the bytes, never from what the caller declared. Raises
    :class:`ArtifactValidationError` for an empty or oversized file, anything that is
    not a PNG, JPEG, WebP or GIF, or an artifact that is not a store-owned canvas.
    """
    if not data:
        raise ArtifactValidationError("image is empty")
    if len(data) > MAX_CANVAS_ASSET_BYTES:
        raise ArtifactValidationError(f"image exceeds {MAX_CANVAS_ASSET_BYTES} bytes ({len(data)})")
    mime = sniff_raster_mime(data[:SNIFF_BYTES])
    if mime not in _ASSET_EXT:
        raise ArtifactValidationError("image must be a PNG, JPEG, WebP or GIF file")
    ext = _ASSET_EXT[mime]
    name = f"{hashlib.sha256(data).hexdigest()}.{ext}"
    with self._lock:
        adir = _canvas_dir(self, slug)
        assets = adir / ASSETS_DIR
        target = assets / name
        if reason := _fence_refusal(Path(os.path.realpath(target)), "write"):
            raise ArtifactError(reason)
        try:
            assets.mkdir(mode=0o700, exist_ok=True)
            with platform_compat.pinned_directory(adir) as parent:
                with parent.child(ASSETS_DIR):
                    if self._owner_only and not platform_compat.IS_POSIX:
                        platform_compat.restrict_dir_to_owner(assets)
                    # Publish through the unresolved parent: a link must be refused,
                    # not canonicalised into another canvas's directory. Publishing
                    # identical bytes also renews the grace period without a by-name touch.
                    _write_tmp_then_publish(
                        target,
                        lambda fh: fh.write(data),
                        "wb",
                        opener=_owner_only_tmp_opener if self._owner_only else None,
                    )
        except OSError as exc:
            raise ArtifactValidationError(f"cannot store canvas image: {exc}") from exc
    width, height = _sniff_image_dimensions(data, mime)
    return {
        "name": name,
        "file": f"{ASSETS_DIR}/{name}",
        "mime": mime,
        "width": width,
        "height": height,
    }


def read_canvas_asset(self: ArtifactStore, slug: str, name: str) -> tuple[bytes, str]:
    """Return ``(bytes, mime)`` of asset *name*, including for a historical canvas.

    The current kind may differ from a retained canvas version's kind. Raises
    :class:`ArtifactNotFoundError` for a name that is not a stored asset's own form
    (so a path never reaches the filesystem), a missing file, or an artifact that is
    not store-owned.
    """
    if not ASSET_NAME_RE.fullmatch(name or ""):
        raise ArtifactNotFoundError("no such image")
    with self._lock:
        try:
            slug = _validate_slug(slug)
            meta = self._load_meta(slug)
        except ArtifactValidationError as exc:
            raise ArtifactNotFoundError(str(exc)) from None
        if meta.source_path and not meta.source_copy_only:
            raise ArtifactNotFoundError("no such image")
        path = self._artifact_dir(slug) / ASSETS_DIR / name
        if not path.exists():
            raise ArtifactNotFoundError("no such image")
    # Read outside the lock, as read_image_bytes does: a picture can be megabytes.
    return self._read_image_asset_bytes(path), _EXT_MIME[name.rsplit(".", 1)[1]]


def _strings_of(node: object) -> list[str]:
    """Every string value and key nested in a parsed JSON document."""
    found: list[str] = []
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def _referenced_assets(store: ArtifactStore, adir: Path) -> set[str]:
    """Every asset name the current document or a kept version holds.

    Each document is parsed as JSON and every decoded string is searched, so an
    escaped path such as ``assets\\/<hash>.png`` still counts. Reads through the
    store's pinned reader; an unreadable or refused document or invalid JSON raises
    rather than guessing which assets it might name.
    """
    documents = [adir / "current.html"]
    versions = adir / "versions"
    if versions.is_dir():
        documents += [f for f in versions.iterdir() if _VERSION_FILE_RE.fullmatch(f.name)]
    found: set[str] = set()
    for doc in documents:
        raw = store._read_text(doc)
        if not raw.strip():
            continue  # a canvas created empty names nothing
        for text in _strings_of(json.loads(raw)):
            found.update(_REFERENCE_RE.findall(text))
    return found


def sweep_canvas_assets(
    self: ArtifactStore, slug: str, *, grace_seconds: float = ASSET_SWEEP_GRACE_SECONDS
) -> int:
    """Delete assets of canvas *slug* that no kept document names; return how many.

    Does nothing for an artifact that is not a canvas. A read error on any document
    cancels the sweep, since that document might name the asset.
    """
    with self._lock:
        return self._sweep_canvas_assets_locked(slug, grace_seconds)


def _sweep_canvas_assets_locked(
    self: ArtifactStore, slug: str, grace_seconds: float = ASSET_SWEEP_GRACE_SECONDS
) -> int:
    """:func:`sweep_canvas_assets` for a caller that already holds the store lock.

    The lock is not reentrant, so a write path that prunes versions under it calls this.
    """
    slug = _validate_slug(slug)
    if self._load_meta(slug).kind != "canvas":
        return 0
    adir = self._artifact_dir(slug)
    assets = adir / ASSETS_DIR
    try:
        keep = _referenced_assets(self, adir)
    except (ArtifactError, OSError, ValueError, RecursionError) as exc:
        # RecursionError: a document nested too deep for json.loads must not fail the save.
        logger.warning("canvas asset sweep skipped for %s: %s", slug, exc)
        return 0
    cutoff = time.time() - grace_seconds
    removed = 0
    try:
        with platform_compat.pinned_directory(adir) as parent:
            with parent.child(ASSETS_DIR) as pinned:
                for name in pinned.names():
                    if not ASSET_NAME_RE.fullmatch(name) or name in keep or pinned.is_link(name):
                        continue
                    try:
                        info = pinned._lstat(name)
                        if info is None or info.st_mtime > cutoff:
                            continue
                        pinned.unlink(name)
                        removed += 1
                    except OSError as exc:
                        logger.warning("canvas asset sweep failed for %s: %s", assets / name, exc)
    except FileNotFoundError:
        pass  # A canvas with no uploaded pictures has no assets directory.
    except OSError as exc:
        logger.warning("canvas asset sweep skipped for %s: %s", slug, exc)
    return removed
