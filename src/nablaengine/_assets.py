"""Lazy stdlib-only resolver and downloader for externalized NablaEngine binary assets.

Large static binaries (benchmark corpora, MuJoCo Warp reference files, robot reference states and STL meshes,
stage-14 MPC controls) live in a private HuggingFace dataset repo instead of Git HEAD, pinned by commit revision
and SHA256 in ``assets.sha256``.

Lookup order for ``find(rel_path)`` / ``resolve(rel_path)``:
  1. Source checkout: ``<checkout>/<rel_path>`` (covers ``--in-place`` checkouts and pre-externalization SHAs).
  2. ``$DK_ASSETS_DIR/<rel_path>`` (explicit offline/cluster cache directory).
  3. ``$SCRATCH/nablaengine-assets/<rel_path>`` (when ``$SCRATCH`` is set, e.g. CSCS Clariden / EPFL Lyra).
  4. User cache: ``$XDG_CACHE_HOME/nablaengine/assets/<rel_path>`` (default ``~/.cache/nablaengine/assets``).
  5. Lazy download from HuggingFace (unless ``$DK_ASSETS_OFFLINE=1``), verified against ``assets.sha256`` and
     atomically extracted into the active cache root.

Authentication for the private dataset uses ``$HF_TOKEN`` / ``$HUGGING_FACE_HUB_TOKEN`` or the token file saved
by ``hf auth login`` (``$HF_HOME/token`` or ``~/.cache/huggingface/token``).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from nablaengine import _paths
from nablaengine import config

DEFAULT_REPO = "squarerootminusone/NablaEngine-assets"
DEFAULT_REVISION = "55b9a168d700819135b390c37aa1337aace9eb1c"

# Pack name -> (archive filename, sha256, size_bytes, relative-path prefixes owned by the pack)
_DEFAULT_PACKS = {
    "benchmarks-data": (
        "benchmarks-data-v1.tar.gz",
        "ae15317bc536bfae4a53855d56193c537b50189dd6243e8da4534bc96cc89224",
        39590878,
        ("benchmarks/data/",),
    ),
    "fixtures-ref": (
        "fixtures-ref-v1.tar.gz",
        "52032d0802504d960e2bb69d7f346b0345452973e20c060c47092abaf7f91d7d",
        10167950,
        ("fixtures/mjlab/mjw317_", "fixtures/robots/"),
    ),
    "parity-data14": (
        "parity-data14-v1.tar.gz",
        "570e245eabc3f754b57c9145180acc0152ae56db521036c67cac9099ad8c7966",
        1672497,
        ("parity/data/data14/",),
    ),
}

_ARCHIVE_TO_PACK = {v[0]: k for k, v in _DEFAULT_PACKS.items()}


def load_manifest():
    """Return ``(repo, revision, packs)`` from ``<checkout>/assets.sha256`` if present, else built-in defaults."""
    repo, rev = DEFAULT_REPO, DEFAULT_REVISION
    packs = {k: list(v) for k, v in _DEFAULT_PACKS.items()}
    mf = _paths.CHECKOUT / "assets.sha256"
    if mf.is_file():
        for raw in mf.read_text().splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                body = line[1:].strip()
                if body.startswith("repo:"):
                    repo = body.split(":", 1)[1].strip()
                elif body.startswith("revision:"):
                    rev = body.split(":", 1)[1].strip()
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1] in _ARCHIVE_TO_PACK:
                packs[_ARCHIVE_TO_PACK[parts[1]]][1] = parts[0]
    repo = config.env.get("DK_ASSETS_REPO") or repo
    rev = config.env.get("DK_ASSETS_REVISION") or rev
    return repo, rev, {k: tuple(v) for k, v in packs.items()}


def _user_cache_dir():
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "nablaengine" / "assets"


def search_roots():
    """Ordered candidate asset roots (deduplicated)."""
    roots = [_paths.CHECKOUT]
    if config.env.get("DK_ASSETS_DIR"):
        roots.append(Path(config.env["DK_ASSETS_DIR"]).expanduser())
    if os.environ.get("SCRATCH"):
        roots.append(Path(os.environ["SCRATCH"]).expanduser() / "nablaengine-assets")
    roots.append(_user_cache_dir())
    out, seen = [], set()
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def download_root():
    """Destination directory for automatic downloads (never writes into the git checkout)."""
    if config.env.get("DK_ASSETS_DIR"):
        return Path(config.env["DK_ASSETS_DIR"]).expanduser()
    if os.environ.get("SCRATCH"):
        cand = Path(os.environ["SCRATCH"]).expanduser() / "nablaengine-assets"
        if cand.is_dir():
            return cand
    return _user_cache_dir()


def pack_for_path(rel_path):
    """Infer the owning pack name for a repo-relative path, or None."""
    rel = str(rel_path).replace("\\", "/").lstrip("/")
    _, _, packs = load_manifest()
    for name, (_, _, _, prefixes) in packs.items():
        if any(rel.startswith(p) for p in prefixes):
            return name
    return None


def _hf_token():
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    candidates = []
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]).expanduser() / "token")
    candidates.append(Path.home() / ".cache" / "huggingface" / "token")
    candidates.append(Path.home() / ".huggingface" / "token")
    for p in candidates:
        if p.is_file():
            tok = p.read_text().strip()
            if tok:
                return tok
    return None


def _offline():
    return config.env.get("DK_ASSETS_OFFLINE", "").strip() not in ("", "0", "false", "False")


def _marker_path(dest, archive):
    return Path(dest) / ".nablaengine-assets" / f"{archive}.sha256"


def _download_file(url, dst, expected_sha256, token=None):
    headers = {"User-Agent": "nablaengine-assets/1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
    except urllib.error.HTTPError as e:
        dst.unlink(missing_ok=True)
        hint = ""
        if e.code in (401, 403, 404):
            hint = (
                " (private HuggingFace dataset: run `hf auth login` or set $HF_TOKEN, "
                "or point $DK_ASSETS_DIR to an offline cache)"
            )
        raise RuntimeError(f"failed to download {url}: HTTP {e.code}{hint}") from e
    except Exception:
        dst.unlink(missing_ok=True)
        raise
    got = h.hexdigest()
    if got != expected_sha256:
        dst.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {url}: got {got}, expected {expected_sha256}")


def _extract_atomic(tgz_path, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    extracted = []
    with tarfile.open(tgz_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        for m in members:
            rel = Path(m.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"refusing unsafe tar member path: {m.name!r}")
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".asset.", dir=out.parent)
            try:
                with os.fdopen(fd, "wb") as fout, tf.extractfile(m) as fin:
                    shutil.copyfileobj(fin, fout, 1 << 20)
                os.replace(tmp_name, out)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise
            extracted.append(m.name)
    return extracted


def fetch_pack(pack, dest=None, force=False, quiet=False):
    """Ensure ``pack`` is unpacked in ``dest`` (default ``download_root()``); returns ``(dest, files_or_None)``."""
    repo, rev, packs = load_manifest()
    if pack not in packs:
        raise ValueError(f"unknown asset pack {pack!r} (valid: {', '.join(packs)})")
    archive, sha256, size_bytes, _ = packs[pack]
    dest = Path(dest) if dest is not None else download_root()
    marker = _marker_path(dest, archive)
    if not force and marker.is_file() and marker.read_text().strip() == sha256:
        return dest, None
    if _offline():
        raise FileNotFoundError(
            f"asset pack {pack!r} not found locally and DK_ASSETS_OFFLINE=1 is set "
            f"(pre-populate with `python tools/fetch_assets.py --dest $SCRATCH/nablaengine-assets`)"
        )
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{archive}"
    token = _hf_token()
    if not quiet:
        print(f"[nablaengine] fetching asset pack {pack} ({size_bytes / 1e6:.1f} MB) -> {dest}", file=sys.stderr)
    fd, tmp_tgz = tempfile.mkstemp(prefix=f".{archive}.", dir=dest)
    os.close(fd)
    tmp_path = Path(tmp_tgz)
    try:
        _download_file(url, tmp_path, sha256, token=token)
        files = _extract_atomic(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(sha256 + "\n")
    return dest, files


def find(rel_path):
    """Return the first existing ``Path`` for ``rel_path`` across ``search_roots()``, else ``None``."""
    rel = str(rel_path).replace("\\", "/").lstrip("/")
    for root in search_roots():
        cand = root / rel
        if cand.is_file():
            return cand
    return None


def find_dir(rel_dir):
    """Return the first existing directory ``Path`` for ``rel_dir`` containing files, else ``None``."""
    rel = str(rel_dir).replace("\\", "/").lstrip("/")
    for root in search_roots():
        cand = root / rel
        if cand.is_dir() and any(cand.iterdir()):
            return cand
    return None


def resolve(rel_path, pack=None, download=True):
    """Resolve ``rel_path`` to an existing file, lazily downloading its owning pack if needed.

    Returns the existing ``Path`` if found (or downloaded), else ``<checkout>/<rel_path>`` when ``download=False``
    or no pack owns ``rel_path``.
    """
    hit = find(rel_path)
    if hit is not None:
        return hit
    rel = str(rel_path).replace("\\", "/").lstrip("/")
    pack = pack or pack_for_path(rel)
    if download and pack is not None and not _offline():
        dest, _ = fetch_pack(pack)
        cand = dest / rel
        if cand.is_file():
            return cand
    return _paths.CHECKOUT / rel


def ensure_in_place(rel_path, pack=None):
    """Ensure ``<checkout>/<rel_path>`` exists (symlinking from cache when checkout is writable).

    Used for assets loaded via relative XML paths by MuJoCo (e.g. ``fixtures/robots/n1/meshes/*.stl``).
    """
    rel = str(rel_path).replace("\\", "/").lstrip("/")
    in_tree = _paths.CHECKOUT / rel
    if in_tree.is_file():
        return in_tree
    resolved = resolve(rel, pack=pack)
    if resolved.is_file() and resolved != in_tree:
        try:
            in_tree.parent.mkdir(parents=True, exist_ok=True)
            if not in_tree.exists():
                in_tree.symlink_to(resolved)
                return in_tree
        except OSError:
            pass
    return resolved


def ensure_dir(rel_dir, pack, probe_file=None):
    """Return a directory containing ``rel_dir`` (lazily fetching ``pack`` if ``probe_file`` is missing)."""
    rel = str(rel_dir).replace("\\", "/").lstrip("/")
    if probe_file:
        hit = find(f"{rel}/{probe_file}")
        if hit is not None:
            return hit.parent
        resolved = resolve(f"{rel}/{probe_file}", pack=pack)
        if resolved.is_file():
            return resolved.parent
    else:
        for root in search_roots():
            cand = root / rel
            if cand.is_dir() and any(cand.iterdir()):
                return cand
        if not _offline():
            dest, _ = fetch_pack(pack)
            cand = dest / rel
            if cand.is_dir():
                return cand
    return _paths.CHECKOUT / rel
