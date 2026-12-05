"""The permitted portion of Sleep-EDF Expanded 1.0.0."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest, sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

VERSION = "1.0.0"
RELEASE_URL = f"https://physionet.org/content/sleep-edfx/{VERSION}/"
FILES_URL = f"https://physionet.org/files/sleep-edfx/{VERSION}/sleep-cassette/"
OBJECT_URL = f"https://physionet-open.s3.amazonaws.com/sleep-edfx/{VERSION}/sleep-cassette/"
COHORT = "development"
# Release-level provenance. Only the manifest below grants batch eligibility.
SUBSETS = (("Sleep Cassette", 78, 153), ("Sleep Telemetry", 22, 44))


@dataclass(frozen=True)
class Asset:
    name: str
    digest: str
    size_limit: int


@dataclass(frozen=True)
class Night:
    participant: str
    night: int
    psg: Asset
    hypnogram: Asset

    @property
    def key(self) -> str:
        return f"sleep-edfx:{VERSION}:sleep-cassette:{self.participant}:{self.night}"


def _load_nights() -> tuple[Night, ...]:
    rows = json.loads(Path(__file__).with_name("sleep_edf_development.json").read_text(encoding="utf-8"))
    allowed = {(f"SC40{i}", night) for i in range(9) for night in (1, 2)}
    if len(rows) != len(allowed) or {(row["participant"], row["night"]) for row in rows} != allowed:
        raise ValueError("outside_development")
    for row in rows:
        stem = f'{row["participant"]}{row["night"]}'
        if (row["psg"] != f"{stem}E0-PSG.edf"
                or not re.fullmatch(rf"{stem}E[A-Z0-9]-Hypnogram\.edf", row["hypnogram"])
                or not all(re.fullmatch(r"[a-f0-9]{64}", row[f"{kind}_sha256"])
                           for kind in ("psg", "hypnogram"))):
            raise ValueError("outside_development")
    return tuple(
        Night(row["participant"], row["night"],
              Asset(row["psg"], row["psg_sha256"], 512 * 1024**2),
              Asset(row["hypnogram"], row["hypnogram_sha256"], 8 * 1024**2))
        for row in rows
    )


DEVELOPMENT_NIGHTS = _load_nights()
NIGHTS_BY_KEY = {night.key: night for night in DEVELOPMENT_NIGHTS}
ASSETS = {asset.name: asset for night in DEVELOPMENT_NIGHTS for asset in (night.psg, night.hypnogram)}


def approved_night(recording: dict) -> Night | None:
    night = NIGHTS_BY_KEY.get(recording.get("source_key"))
    if (night and recording["dataset"] == "sleep_edf" and recording["cohort"] == COHORT
            and recording["participant"] == night.participant and recording["digest"] == night.psg.digest
            and recording["night"] == night.night):
        return night
    return None


def default_source() -> Path:
    return Path.home() / "mne_data" / "physionet-sleep-data"


def default_cache() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
    return base / "HypnoTrust" / "SleepEDFDevelopment"


def _regular_file(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def local_files(roots: list[Path], asset: Asset) -> list[Path]:
    """Probe only exact allowlisted names, without enumerating other recordings."""
    if ASSETS.get(asset.name) != asset:
        raise ValueError("outside_development")
    matches = {}
    for root in roots:
        for folder in (root, root / "sleep-cassette", root / "physionet-sleep-data"):
            if folder.is_symlink() or folder.is_junction():
                continue
            path = folder / asset.name
            if _regular_file(path):
                matches[path.resolve()] = path
    return list(matches)


def verified_file(paths: list[Path], asset: Asset) -> Path | None:
    for path in paths:
        if _regular_file(path) and 0 < path.stat().st_size <= asset.size_limit:
            with path.open("rb") as source:
                if file_digest(source, "sha256").hexdigest() == asset.digest:
                    return path
    return None


class _PhysioNetRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        source = req.full_url
        if not source.startswith(FILES_URL) or newurl != OBJECT_URL + source.removeprefix(FILES_URL):
            raise URLError("unexpected_download_redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(asset: Asset, target: Path) -> None:
    if ASSETS.get(asset.name) != asset or target.name != asset.name:
        raise ValueError("outside_development")
    opener = build_opener(_PhysioNetRedirect())
    deadline = monotonic() + 900
    temporary = None
    try:
        digest, size = sha256(), 0
        with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as pending:
            temporary = Path(pending.name)
            for attempt in range(3):
                headers = {"User-Agent": "HypnoTrust-Research-Studio/3"}
                if size:
                    headers["Range"] = f"bytes={size}-"
                try:
                    with opener.open(Request(FILES_URL + asset.name, headers=headers), timeout=45) as response:
                        if response.status == 206:
                            content_range = response.headers.get("Content-Range", "")
                            if not content_range.startswith(f"bytes {size}-"):
                                raise ValueError("unexpected_download_range")
                        elif size:
                            pending.seek(0)
                            pending.truncate()
                            digest, size = sha256(), 0
                        expected = int(response.headers.get("Content-Length", "0")) + size
                        while chunk := response.read1(1024 * 1024):
                            size += len(chunk)
                            if monotonic() >= deadline:
                                raise ValueError("download_timeout")
                            if size > asset.size_limit:
                                raise ValueError("upload_too_large")
                            digest.update(chunk)
                            pending.write(chunk)
                        if expected and size < expected:
                            raise ConnectionError("incomplete_download")
                    break
                except HTTPError:
                    raise
                except (URLError, OSError, HTTPException) as error:
                    if attempt == 2 or monotonic() >= deadline:
                        raise ValueError("download_interrupted") from error
        if digest.hexdigest() != asset.digest:
            raise ValueError("checksum_mismatch")
        if target.exists() or target.is_symlink():
            if verified_file([target], asset) is not None:
                return
            raise ValueError("cache_conflict")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def download_development(roots: list[Path], cache: Path, progress=None) -> list[dict]:
    cache = cache.expanduser().resolve()
    if any((folder / ".git").exists() for folder in (cache, *cache.parents)):
        raise ValueError("registry_inside_git")
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(asset):
        try:
            if verified_file(local_files([*roots, cache], asset), asset) is not None:
                status = "available"
            elif (cache / asset.name).exists() or (cache / asset.name).is_symlink():
                status = "cache_conflict"
            else:
                _download(asset, cache / asset.name)
                status = "downloaded"
        except URLError:
            status = "download_unavailable"
        except OSError:
            status = "operation_failed"
        except ValueError as error:
            status = str(error)
        return {"file": asset.name, "status": status}

    results = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for row in workers.map(fetch, ASSETS.values()):
            results.append(row)
            if progress is not None:
                progress(row)
    return results
