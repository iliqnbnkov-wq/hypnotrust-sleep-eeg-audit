from datetime import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request

import edfio
import pytest

from hypnotrust.studio import development, sleep_edf
from hypnotrust.studio.report import build_report
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.signal_io import synthetic_edf
from hypnotrust.studio.sleep_edf import Asset, Night


def test_catalog_is_complete_and_excludes_locked_records():
    nights = sleep_edf.DEVELOPMENT_NIGHTS
    assert {(row.participant, row.night) for row in nights} == {
        (f"SC40{i}", night) for i in range(9) for night in (1, 2)
    }
    assert len(sleep_edf.ASSETS) == 36
    assert all(len(a.digest) == 64 for a in sleep_edf.ASSETS.values())
    redirect = sleep_edf._PhysioNetRedirect()
    name = nights[0].psg.name
    request = Request(sleep_edf.FILES_URL + name)
    assert redirect.redirect_request(request, None, 302, "", {}, sleep_edf.OBJECT_URL + name)
    with pytest.raises(URLError, match="unexpected_download_redirect"):
        redirect.redirect_request(request, None, 302, "", {}, sleep_edf.OBJECT_URL + "SC4091E0-PSG.edf")


def _synthetic_catalog(root: Path, monkeypatch):
    fixtures = []
    for n in (1, 2):
        psg = root / f"SC400{n}E0-PSG.edf"
        psg.write_bytes(synthetic_edf(n - 1).getvalue())
        hyp = root / f"SC400{n}EC-Hypnogram.edf"
        edfio.Edf([], starttime=time(), annotations=[
            edfio.EdfAnnotation(0, 360, "Sleep stage 2"),
        ]).write(hyp)
        assets = [Asset(path.name, sha256(path.read_bytes()).hexdigest(), 4 * 1024**2) for path in (psg, hyp)]
        fixtures.append(Night("SC400", n, *assets))
    monkeypatch.setattr(development, "DEVELOPMENT_NIGHTS", tuple(fixtures))
    monkeypatch.setattr(sleep_edf, "ASSETS", {a.name: a for n in fixtures for a in (n.psg, n.hypnogram)})
    monkeypatch.setitem(sleep_edf.NIGHTS_BY_KEY, fixtures[0].key, fixtures[0])
    monkeypatch.setitem(sleep_edf.NIGHTS_BY_KEY, fixtures[1].key, fixtures[1])
    return fixtures


def test_identity_idempotence_and_authorized_batch(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    fixtures = _synthetic_catalog(root, monkeypatch)
    registry = Registry(tmp_path / "store")
    blocked = root / "SC4091E0-PSG.edf"
    blocked.write_bytes(b"synthetic blocked fixture")
    opened = Path.open

    def protected(path, *args, **kwargs):
        assert path != blocked
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", protected)
    first = development.import_development(registry, [root])
    second = development.import_development(registry, [root])
    assert [row["recording_status"] for row in first] == ["imported", "imported"]
    assert [row["annotation_status"] for row in first] == ["imported", "imported"]
    assert [row["recording_status"] for row in second] == ["already_imported", "already_imported"]
    assert [row["annotation_status"] for row in second] == ["already_imported", "already_imported"]
    assert [r["id"] for r in registry.participants()] == ["SC400"]
    assert {rec["source_key"] for rec in registry.recordings()} == {n.key for n in fixtures}

    manual = registry.register("R1")
    payload = synthetic_edf()
    buffer = bytearray(payload.getvalue())
    buffer[176:184] = b"00.00.01"
    # HT-SCI-002 F008: an uncatalogued Sleep-EDF name is rejected before parsing.
    with pytest.raises(ValueError, match="outside_development"):
        registry.import_recording(manual, "SC4011E0-PSG.edf", BytesIO(buffer), "sleep_edf")
    # A manual local recording must still be excluded from the development batch.
    manual_id = registry.import_recording(manual, "R1-night.edf", BytesIO(buffer), "local")
    output = development.batch_analyze(registry, "quality", seconds=60)
    assert [row["status"] for row in output] == ["complete", "complete"]
    assert not registry.latest(manual_id)
    again = development.batch_analyze(registry, "quality", seconds=60)
    assert [row["status"] for row in again] == ["already_analyzed", "already_analyzed"]
    states = development.inventory(registry, [root])
    assert sum(row["verified_hypnogram"] for row in states) == 2
    # HT-SCI-002 F002 computes coverage from merged measured intervals; compare within float tolerance.
    assert all(row["quality"] == "partial" and row["quality_coverage"] == pytest.approx(60 / 360) for row in states)
    recording = next(rec for rec in registry.recordings() if rec["source_key"] == fixtures[0].key)
    assert build_report(registry, recording)["recording"]["source_key"] == fixtures[0].key


def test_wrong_checksums_do_not_create_empty_participants(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    fixtures = _synthetic_catalog(root, monkeypatch)
    for night in fixtures:
        (root / night.psg.name).write_bytes(b"invalid")
    registry = Registry(tmp_path / "store")
    statuses = development.import_development(registry, [root])
    assert all(row["recording_status"] == "checksum_mismatch" for row in statuses)
    assert registry.participants() == []
    assert registry.recordings() == []


def test_download_resumes_after_partial_response(tmp_path, monkeypatch):
    content = b"synthetic download payload"
    name = "SC4001E0-PSG.edf"
    asset = Asset(name, sha256(content).hexdigest(), 100)
    monkeypatch.setitem(sleep_edf.ASSETS, name, asset)

    class Response:
        def __init__(self, chunks, status, headers):
            self.chunks, self.status, self.headers = iter(chunks), status, headers

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read1(self, _):
            chunk = next(self.chunks, b"")
            if isinstance(chunk, Exception):
                raise chunk
            return chunk

    class Opener:
        def open(self, request, timeout):
            start = request.get_header("Range")
            if start is None:
                return Response([content[:9], TimeoutError()], 200, {"Content-Length": str(len(content))})
            assert start == "bytes=9-"
            return Response([content[9:]], 206, {
                "Content-Length": str(len(content) - 9),
                "Content-Range": f"bytes 9-{len(content) - 1}/{len(content)}",
            })

    monkeypatch.setattr(sleep_edf, "build_opener", lambda _: Opener())
    target = tmp_path / name
    sleep_edf._download(asset, target)
    assert target.read_bytes() == content
    assert list(tmp_path.iterdir()) == [target]
