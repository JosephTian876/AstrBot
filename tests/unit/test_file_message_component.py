from pathlib import Path

import pytest

from astrbot.core.message import components


@pytest.mark.asyncio
async def test_file_component_download_sanitizes_remote_name(monkeypatch, tmp_path):
    temp_dir = tmp_path / "temp"
    downloaded_paths: list[Path] = []

    async def fake_download_file(url: str, path: str) -> None:
        target = Path(path)
        assert url == "https://example.com/report"
        assert target.parent == temp_dir
        assert target.parent.exists()
        assert "\x00" not in target.name
        assert "/" not in target.name
        assert "\\" not in target.name
        assert not any(char in target.name for char in ':*?"<>|')
        target.write_bytes(b"payload")
        downloaded_paths.append(target)

    monkeypatch.setattr(components, "download_file", fake_download_file)
    monkeypatch.setattr(components, "get_astrbot_temp_path", lambda: str(temp_dir))

    component = components.File(
        name='..\\nested/evil\\report:*?"<>|\x00.pdf',
        url="https://example.com/report",
    )

    path = Path(await component.get_file())

    assert path.parent == temp_dir
    assert path.exists()
    assert path.name.startswith("fileseg_report________")
    assert path.suffix == ".pdf"
    assert downloaded_paths == [path]


@pytest.mark.asyncio
async def test_file_refresh_max_bytes_stale_path_and_pickle(monkeypatch, tmp_path):
    import pickle

    from astrbot.core.utils.io import DownloadFileHTTPError

    calls: list[str] = []

    async def fake_dl(url: str, path: str) -> None:
        calls.append(url)
        if "expired" in url:
            raise DownloadFileHTTPError("HTTP 403", status_code=403)
        Path(path).write_bytes(b"ok")

    monkeypatch.setattr(components, "download_file", fake_dl)
    monkeypatch.setattr(components, "get_astrbot_temp_path", lambda: str(tmp_path))

    async def refresh() -> str:
        return "https://example.com/fresh"

    comp = components.File(
        name="doc.txt",
        file=str(tmp_path / "gone.bin"),
        url="https://example.com/expired",
        file_size=100,
        url_refresher=refresh,
    )
    assert pickle.loads(pickle.dumps(comp))._url_refresher is None
    assert await comp.get_file(max_bytes=50) == "" and comp.file_ == "" and not calls
    assert Path(await comp.get_file()).read_bytes() == b"ok"
    assert calls == ["https://example.com/expired", "https://example.com/fresh"]


@pytest.mark.asyncio
async def test_file_todict_streaming_cap_and_failure_memoization(monkeypatch, tmp_path):
    from astrbot.core.utils.io import DownloadFileHTTPError, DownloadFileTooLargeError

    assert "file_id" not in components.File(name="a.txt").toDict()["data"]
    assert "file_id" not in components.File(name="a.txt", file_id="").toDict()["data"]
    assert (
        components.File(name="a.txt", file_id="fid1").toDict()["data"]["file_id"]
        == "fid1"
    )

    monkeypatch.setattr(components, "get_astrbot_temp_path", lambda: str(tmp_path))

    stream_calls: list[int | None] = []

    async def fake_stream_dl(
        url: str, path: str, *, max_bytes: int | None = None
    ) -> None:
        stream_calls.append(max_bytes)
        if max_bytes is not None and max_bytes < 100:
            raise DownloadFileTooLargeError("too large", max_bytes=max_bytes)
        Path(path).write_bytes(b"full")

    monkeypatch.setattr(components, "download_file", fake_stream_dl)
    stream_comp = components.File(name="big.bin", url="https://example.com/big")
    assert await stream_comp.get_file(max_bytes=50) == ""
    assert stream_comp._exceeded_max_bytes == 50
    assert await stream_comp.get_file(max_bytes=50) == ""
    assert stream_calls == [50]
    assert Path(await stream_comp.get_file()).read_bytes() == b"full"
    assert stream_calls == [50, None]

    fail_calls: list[str] = []
    refresh_calls = 0

    async def fake_fail_dl(
        url: str, path: str, *, max_bytes: int | None = None
    ) -> None:
        fail_calls.append(url)
        raise DownloadFileHTTPError("HTTP 403", status_code=403)

    async def fake_refresh() -> str | None:
        nonlocal refresh_calls
        refresh_calls += 1
        return "https://example.com/fresh-403"

    monkeypatch.setattr(components, "download_file", fake_fail_dl)
    broken = components.File(
        name="bad.bin",
        url="https://example.com/expired",
        url_refresher=fake_refresh,
    )
    with pytest.raises(DownloadFileHTTPError):
        await broken.get_file(max_bytes=1024)
    assert await broken.get_file(max_bytes=1024) == ""
    assert fail_calls == [
        "https://example.com/expired",
        "https://example.com/fresh-403",
    ]
    assert refresh_calls == 1
