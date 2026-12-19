"""Reusable HTTP downloader with Earthdata authentication and local caching.

The downloader streams files into the configured data root, skips files that
already exist, retries transient failures and writes atomically through a
temporary file so an interrupted run never leaves a corrupt half-file. The
underlying ``httpx`` client can be injected, which lets unit tests replace the
network with a mock without touching this code.
"""

from __future__ import annotations

import time
from pathlib import Path

import httpx

from .config import DataConfig


class DownloadError(RuntimeError):
    pass


class Downloader:
    def __init__(
        self,
        config: DataConfig,
        client: httpx.Client | None = None,
        retries: int = 3,
        backoff: float = 1.5,
    ):
        self._config = config
        self._retries = retries
        self._backoff = backoff
        if client is not None:
            self._client = client
        else:
            auth = (
                httpx.BasicAuth(
                    config.earthdata_username, config.earthdata_password
                )
                if config.has_earthdata()
                else None
            )
            self._client = httpx.Client(
                auth=auth,
                follow_redirects=True,
                timeout=httpx.Timeout(60.0, connect=30.0),
            )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "Downloader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def download(
        self, url: str, dest: Path, force: bool = False
    ) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and not force:
            return dest

        last_error: Exception | None = None
        for attempt in range(1, self._retries + 1):
            try:
                self._stream_to_file(url, dest)
                return dest
            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response.status_code == 401:
                    raise DownloadError(
                        "Earthdata authentication failed (401). Set "
                        "EARTHDATA_USERNAME and EARTHDATA_PASSWORD to a valid "
                        "free Earthdata Login account."
                    ) from exc
            except httpx.HTTPError as exc:
                last_error = exc
            if attempt < self._retries:
                time.sleep(self._backoff * attempt)

        raise DownloadError(f"Failed to download {url}: {last_error}")

    def _stream_to_file(self, url: str, dest: Path) -> None:
        tmp = dest.with_suffix(dest.suffix + ".part")
        with self._client.stream("GET", url) as response:
            response.raise_for_status()
            with open(tmp, "wb") as handle:
                for chunk in response.iter_bytes(chunk_size=64 * 1024):
                    if chunk:
                        handle.write(chunk)
        tmp.replace(dest)
