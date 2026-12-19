"""Download one or more NSIDC sea-ice concentration years via directory discovery.

The generic :meth:`NSIDCLoader.download_concentration_range` builds each file
name from a year-to-satellite map. When that map is stale or when the remote
archive contains gaps, a guessed name can return HTTP 404 and abort the run.
This script instead lists the real daily directory for each requested year and
downloads only the files that actually exist, so missing days are skipped rather
than treated as failures.

The download is concurrent and idempotent. Files already present locally are
kept, and every transfer is written atomically through a ``.part`` temporary
file. The NOAA HTTPS tree is public, so no Earthdata account is required.

Usage
-----
    python download_nsidc_year.py --year 2026
    python download_nsidc_year.py --year 2025 2026 --workers 16
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import httpx  # noqa: E402

from arctic_agent.data import DataConfig  # noqa: E402
from arctic_agent.data.nsidc import (  # noqa: E402
    NSIDCLoader,
    list_remote_filenames,
)
from arctic_agent.data.sources import SEA_ICE_CONC  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", nargs="+", type=int, required=True,
                        help="Calendar year(s) to download.")
    parser.add_argument("--workers", type=int, default=16,
                        help="Parallel download connections.")
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def _download_one(
    base_url: str,
    year: int,
    filename: str,
    dest: pathlib.Path,
    retries: int,
) -> str:
    """Download a single file; return ``cached`` or ``downloaded``."""
    if dest.exists():
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{base_url}/{year}/{filename}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(follow_redirects=True,
                              timeout=httpx.Timeout(60.0, connect=30.0)) as client:
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    with open(tmp, "wb") as handle:
                        for chunk in response.iter_bytes(chunk_size=64 * 1024):
                            if chunk:
                                handle.write(chunk)
            tmp.replace(dest)
            return "downloaded"
        except httpx.HTTPError as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def main() -> None:
    args = parse_args()
    config = DataConfig()
    loader = NSIDCLoader(config)
    conc_dir = config.subdir("nsidc/concentration")

    jobs: list[tuple[int, str, pathlib.Path]] = []
    for year in sorted(set(args.year)):
        remote = list_remote_filenames(year)
        if not remote:
            print(f"  year {year}: no remote files found; skipping")
            continue
        for ymd, filename in sorted(remote.items()):
            dest = conc_dir / filename
            jobs.append((year, filename, dest))
        print(f"  year {year}: {len(remote)} remote daily files")

    total = len(jobs)
    print(f"  total files to consider: {total} ({args.workers} workers)")

    done = 0
    downloaded = 0
    cached = 0
    lock = threading.Lock()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(_download_one, SEA_ICE_CONC.base_url, year, filename,
                        dest, args.retries)
            for year, filename, dest in jobs
        ]
        for future in as_completed(futures):
            status = future.result()
            with lock:
                done += 1
                if status == "downloaded":
                    downloaded += 1
                else:
                    cached += 1
                if done % 20 == 0 or done == total:
                    elapsed = time.monotonic() - start
                    print(f"  progress {done}/{total} "
                          f"({downloaded} downloaded, {cached} cached) "
                          f"in {elapsed:.0f}s")

    print(f"  complete: {downloaded} downloaded, {cached} already present")


if __name__ == "__main__":
    main()
