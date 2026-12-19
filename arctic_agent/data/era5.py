"""ERA5 wind and wave loaders via the Copernicus CDS API.

The request builder is a pure, offline-testable function: it maps the study
window and NWP bounding box onto the CDS parameter dictionary. The loader
submits those requests through the ``cdsapi`` client, which is an optional
dependency and can itself be injected for testing.

Atmospheric 10 m winds and the ocean-wave significant height live on different
grids and have different GRIB step types. Since the November 2024 CDS update,
a NetCDF conversion that yields multiple files is delivered as a ZIP, so the two
groups are requested separately and ``download_format`` is set to "unarchived".
Each request therefore returns a single NetCDF file. Two daily analysis times
(00:00 and 12:00 UTC) keep the retrieval tractable while capturing the regime.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import DataConfig
from .sources import ERA5_SINGLE_LEVELS

# Atmospheric instantaneous fields share a grid and step type.
WIND_VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]
# The wave field uses the separate ocean-wave grid and is requested on its own.
WAVE_VARIABLES = [
    "significant_height_of_combined_wind_waves_and_swell",
]


def build_era5_request(
    year: int, config: DataConfig, variables: list[str]
) -> dict:
    """Construct a single-file CDS request for one group over the NWP box."""
    region = config.region
    return {
        "product_type": ["reanalysis"],
        "variable": list(variables),
        "year": str(year),
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": ["00:00", "12:00"],
        # CDS area order is North, West, South, East.
        "area": [
            region.lat_max,
            region.lon_min,
            region.lat_min,
            region.lon_max,
        ],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


class ERA5Loader:
    def __init__(self, config: DataConfig, client=None):
        self._config = config
        self._client = client
        self._dir = config.subdir("era5")

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import cdsapi
        except ImportError as exc:
            raise RuntimeError(
                "Downloading ERA5 requires the optional 'cdsapi' package "
                "(pip install 'cdsapi>=0.7.7') and a CDS API key."
            ) from exc
        return cdsapi.Client(url=self._config.cds_url, key=self._config.cds_key)

    @staticmethod
    def _is_valid_netcdf(target: Path) -> bool:
        """Check the file header without requiring the netCDF4 package."""
        if not target.exists() or target.stat().st_size == 0:
            return False
        with open(target, "rb") as handle:
            header = handle.read(4)
        if header.startswith(b"PK"):
            raise RuntimeError(
                f"{target} was returned as a ZIP rather than a single NetCDF. "
                "Keep wind and wave variables in separate requests."
            )
        return header.startswith(b"\x89HDF") or header.startswith(b"CDF")

    def wind_path(self, year: int) -> Path:
        return self._dir / f"era5_nwp_wind_{year}.nc"

    def wave_path(self, year: int) -> Path:
        return self._dir / f"era5_nwp_wave_{year}.nc"

    def _retrieve_one(
        self, year: int, variables: list[str], target: Path, force: bool
    ) -> Path:
        if target.exists() and not force:
            if self._is_valid_netcdf(target):
                return target
            target.unlink()
        request = build_era5_request(year, self._config, variables)
        self._get_client().retrieve(
            ERA5_SINGLE_LEVELS.base_url, request, str(target)
        )
        if not self._is_valid_netcdf(target):
            size = target.stat().st_size if target.exists() else 0
            with open(target, "rb") as handle:
                header = handle.read(16)
            target.unlink(missing_ok=True)
            raise RuntimeError(
                f"ERA5 download for {year}/{target.stem} was not a valid "
                f"NetCDF file (size={size}, header={header!r}). Configure "
                "HTTPS_PROXY or switch networks, then rerun."
            )
        return target

    def download_year(self, year: int, force: bool = False) -> list[Path]:
        return [
            self._retrieve_one(
                year, WIND_VARIABLES, self.wind_path(year), force
            ),
            self._retrieve_one(
                year, WAVE_VARIABLES, self.wave_path(year), force
            ),
        ]

    def _plan_jobs(self, years=None) -> list[tuple]:
        if years is None:
            years = range(
                self._config.start_year, self._config.end_year + 1
            )
        jobs = []
        for year in years:
            jobs.append((year, WIND_VARIABLES, self.wind_path(year)))
            jobs.append((year, WAVE_VARIABLES, self.wave_path(year)))
        return jobs

    def _run_job(self, job: tuple, force: bool) -> Path:
        year, variables, target = job
        return self._retrieve_one(year, variables, target, force)

    def download_concurrent(
        self,
        max_workers: int = 1,
        force: bool = False,
        years=None,
    ) -> tuple[list[Path], list[tuple]]:
        """Submit jobs through a thread pool.

        Under the current CDS protection measures, the ERA5 single-level
        dataset allows only one in-flight request per user and rejects extra
        jobs with "Maximum number queued requests ... request data
        sequentially", so the default is a single worker. Use
        :meth:`download_sequential` for the recommended path; this method is
        retained for datasets that still permit parallel requests.
        """
        jobs = self._plan_jobs(years)
        done: list[Path] = []
        failures: list[tuple] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(self._run_job, job, force): job for job in jobs
            }
            for future in as_completed(futures):
                job = futures[future]
                try:
                    target = future.result()
                    done.append(target)
                    print(f"      [ok] {Path(job[2]).name}")
                except Exception as exc:  # surface, then keep the other jobs alive
                    failures.append((job, exc))
                    print(f"      [failed] {Path(job[2]).name}: {exc}")
        return done, failures

    def _cancel_orphan_jobs(self) -> int:
        """Cancel non-terminal jobs left on the server by interrupted runs.

        A client that exits while a request is accepted or running does not
        cancel the server-side job, and such orphans hold the single available
        slot for this dataset. This lists the account's jobs and deletes the
        non-terminal ones so the queue slot is released.
        """
        import json
        import urllib.error
        import urllib.request

        root = self._config.cds_url.rstrip("/")
        headers = {"PRIVATE-TOKEN": self._config.cds_key}
        try:
            listing = json.load(
                urllib.request.urlopen(
                    urllib.request.Request(
                        root + "/retrieve/v1/jobs?limit=100", headers=headers
                    )
                )
            )
        except Exception:
            return 0

        cancelled = 0
        for job in listing.get("jobs", []):
            if job.get("status") not in ("accepted", "running", "queued",
                                         "pending"):
                continue
            request = urllib.request.Request(
                root + "/retrieve/v1/jobs/" + job["jobID"],
                method="DELETE",
                headers=headers,
            )
            try:
                urllib.request.urlopen(request)
                cancelled += 1
            except urllib.error.HTTPError:
                pass
        return cancelled

    def _run_with_retry(
        self,
        job: tuple,
        force: bool,
        max_attempts: int,
        wait_seconds: int,
    ) -> Path:
        year, variables, target = job
        for attempt in range(1, max_attempts + 1):
            try:
                return self._retrieve_one(year, variables, target, force)
            except Exception as exc:
                if attempt == max_attempts:
                    raise
                message = str(exc).lower()
                if "queued" in message or "maximum number" in message:
                    purged = self._cancel_orphan_jobs()
                    if purged:
                        print(f"      cancelled {purged} orphan job(s) "
                              "left by earlier runs")
                print(
                    f"      retry {attempt}/{max_attempts} for "
                    f"{Path(target).name} in {wait_seconds}s ({exc})"
                )
                time.sleep(wait_seconds)

    def download_sequential(
        self,
        force: bool = False,
        years=None,
        max_attempts: int = 5,
        wait_seconds: int = 30,
    ) -> tuple[list[Path], list[tuple]]:
        """Process one request at a time, retrying transient failures.

        This matches the CDS requirement that the ERA5 single-level dataset be
        requested sequentially. Each job is cached when its file is already
        valid, and transient queue rejections, connection resets or broken
        object-store writes are retried in place before the job is recorded as a
        failure, so an interrupted run can simply be rerun.
        """
        jobs = self._plan_jobs(years)
        done: list[Path] = []
        failures: list[tuple] = []
        total = len(jobs)
        for index, job in enumerate(jobs, start=1):
            name = Path(job[2]).name
            try:
                target = self._run_with_retry(
                    job, force, max_attempts, wait_seconds
                )
                done.append(target)
                print(f"      [{index}/{total}] ok {name}")
            except Exception as exc:
                failures.append((job, exc))
                print(f"      [{index}/{total}] failed {name}: {exc}")
        return done, failures

    def download_study_window(self, force: bool = False) -> list[Path]:
        paths = []
        for year in range(self._config.start_year, self._config.end_year + 1):
            paths.extend(self.download_year(year, force=force))
        return paths
