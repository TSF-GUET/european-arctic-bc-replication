"""Inspect the structure and date coverage of every downloaded HAIS zip.

The script only reads each archive's central directory (file names and sizes),
so it runs quickly even though the zips hold several gigabytes. It reports the
number of data files, the first and last file names, and the total uncompressed
size, which lets us verify the schema and the 2020/2021 boundary.
"""

from __future__ import annotations

import pathlib
import zipfile

SOURCE = pathlib.Path(r"C:\Users\Administrator\Downloads\Compressed")


def main() -> None:
    zips = sorted(SOURCE.glob("*.zip"), key=lambda p: p.stem)
    for archive_path in zips:
        with zipfile.ZipFile(archive_path) as archive:
            data = [
                info for info in archive.infolist()
                if info.filename.lower().endswith((".parquet", ".csv", ".csv.gz"))
            ]
            names = sorted(info.filename for info in data)
            total_mb = sum(info.file_size for info in data) / (1024 ** 2)
            first = names[0] if names else "-"
            last = names[-1] if names else "-"
            print(f"\n{archive_path.name}")
            print(f"  data files : {len(data)}")
            print(f"  first      : {first}")
            print(f"  last       : {last}")
            print(f"  raw size MB: {total_mb:,.0f}")


if __name__ == "__main__":
    main()
