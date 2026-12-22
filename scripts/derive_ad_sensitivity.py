"""Rebuild the applicability-domain sensitivity table from the primary table.

The sensitivity set is a strict row subset of the primary long-format table, so
it is derived here instead of being deposited separately. Rows are copied
verbatim rather than re-serialized: a parse-and-rewrite round trip perturbs the
final digit of the stored floats and would not reproduce the recorded hash.

Run once after placing the deposited tables in ``data/inputs/`` and before
``validate_setup.py``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

# Launched as ``python scripts/derive_ad_sensitivity.py``, Python puts this
# script's own directory on the import path rather than the repository root, so
# the repository packages are added explicitly. Sibling scripts resolve the root
# the same way; the input and output locations themselves stay in
# ``rat_kp_core/paths.py`` rather than being restated here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rat_kp_core.data import sha256_file  # noqa: E402
from rat_kp_core.paths import AD_SENSITIVITY_DATA_PATH, LONG_DATA_PATH  # noqa: E402

# Hash of the derived table as used for every ``ad_excluded`` run reported in
# the manuscript; recorded as ``dataset_sha256`` in the deposited run metadata.
AD_SENSITIVITY_SHA256 = "9df502a6fa49bf928a88d1d3b3aeaed24d48ef18f5cc35fc1918200380441469"

BOM = b"\xef\xbb\xbf"
FLAG_COLUMN = "ad_high_mw"


def _split_lines(body: bytes) -> tuple[list[bytes], bytes]:
    """Split on the file's own terminator, keeping it for the rewrite."""
    terminator = b"\r\n" if b"\r\n" in body else b"\n"
    lines = body.split(terminator)
    while lines and lines[-1] == b"":
        lines.pop()
    return lines, terminator


def derive_ad_sensitivity_bytes(raw: bytes) -> bytes:
    """Drop the applicability-domain-flagged rows, preserving every other byte."""
    bom = BOM if raw.startswith(BOM) else b""
    lines, terminator = _split_lines(raw[len(bom):])
    if not lines:
        raise ValueError("primary table is empty")

    columns = next(csv.reader([lines[0].decode("utf-8")]))
    try:
        flag = columns.index(FLAG_COLUMN)
    except ValueError:
        raise ValueError(f"{FLAG_COLUMN} column is absent from the primary table") from None

    kept = [lines[0]]
    for line in lines[1:]:
        row = next(csv.reader([line.decode("utf-8")]))
        if row[flag].strip().lower() not in ("true", "1"):
            kept.append(line)
    return bom + terminator.join(kept) + terminator


def main() -> None:
    if not LONG_DATA_PATH.exists():
        raise SystemExit(
            f"{LONG_DATA_PATH} is missing. Place the deposited tables in "
            "data/inputs/ first; see the Data-dependent reproduction section of "
            "README.md."
        )
    derived = derive_ad_sensitivity_bytes(LONG_DATA_PATH.read_bytes())
    AD_SENSITIVITY_DATA_PATH.write_bytes(derived)

    observed = sha256_file(AD_SENSITIVITY_DATA_PATH)
    rows = derived.count(b"\n") - 1
    print(f"wrote {AD_SENSITIVITY_DATA_PATH} ({rows} rows)")
    print(f"sha256 {observed}")
    if observed != AD_SENSITIVITY_SHA256:
        raise SystemExit(
            "Derived table does not match the hash recorded for the reported "
            f"ad_excluded runs ({AD_SENSITIVITY_SHA256}). The primary table in "
            "data/inputs/ is probably not the deposited file."
        )
    print("matches the hash recorded for the reported ad_excluded runs")


if __name__ == "__main__":
    main()
