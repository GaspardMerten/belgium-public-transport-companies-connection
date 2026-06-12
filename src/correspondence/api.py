"""Thin cached client for the MobilityTwin.Brussels API.

Only the handful of endpoints this project needs are exposed: per-operator GTFS
(parquet) and punctuality. Everything is cached on disk under ``cache_dir`` keyed by
operator + service day, so the Streamlit app and the tests never re-download.

Service-day resolution
----------------------
The punctuality files are anchored to a Brussels day but the API returns the file
"closest" to a timestamp; empirically, requesting noon UTC of *day + 1* lands on the
service day *day*. We fetch with that rule and then **verify** the dominant
``start_date`` inside the returned file equals the requested day, raising a clear
error if the operator has no data for that day (e.g. De Lijn beyond ~2026-04-28).
"""

from __future__ import annotations

import io
import os
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import requests

BASE_URL = "https://api.mobilitytwin.brussels"

# Operators this project supports as the "bus" side, plus SNCB (the train side).
OPERATORS = ("sncb", "de-lijn", "tec")


class MobilityTwinError(RuntimeError):
    pass


class MobilityTwinClient:
    def __init__(
        self,
        token: str | None = None,
        cache_dir: str | os.PathLike = ".cache/data",
        timeout: int = 180,
    ):
        self.token = token or os.environ.get("MOBILITYTWIN_TOKEN")
        if not self.token:
            raise MobilityTwinError(
                "No API token. Pass token=... or set MOBILITYTWIN_TOKEN."
            )
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    # -- low level -----------------------------------------------------------

    def _request(self, path: str, timestamp: int) -> bytes:
        url = f"{BASE_URL}/{path.lstrip('/')}"
        headers = {"Authorization": f"Bearer {self.token}"}
        last = None
        for attempt in range(5):
            try:
                r = requests.get(
                    url,
                    headers=headers,
                    params={"timestamp": timestamp},
                    timeout=self.timeout,
                )
                if r.status_code == 200:
                    return r.content
                last = MobilityTwinError(f"{path} -> HTTP {r.status_code}")
                if r.status_code in (401, 403, 404):
                    raise last  # not worth retrying
            except (requests.RequestException, MobilityTwinError) as e:
                last = e
            time.sleep(2**attempt)
        raise MobilityTwinError(f"Failed to GET {path}: {last}")

    @staticmethod
    def _resolve_timestamp(day: date) -> int:
        """Noon UTC of the following day -> lands on service day ``day``."""
        dt = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(
            hours=36
        )
        return int(dt.timestamp())

    # -- punctuality ---------------------------------------------------------

    def punctuality(self, operator: str, day: date, verify: bool = True) -> Path:
        """Return a local path to the punctuality parquet for ``operator``/``day``."""
        out = self.cache / operator / f"punctuality_{day.isoformat()}.parquet"
        if not out.exists():
            content = self._request(f"{operator}/punctuality", self._resolve_timestamp(day))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(content)
        if verify:
            self._verify_day(out, day, operator)
        return out

    @staticmethod
    def _verify_day(path: Path, day: date, operator: str) -> None:
        want = day.strftime("%Y%m%d")
        top = (
            pl.read_parquet(path, columns=["start_date"])
            .get_column("start_date")
            .value_counts(sort=True)
        )
        if top.height == 0:
            raise MobilityTwinError(f"{operator}: empty punctuality for {day}")
        got = top.row(0)[0]
        if got != want:
            path.unlink(missing_ok=True)  # don't cache a wrong-day file
            raise MobilityTwinError(
                f"{operator}: no punctuality for {day} "
                f"(API returned data for {got}). The operator likely has no "
                f"realtime data on that date."
            )

    # -- gtfs ----------------------------------------------------------------

    def gtfs(self, operator: str, day: date) -> Path:
        """Return a local directory of extracted GTFS parquet files."""
        out = self.cache / operator / f"gtfs_{day.isoformat()}"
        marker = out / "_OK"
        if not marker.exists():
            content = self._request(
                f"{operator}/gtfs-parquet", self._resolve_timestamp(day)
            )
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                z.extractall(out)
            marker.write_text("ok")
        return out


def parse_day(value) -> date:
    if isinstance(value, date):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value), "%Y-%m-%d").date()
