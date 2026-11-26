"""
FreeStyle Libre CGM adapter and shared reading normalization.

--------------------------------------------------------------------------
Libre (Abbott) — no public OAuth exists for third parties, so this uses the
same unofficial LibreLinkUp API the broader diabetes open-source community
uses (the same API LibreLinkUp's own companion app calls). This DOES mean
the patient's LibreView email + password are sent to Abbott's servers to
log in on their behalf — there is currently no other way for a third-party
app to read Libre data. The password itself is used once for that login
call and is never stored; only the session token LibreLinkUp returns is
saved. This is explicitly NOT an Abbott-sanctioned integration: it can
break without notice if Abbott changes their private API, and sits in a
ToS gray area — fine to ship in a capstone/demo, worth replacing with the
official LibreView partner API (apply directly to Abbott) before any real
production use.
--------------------------------------------------------------------------
"""
import hashlib
import json
import logging
import math
import os
import random
import re
from urllib.parse import urlparse
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import pandas as pd

import db

DeviceType = Literal["libre"]
logger = logging.getLogger("madhujay.cgm_adapters")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class LibreAPIError(RuntimeError):
    """Safe, user-facing error from the unofficial LibreLinkUp API."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class UnifiedReading(dict):
    """Common shape every adapter returns, e.g.:
    {"mgdl": 128, "trend": "steady", "timestamp": "...", "source": "libre", "demo": True}
    """


class BaseCGMAdapter(ABC):
    device_type: DeviceType

    @abstractmethod
    def get_latest(self, patient_id: str) -> UnifiedReading: ...

    def _demo_reading(self, patient_id: str) -> UnifiedReading:
        """Replays the last row of an uploaded demo trace when no real token exists."""
        candidates = sorted(DATA_DIR.glob("ad*_*.csv"))
        fpath = DATA_DIR / f"{patient_id}.csv"
        if not fpath.exists() and candidates:
            fpath = candidates[0]
        if not fpath.exists():
            mgdl = round(100 + random.uniform(-15, 15), 1)
            return UnifiedReading(mgdl=mgdl, trend="steady", timestamp=datetime.now(timezone.utc).isoformat(),
                                   source=self.device_type, demo=True)
        df = pd.read_csv(fpath)
        row = df.iloc[random.randint(0, len(df) - 1)]
        prev = df.iloc[max(0, row.name - 1)]
        delta = row["CGM"] - prev["CGM"]
        trend = "rising" if delta > 3 else "falling" if delta < -3 else "steady"
        return UnifiedReading(
            mgdl=round(float(row["CGM"]), 1),
            trend=trend,
            timestamp=datetime.now(timezone.utc).isoformat(),
            source=self.device_type,
            demo=True,
        )

    def get_history(self, patient_id: str, hours: int = 24) -> list[UnifiedReading]:
        """Base implementation always returns demo history — real adapters
        override this and fall back to calling super().get_history() on any
        failure, so a broken/expired connection degrades to demo data
        instead of an empty chart."""
        return self._demo_history(patient_id, hours)

    def _demo_history(self, patient_id: str, hours: int = 24) -> list[UnifiedReading]:
        """
        Replays an uploaded UVA/Padova trace as a synthetic 'last N hours'
        series ending at the current moment, so the demo chart looks like a
        live day even with no real connection. Real point spacing/values
        come straight from the uploaded simulator data — only the
        timestamps are synthetic (shifted to end 'now').
        """
        candidates = sorted(DATA_DIR.glob("ad*_*.csv"))
        fpath = DATA_DIR / f"{patient_id}.csv"
        if not fpath.exists() and candidates:
            fpath = candidates[0]
        if not fpath.exists():
            return []
        df = pd.read_csv(fpath)
        n_points = min(len(df), hours * 20)  # ~3min sampling in the source data
        df = df.tail(n_points).reset_index(drop=True)
        now = datetime.now(timezone.utc)
        span_minutes = hours * 60
        step = span_minutes / max(1, len(df) - 1)
        points = []
        for i, row in df.iterrows():
            ts = now - timedelta(minutes=span_minutes - i * step)
            points.append(UnifiedReading(mgdl=round(float(row["CGM"]), 1),
                                         timestamp=ts.isoformat(), source=self.device_type, demo=True))
        return points


# =============================================================== LIBRE ===
class LibreAdapter(BaseCGMAdapter):
    device_type: DeviceType = "libre"

    def __init__(self):
        # Reuse the configured regional API base for login and later reads.
        configured_base_url = os.getenv("LIBRE_API_BASE", "").strip()
        if configured_base_url:
            self.base_url = self._validate_base_url(configured_base_url)
            return
        region = (
            os.getenv("LIBRELINKUP_REGION") or os.getenv("LIBRE_REGION", "")
        ).strip()
        if region:
            if not re.fullmatch(r"[a-z0-9-]+", region, re.IGNORECASE):
                raise LibreAPIError("Libre API region configuration is invalid")
            self.base_url = f"https://api-{region.lower()}.libreview.io"
        else:
            self.base_url = os.getenv(
                "LIBRE_API_BASE", "https://api-ap.libreview.io"
            )

    @staticmethod
    def _validate_base_url(value: str) -> str:
        value = value.strip().rstrip("/")
        parsed = urlparse(value)
        hostname = parsed.hostname or ""
        supported_host = (
            hostname in {"api.libreview.io", "api.libreview.ru"}
            or re.fullmatch(r"api-[a-z0-9-]+\.libreview\.io", hostname)
        )
        if parsed.scheme != "https" or not supported_host or parsed.port not in (None, 443):
            raise LibreAPIError("Libre API region configuration is invalid")
        return value

    def _connection_base_url(self, connection: dict) -> str:
        """Return the validated regional host persisted with a CGM connection."""
        configured_url = connection.get("libre_api_base_url") or self.base_url
        return self._validate_base_url(configured_url)

    def _candidate_hosts(self, region: str | None = None) -> list[str]:
        configured_region = (
            os.getenv("LIBRELINKUP_REGION") or os.getenv("LIBRE_REGION", "")
        ).strip()
        candidates = [self.base_url]
        for candidate_region in (configured_region, region):
            if candidate_region:
                if not re.fullmatch(r"[a-z0-9-]+", candidate_region, re.IGNORECASE):
                    raise LibreAPIError("Libre API region configuration is invalid")
                candidates.append(f"https://api-{candidate_region.lower()}.libreview.io")
        result = []
        for candidate in candidates:
            candidate = self._validate_base_url(candidate)
            if candidate not in result:
                result.append(candidate)
        return result

    @staticmethod
    def _headers(account_id_hash: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
            "version": "4.16.0",
            "product": "llu.android",
        }
        if account_id_hash:
            headers["Account-Id"] = account_id_hash
        return headers

    @staticmethod
    def _response_payload(response) -> dict:
        try:
            payload = response.json()
        except ValueError:
            return {}
        return payload if isinstance(payload, dict) else {}

    @classmethod
    def _safe_response_text(cls, response) -> str:
        """Serialize Abbott error JSON with credentials and identifiers redacted."""
        try:
            payload = response.json()
        except ValueError:
            return f"<non-JSON response omitted; {len(response.text)} characters>"

        def redact(value):
            if isinstance(value, dict):
                redacted = {}
                for key, item in value.items():
                    normalized_key = re.sub(r"[^a-z]", "", key.lower())
                    sensitive = any(
                        marker in normalized_key
                        for marker in (
                            "account", "auth", "email", "name", "patient",
                            "password", "session", "ticket", "token", "user",
                        )
                    )
                    redacted[key] = "[REDACTED]" if sensitive else redact(item)
                return redacted
            if isinstance(value, list):
                return [redact(item) for item in value]
            return value

        return json.dumps(redact(payload), ensure_ascii=True)[:2000]

    @classmethod
    def _login_response_diagnostic(cls, response) -> dict:
        """Return response structure only; never emit tokens or account identifiers."""
        payload = cls._response_payload(response)
        data = payload.get("data")
        data = data if isinstance(data, dict) else {}
        ticket = data.get("authTicket")
        ticket = ticket if isinstance(ticket, dict) else {}
        user = data.get("user")
        user = user if isinstance(user, dict) else {}
        step = data.get("step")
        step = step if isinstance(step, dict) else {}
        return {
            "http_status": response.status_code,
            "top_level_keys": sorted(payload.keys()),
            "data_keys": sorted(data.keys()),
            "redirect": bool(data.get("redirect")),
            "region": cls._region_from_payload(payload),
            "step_type": step.get("type"),
            "auth_ticket_present": bool(ticket.get("token")),
            "account_id_present": bool(user.get("id")),
        }

    @staticmethod
    def _region_from_payload(payload: dict) -> str | None:
        data = payload.get("data")
        region = data.get("region") if isinstance(data, dict) else None
        return region.strip() if isinstance(region, str) and region.strip() else None

    @staticmethod
    def _raise_response_error(response, action: str) -> None:
        response_text = LibreAdapter._safe_response_text(response)
        if response.status_code == 401:
            raise LibreAPIError(
                "LibreLinkUp rejected the saved session (HTTP 401). Session credentials "
                "are not stored; reconnect Libre with your LibreView email and password. "
                f"Response: {response_text}",
                401,
            )
        if response.status_code == 403:
            raise LibreAPIError(
                "LibreLinkUp rejected this connection (HTTP 403). "
                "Confirm the account can sign in to LibreLinkUp and view shared "
                "readings, and set LIBRELINKUP_REGION to the account's region "
                f"(for example AP for India) before retrying. Response: {response_text}",
                403,
            )
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            retry_message = (
                f" Retry after {retry_after} seconds."
                if retry_after and retry_after.isdigit()
                else " Wait before trying again."
            )
            raise LibreAPIError(
                "LibreLinkUp rate limit reached (HTTP 429)." + retry_message
                + f" Response: {response_text}",
                429,
            )
        raise LibreAPIError(
            f"LibreLinkUp could not {action} (HTTP {response.status_code}). "
            f"Try again later. Response: {response_text}",
            response.status_code,
        )

    def login(self, patient_id: str, email: str, password: str) -> dict:
        """Run the login flow and log traceback plus redacted Abbott error data."""
        try:
            return self._login(patient_id, email, password)
        except Exception as exc:
            logger.exception("LibreLinkUp connection failed")
            response = getattr(exc, "response", None)
            if response is not None:
                logger.error(
                    "LibreLinkUp error response: %s",
                    self._safe_response_text(response),
                )
            raise

    def _login(self, patient_id: str, email: str, password: str) -> dict:
        """Called once, from /api/device/libre/connect. The password is used
        for this single login request and is never written to the database —
        only the resulting session token is."""
        import httpx
        headers = self._headers()
        payload = None
        last_response = None
        hosts = self._candidate_hosts()
        for host in hosts:
            resp = httpx.post(
                f"{host}/llu/auth/login",
                json={"email": email, "password": password},
                headers=headers,
                timeout=15,
            )
            last_response = resp
            candidate_payload = self._response_payload(resp)
            region = self._region_from_payload(candidate_payload)
            is_redirect = bool(
                isinstance(candidate_payload.get("data"), dict)
                and candidate_payload["data"].get("redirect")
            )
            if resp.is_success and not is_redirect:
                payload = candidate_payload
                self.base_url = host
                break
            if region:
                for regional_host in self._candidate_hosts(region):
                    if regional_host == host:
                        continue
                    regional_resp = httpx.post(
                        f"{regional_host}/llu/auth/login",
                        json={"email": email, "password": password},
                        headers=headers,
                        timeout=15,
                    )
                    last_response = regional_resp
                    if regional_resp.is_success:
                        payload = self._response_payload(regional_resp)
                        self.base_url = regional_host
                        if regional_host not in hosts:
                            hosts.append(regional_host)
                        break
                if payload is not None:
                    break
        print(
            "ABBOTT LOGIN RESPONSE:",
            self._login_response_diagnostic(last_response),
        )
        if payload is None:
            self._raise_response_error(last_response, "sign in")

        try:
            token = payload["data"]["authTicket"]["token"]
            account_id = payload["data"]["user"]["id"]
        except (KeyError, TypeError):
            raise LibreAPIError("LibreLinkUp returned an incomplete sign-in response") from None
        if not isinstance(account_id, str) or not account_id:
            raise LibreAPIError("LibreLinkUp returned an invalid account identifier")
        account_id_hash = hashlib.sha256(account_id.encode("utf-8")).hexdigest()

        connections = None
        last_response = None
        for host in hosts:
            conn_resp = httpx.get(
                f"{host}/llu/connections",
                headers={
                    **self._headers(account_id_hash),
                    "Authorization": f"Bearer {token}",
                },
                timeout=15,
            )
            last_response = conn_resp
            if conn_resp.is_success:
                connections = self._response_payload(conn_resp).get("data", [])
                self.base_url = host
                break
        if connections is None:
            self._raise_response_error(last_response, "load sensor connections")
        if not isinstance(connections, list):
            raise LibreAPIError("LibreLinkUp returned an invalid sensor list")
        if not connections:
            raise LibreAPIError(
                "LibreLinkUp sign-in succeeded, but this account has no linked patients. "
                "Make sure the sensor is active and its wearer has shared access with this account.",
                404,
            )
        if len(connections) > 1:
            raise LibreAPIError(
                "This LibreLinkUp account has multiple linked patients. "
                "The current Connect screen supports one patient per account; use an account "
                "with only the intended patient linked.",
                409,
            )
        libre_patient_id = connections[0].get("patientId")
        if not libre_patient_id:
            raise LibreAPIError("LibreLinkUp returned a patient without an ID")
        db.save_cgm_connection(patient_id, self.device_type,
                               access_token=token, libre_patient_id=libre_patient_id,
                               libre_api_base_url=self.base_url,
                               libre_account_id_hash=account_id_hash)
        return {"connected": True, "libre_patient_id": libre_patient_id}

    def get_latest(self, patient_id: str) -> UnifiedReading:
        conn = db.get_cgm_connection(patient_id, self.device_type)
        if not conn:
            return self._demo_reading(patient_id)
        if not conn.get("access_token"):
            raise LibreAPIError(
                "The saved Libre connection has no active session. Disconnect and reconnect Libre.",
                401,
            )

        import httpx
        api_base_url = self._connection_base_url(conn)
        account_id_hash = conn.get("libre_account_id_hash")
        libre_patient_id = conn.get("libre_patient_id")
        if not account_id_hash or not libre_patient_id:
            raise LibreAPIError(
                "The saved Libre connection is incomplete. Disconnect and reconnect Libre.",
                409,
            )
        try:
            resp = httpx.get(
                f"{api_base_url}/llu/connections",
                headers={
                    **self._headers(account_id_hash),
                    "Authorization": f"Bearer {conn['access_token']}",
                },
                timeout=15,
            )
        except httpx.RequestError as exc:
            raise LibreAPIError(
                "Could not reach LibreLinkUp to fetch the latest reading.", 502
            ) from exc
        if not resp.is_success:
            self._raise_response_error(resp, "fetch the latest glucose reading")

        connections = self._response_payload(resp).get("data")
        if not isinstance(connections, list):
            raise LibreAPIError("LibreLinkUp returned an invalid connections response.", 502)
        logger.info("Libre latest response: connections=%d", len(connections))
        match = next(
            (item for item in connections
             if isinstance(item, dict) and item.get("patientId") == libre_patient_id),
            None,
        )
        if match is None:
            raise LibreAPIError(
                "The linked Libre patient is no longer available. Check LibreLinkUp sharing "
                "or reconnect the account.",
                404,
            )
        measurement = match.get("glucoseMeasurement")
        if not isinstance(measurement, dict):
            raise LibreAPIError(
                "LibreLinkUp has no current glucose measurement for this patient.", 503
            )
        logger.info(
            "Libre latest measurement: keys=%s",
            sorted(measurement.keys()),
        )
        mgdl = next(
            (measurement[key] for key in ("ValueInMgPerDl", "mgdl", "mg_dl", "Value", "value")
             if measurement.get(key) is not None),
            None,
        )
        timestamp = next(
            (measurement[key] for key in ("Timestamp", "timestamp", "reading_at")
             if measurement.get(key) is not None),
            None,
        )
        if mgdl is None or not timestamp:
            raise LibreAPIError("LibreLinkUp returned an incomplete glucose measurement.", 502)
        try:
            mgdl = float(mgdl)
        except (TypeError, ValueError) as exc:
            raise LibreAPIError("LibreLinkUp returned an invalid glucose value.", 502) from exc
        if not math.isfinite(mgdl) or mgdl <= 0:
            raise LibreAPIError("LibreLinkUp returned an invalid glucose value.", 502)
        try:
            timestamp = db.normalize_glucose_timestamp(timestamp).isoformat()
        except (OverflowError, TypeError, ValueError) as exc:
            raise LibreAPIError("LibreLinkUp returned an invalid glucose timestamp.", 502) from exc

        trend_map = {1: "falling", 2: "falling", 3: "steady", 4: "rising", 5: "rising"}
        reading = UnifiedReading(
            mgdl=mgdl,
            trend=trend_map.get(measurement.get("TrendArrow"), "unknown"),
            timestamp=timestamp,
            source=self.device_type,
            demo=False,
        )
        saved = db.save_glucose_readings(patient_id, self.device_type, [reading])
        logger.info(
            "Libre latest ingestion: fetched=1 normalized=1 upserted=%d",
            saved,
        )
        return reading

    def get_history(self, patient_id: str, hours: int = 24) -> list[UnifiedReading]:
        """
        LibreLinkUp's /graph endpoint returns roughly the last ~12h of
        history regardless of what's asked for — that's a known limit of
        this unofficial API, not something the `hours` param can override.
        If your Libre sensor + LibreLinkUp setup exposes a longer window on
        your account, more points will simply come back; this just doesn't
        force a longer range than what LibreLinkUp itself provides.
        """
        conn = db.get_cgm_connection(patient_id, self.device_type)
        if not conn:
            return self._demo_history(patient_id, hours)
        if not conn.get("access_token") or not conn.get("libre_patient_id"):
            raise LibreAPIError(
                "The saved Libre connection is incomplete. Disconnect and reconnect Libre.",
                409,
            )
        import httpx
        api_base_url = self._connection_base_url(conn)
        account_id_hash = conn.get("libre_account_id_hash")
        if not account_id_hash:
            raise LibreAPIError(
                "The saved Libre connection is incomplete. Disconnect and reconnect Libre.",
                409,
            )
        try:
            resp = httpx.get(
                f"{api_base_url}/llu/connections/{conn['libre_patient_id']}/graph",
                headers={
                    **self._headers(account_id_hash),
                    "Authorization": f"Bearer {conn['access_token']}",
                },
                timeout=20,
            )
        except httpx.RequestError as exc:
            raise LibreAPIError(
                "Could not reach LibreLinkUp to fetch glucose graph points.", 502
            ) from exc
        if not resp.is_success:
            self._raise_response_error(resp, "fetch glucose graph points")
        data = self._response_payload(resp).get("data")
        graph = data.get("graphData") if isinstance(data, dict) else None
        if not isinstance(graph, list):
            raise LibreAPIError("LibreLinkUp returned an invalid glucose graph.", 502)
        logger.info(
            "Libre graph response: data_keys=%s graph_points=%d point_keys=%s",
            sorted(data.keys()),
            len(graph),
            sorted(graph[0].keys()) if graph and isinstance(graph[0], dict) else [],
        )

        points = []
        for point in graph:
            if not isinstance(point, dict):
                continue
            mgdl = next(
                (point[key] for key in ("ValueInMgPerDl", "mgdl", "mg_dl", "Value", "value")
                 if point.get(key) is not None),
                None,
            )
            timestamp = next(
                (point[key] for key in ("Timestamp", "timestamp", "reading_at")
                 if point.get(key) is not None),
                None,
            )
            if mgdl is None or not timestamp:
                continue
            try:
                mgdl = float(mgdl)
            except (TypeError, ValueError):
                continue
            if math.isfinite(mgdl) and mgdl > 0:
                try:
                    timestamp = db.normalize_glucose_timestamp(timestamp).isoformat()
                except (OverflowError, TypeError, ValueError):
                    continue
                points.append(UnifiedReading(
                    mgdl=mgdl, timestamp=timestamp, source=self.device_type, demo=False
                ))
        saved = db.save_glucose_readings(patient_id, self.device_type, points)
        logger.info(
            "Libre graph ingestion: fetched=%d normalized=%d upserted=%d",
            len(graph), len(points), saved,
        )
        db.mark_cgm_graph_sync(patient_id, self.device_type)
        return points


def get_adapter(device_type: DeviceType) -> BaseCGMAdapter:
    if device_type == "libre":
        return LibreAdapter()
    raise ValueError(f"Unknown device_type: {device_type}")
