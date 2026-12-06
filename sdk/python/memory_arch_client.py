"""Zero-dependency Python 3.10+ client SDK for Memory Arch."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any
from urllib import error, parse, request


class MemoryArchError(RuntimeError):
    """Error raised when a Memory Arch HTTP request fails or returns an error status."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        payload: Any = None,
    ) -> None:
        self.status = status
        self.message = message
        self.payload = payload
        prefix = f"HTTP {status}: " if status is not None else ""
        super().__init__(f"{prefix}{message}")


@dataclass(frozen=True, slots=True)
class ClientConfig:
    """Configuration snapshot for a MemoryArchClient instance."""

    base_url: str
    namespace: str
    timeout: float
    has_api_key: bool


class MemoryArchClient:
    """Zero-dependency HTTP client for the Memory Arch REST daemon."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:7742",
        api_key: str | None = None,
        namespace: str = "default",
        timeout: float = 15.0,
    ) -> None:
        cleaned = base_url.rstrip("/")
        if not cleaned:
            raise ValueError("base_url must be a non-empty HTTP(S) URL")
        self.base_url = cleaned
        self.api_key = api_key
        self.namespace = namespace
        self.timeout = float(timeout)

    @property
    def config(self) -> ClientConfig:
        """Return an immutable summary of client configuration without exposing secrets."""
        return ClientConfig(
            base_url=self.base_url,
            namespace=self.namespace,
            timeout=self.timeout,
            has_api_key=bool(self.api_key),
        )

    def _resolve_namespace(self, namespace: str | None) -> str | None:
        resolved = self.namespace if namespace is None else namespace
        return resolved if resolved else None

    def _build_url(self, path: str, query: dict[str, Any] | None = None) -> str:
        url = f"{self.base_url}{path}"
        if not query:
            return url
        params: dict[str, str] = {}
        for key, value in query.items():
            if value is None:
                continue
            if isinstance(value, bool):
                params[key] = "true" if value else "false"
            else:
                params[key] = str(value)
        if not params:
            return url
        return f"{url}?{parse.urlencode(params)}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        expect_text: bool = False,
    ) -> Any:
        url = self._build_url(path, query)
        headers: dict[str, str] = {
            "Accept": "text/plain" if expect_text else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data: bytes | None = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                if expect_text:
                    return raw
                if not raw.strip():
                    return {}
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise MemoryArchError(
                        f"invalid JSON response from {path}: {exc}",
                        status=getattr(resp, "status", None),
                        payload=raw,
                    ) from exc
        except error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")
            parsed_err: Any = raw_err
            err_msg = exc.reason or "HTTP error"
            if raw_err.strip():
                try:
                    parsed_err = json.loads(raw_err)
                    if isinstance(parsed_err, dict) and "error" in parsed_err:
                        err_msg = str(parsed_err["error"])
                    else:
                        err_msg = raw_err
                except json.JSONDecodeError:
                    err_msg = raw_err
            raise MemoryArchError(err_msg, status=exc.code, payload=parsed_err) from exc
        except error.URLError as exc:
            raise MemoryArchError(f"connection failed for {url}: {exc.reason}") from exc

    def health(self) -> dict[str, Any]:
        """Check daemon liveness (`GET /health`)."""
        return self._request("GET", "/health")

    def metrics(self) -> str:
        """Fetch Prometheus/text metrics (`GET /metrics`)."""
        return self._request("GET", "/metrics", expect_text=True)

    def ingest(
        self,
        text: str,
        *,
        role: str = "user",
        speaker: str = "user",
        session_id: str = "default",
        namespace: str | None = None,
        perspective: str | None = None,
        causal_parent_id: str | None = None,
        at: str | None = None,
        shelf_hint: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        embedding: list[float] | None = None,
        async_write: bool = False,
        idempotency_key: str | None = None,
        auto_chunk: bool | None = None,
        secret_policy: str | None = None,
        dedup_mode: str | None = None,
    ) -> dict[str, Any]:
        """Ingest a conversation turn or self-perspective memory (`POST /v1/ingest`)."""
        payload: dict[str, Any] = {
            "text": text,
            "role": role,
            "speaker": speaker,
            "session_id": session_id,
            "namespace": self._resolve_namespace(namespace) or "default",
        }
        if perspective is not None:
            payload["perspective"] = perspective
        if causal_parent_id is not None:
            payload["causal_parent_id"] = causal_parent_id
        if at is not None:
            payload["at"] = at
        if shelf_hint is not None:
            payload["shelf_hint"] = shelf_hint
        if attachments is not None:
            payload["attachments"] = attachments
        if embedding is not None:
            payload["embedding"] = embedding
        if async_write:
            payload["async_write"] = True
        if idempotency_key is not None:
            payload["idempotency_key"] = idempotency_key
        if auto_chunk is not None:
            payload["auto_chunk"] = auto_chunk
        if secret_policy is not None:
            payload["secret_policy"] = secret_policy
        if dedup_mode is not None:
            payload["dedup_mode"] = dedup_mode
        return self._request("POST", "/v1/ingest", body=payload)

    def ingest_document(
        self,
        text: str,
        *,
        title: str | None = None,
        speaker: str = "user",
        role: str = "user",
        session_id: str = "default",
        namespace: str | None = None,
        at: str | None = None,
        shelf_hint: str | None = None,
        source_uri: str | None = None,
        secret_policy: str | None = None,
        chunk_target_chars: int | None = None,
        chunk_max_chars: int | None = None,
        overlap_sentences: int | None = None,
    ) -> dict[str, Any]:
        """Ingest a whole document, auto-chunked as needed (`POST /v1/ingest/document`)."""
        payload: dict[str, Any] = {
            "text": text,
            "speaker": speaker,
            "role": role,
            "session_id": session_id,
            "namespace": self._resolve_namespace(namespace) or "default",
        }
        if title is not None:
            payload["title"] = title
        if at is not None:
            payload["at"] = at
        if shelf_hint is not None:
            payload["shelf_hint"] = shelf_hint
        if source_uri is not None:
            payload["source_uri"] = source_uri
        if secret_policy is not None:
            payload["secret_policy"] = secret_policy
        if chunk_target_chars is not None:
            payload["chunk_target_chars"] = chunk_target_chars
        if chunk_max_chars is not None:
            payload["chunk_max_chars"] = chunk_max_chars
        if overlap_sentences is not None:
            payload["overlap_sentences"] = overlap_sentences
        return self._request("POST", "/v1/ingest/document", body=payload)

    def ingest_conversation(
        self,
        *,
        turns: list[dict[str, Any]] | None = None,
        transcript: str | None = None,
        session_id: str = "default",
        namespace: str | None = None,
        at: str | None = None,
        secret_policy: str | None = None,
        dedup_mode: str | None = None,
        auto_chunk: bool | None = None,
        consolidate: bool = False,
    ) -> dict[str, Any]:
        """Ingest a whole multi-speaker conversation (`POST /v1/ingest/conversation`)."""
        if not turns and not (transcript and transcript.strip()):
            raise ValueError("provide either non-empty 'turns' or a non-empty 'transcript'")
        payload: dict[str, Any] = {
            "session_id": session_id,
            "namespace": self._resolve_namespace(namespace) or "default",
            "consolidate": consolidate,
        }
        if turns:
            payload["turns"] = turns
        if transcript is not None:
            payload["transcript"] = transcript
        if at is not None:
            payload["at"] = at
        if secret_policy is not None:
            payload["secret_policy"] = secret_policy
        if dedup_mode is not None:
            payload["dedup_mode"] = dedup_mode
        if auto_chunk is not None:
            payload["auto_chunk"] = auto_chunk
        return self._request("POST", "/v1/ingest/conversation", body=payload)

    def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        namespace: str | None = None,
        scope_path: str | None = None,
        include_historical: bool = False,
        include_passing: bool = True,
        include_self: bool = True,
        immediate_window_secs: int | None = 1800,
        max_tokens: int | None = None,
        force_jev: bool = False,
        at: str | None = None,
        query_embedding: list[float] | None = None,
    ) -> dict[str, Any]:
        """Recall relevant memories (`POST /v1/recall`)."""
        payload: dict[str, Any] = {
            "query": query,
            "limit": limit,
            "include_historical": include_historical,
            "include_passing": include_passing,
            "include_self": include_self,
            "immediate_window_secs": immediate_window_secs,
            "force_jev": force_jev,
        }
        ns = self._resolve_namespace(namespace)
        if ns is not None:
            payload["namespace"] = ns
        if scope_path is not None:
            payload["scope_path"] = scope_path
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if at is not None:
            payload["at"] = at
        if query_embedding is not None:
            payload["query_embedding"] = query_embedding
        return self._request("POST", "/v1/recall", body=payload)

    def ingest_batch(
        self,
        turns: list[dict[str, Any]],
        *,
        async_write: bool = False,
    ) -> dict[str, Any]:
        """Ingest many turns in one round-trip (`POST /v1/ingest_batch`)."""
        prepared: list[dict[str, Any]] = []
        for turn in turns:
            item = dict(turn)
            if "namespace" not in item:
                item["namespace"] = self._resolve_namespace(None) or "default"
            prepared.append(item)
        payload: dict[str, Any] = {"turns": prepared}
        if async_write:
            payload["async_write"] = True
        return self._request("POST", "/v1/ingest_batch", body=payload)

    def consolidate(self, namespace: str | None = None) -> dict[str, Any]:
        """Run a sleep-consolidation pass (`POST /v1/consolidate`)."""
        payload: dict[str, Any] = {}
        ns = self._resolve_namespace(namespace)
        if ns is not None:
            payload["namespace"] = ns
        return self._request("POST", "/v1/consolidate", body=payload)

    def entities(
        self,
        namespace: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List durable entity summary profiles (`GET /v1/entities`)."""
        return self._request(
            "GET",
            "/v1/entities",
            query={"namespace": self._resolve_namespace(namespace), "limit": limit},
        )

    def immediate(
        self,
        cue: str | None = None,
        *,
        namespace: str | None = None,
        window_secs: int = 1800,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Query the hippocampal immediate memory buffer (`GET /v1/immediate`)."""
        return self._request(
            "GET",
            "/v1/immediate",
            query={
                "cue": cue,
                "namespace": self._resolve_namespace(namespace),
                "window_secs": window_secs,
                "limit": limit,
            },
        )

    def emergent_self(
        self,
        cue: str | None = None,
        *,
        namespace: str | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Inspect the agent's Emergent Self snapshot (`GET /v1/self`)."""
        return self._request(
            "GET",
            "/v1/self",
            query={
                "cue": cue,
                "namespace": self._resolve_namespace(namespace),
                "limit": limit,
            },
        )

    def get_persona(self, namespace: str | None = None) -> dict[str, Any]:
        """Fetch persona configuration (`GET /v1/persona`)."""
        return self._request(
            "GET",
            "/v1/persona",
            query={"namespace": self._resolve_namespace(namespace)},
        )

    def set_persona(self, config: dict[str, Any]) -> dict[str, Any]:
        """Update persona configuration (`PUT /v1/persona`)."""
        payload = dict(config)
        if "namespace" not in payload and self.namespace:
            payload["namespace"] = self.namespace
        return self._request("PUT", "/v1/persona", body=payload)

    def proactive(
        self,
        cue: str = "",
        *,
        namespace: str | None = None,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        """Retrieve proactive intention/memory alerts (`GET /v1/proactive`)."""
        query: dict[str, Any] = {
            "namespace": self._resolve_namespace(namespace),
            "limit": limit,
        }
        if cue:
            query["cue"] = cue
        return self._request("GET", "/v1/proactive", query=query)

    def add_intention(
        self,
        title: str,
        *,
        trigger_terms: list[str] | None = None,
        urgency: str = "normal",
        due_at: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Register a prospective intention (`POST /v1/intentions`)."""
        payload: dict[str, Any] = {
            "title": title,
            "urgency": urgency,
            "namespace": self._resolve_namespace(namespace) or "default",
        }
        if trigger_terms is not None:
            payload["trigger_terms"] = trigger_terms
        if due_at is not None:
            payload["due_at"] = due_at
        return self._request("POST", "/v1/intentions", body=payload)

    def resolve_intention(
        self,
        intention_id: str,
        status: str = "fulfilled",
    ) -> dict[str, Any]:
        """Resolve a prospective intention (`POST /v1/intentions/resolve`)."""
        return self._request(
            "POST",
            "/v1/intentions/resolve",
            body={"intention_id": intention_id, "status": status},
        )

    def catalog(self) -> list[dict[str, Any]]:
        """List all Vaults and Shelves (`GET /v1/catalog`)."""
        return self._request("GET", "/v1/catalog")

    def stats(self) -> dict[str, Any]:
        """Fetch library statistics and Jev usage metrics (`GET /v1/stats`)."""
        return self._request("GET", "/v1/stats")

    def backup(self, path: str) -> dict[str, Any]:
        """Trigger a database backup to `path` (`POST /v1/backup`)."""
        return self._request("POST", "/v1/backup", body={"path": path})

    def flush(self) -> dict[str, Any]:
        """Wait for pending async ingest/enrichment jobs to finish (`POST /v1/flush`)."""
        return self._request("POST", "/v1/flush")

    def sleep_run(
        self,
        *,
        namespace: str | None = None,
        horizon: str = "daily",
        trigger: str = "manual",
        now: str | None = None,
        force: bool = False,
        dry_run: bool = False,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Run one sleep-time compute cycle (`POST /v1/sleep`)."""
        payload: dict[str, Any] = {
            "namespace": self._resolve_namespace(namespace) or "default",
            "horizon": horizon,
            "trigger": trigger,
            "force": force,
            "dry_run": dry_run,
            "use_llm": use_llm,
        }
        if now is not None:
            payload["now"] = now
        return self._request("POST", "/v1/sleep", body=payload)

    def sleep_history(
        self,
        *,
        namespace: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """List historical sleep cycles, newest first (`GET /v1/sleep/history`)."""
        return self._request(
            "GET",
            "/v1/sleep/history",
            query={"namespace": self._resolve_namespace(namespace), "limit": limit},
        )

    def sleep_lessons(
        self,
        *,
        namespace: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """List active distilled sleep lessons (`GET /v1/sleep/lessons`)."""
        return self._request(
            "GET",
            "/v1/sleep/lessons",
            query={"namespace": self._resolve_namespace(namespace), "limit": limit},
        )

    def sleep_rollback(self, cycle_id: str) -> dict[str, Any]:
        """Roll back one sleep cycle by exact id or unique prefix (`POST /v1/sleep/rollback`)."""
        return self._request("POST", "/v1/sleep/rollback", body={"cycle_id": cycle_id})

    def sleep_schedule_get(self, *, namespace: str | None = None) -> dict[str, Any]:
        """Read the sleep schedule and circadian profile (`GET /v1/sleep/schedule`)."""
        return self._request(
            "GET",
            "/v1/sleep/schedule",
            query={"namespace": self._resolve_namespace(namespace)},
        )

    def sleep_schedule_set(
        self,
        *,
        namespace: str | None = None,
        enabled: bool | None = None,
        idle_minutes: int | None = None,
        preferred_quiet_start_hour: int | None = None,
        preferred_quiet_end_hour: int | None = None,
        min_hours_between_daily: int | None = None,
        min_days_between_weekly: int | None = None,
        timezone_offset_minutes: int | None = None,
    ) -> dict[str, Any]:
        """Update the sleep schedule for a namespace (`PUT /v1/sleep/schedule`)."""
        payload: dict[str, Any] = {
            "namespace": self._resolve_namespace(namespace) or "default",
        }
        if enabled is not None:
            payload["enabled"] = enabled
        if idle_minutes is not None:
            payload["idle_minutes"] = idle_minutes
        if preferred_quiet_start_hour is not None:
            payload["preferred_quiet_start_hour"] = preferred_quiet_start_hour
        if preferred_quiet_end_hour is not None:
            payload["preferred_quiet_end_hour"] = preferred_quiet_end_hour
        if min_hours_between_daily is not None:
            payload["min_hours_between_daily"] = min_hours_between_daily
        if min_days_between_weekly is not None:
            payload["min_days_between_weekly"] = min_days_between_weekly
        if timezone_offset_minutes is not None:
            payload["timezone_offset_minutes"] = timezone_offset_minutes
        return self._request("PUT", "/v1/sleep/schedule", body=payload)

    def sleep_briefing(self, *, namespace: str | None = None) -> dict[str, Any]:
        """Fetch the latest morning briefing (`GET /v1/sleep/briefing`)."""
        return self._request(
            "GET",
            "/v1/sleep/briefing",
            query={"namespace": self._resolve_namespace(namespace)},
        )

    def sleep_insights(
        self,
        *,
        namespace: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List active SWR insights, newest first (`GET /v1/sleep/insights`)."""
        return self._request(
            "GET",
            "/v1/sleep/insights",
            query={"namespace": self._resolve_namespace(namespace), "limit": limit},
        )


__all__ = ["ClientConfig", "MemoryArchClient", "MemoryArchError"]
