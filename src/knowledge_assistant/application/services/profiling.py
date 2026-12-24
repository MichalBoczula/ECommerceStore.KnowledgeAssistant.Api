"""One request-local timeline for the synchronous query path and its worker pools."""

import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter_ns

logger = logging.getLogger(__name__)
_PROVIDER = {"manifest", "embedding", "hybrid_search", "interpreter", "generation", "example"}
_SCOPE = ContextVar("knowledge_scope", default="all")


class QueryPool(ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):
        # A Context cannot be entered concurrently. Each job needs its own copy.
        return super().submit(copy_context().run, fn, *args, **kwargs)


def _covered_ms(events: list[dict]) -> float:
    """Union of provider intervals. Parallel waits only count once."""
    end = total = 0
    for event in events:
        if event["stage"] not in _PROVIDER:
            continue
        start = event["start_ms"]
        stop = start + event["ms"]
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return round(total, 3)


@dataclass
class Profile:
    service: str
    conversation: bool
    route: str = "unresolved"
    started: int = field(default_factory=lambda: perf_counter_ns())
    events: list[dict] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)

    def emit(self, request_id: str, outcome: str):
        elapsed = round((perf_counter_ns() - self.started) / 1e6, 3)
        events = sorted(self.events, key=lambda e: e["start_ms"])
        calls = Counter()
        for event in events:
            key = event["service"], event["stage"]
            calls[key] += 1
            event.setdefault("attempt", calls[key])
        summary = dict(
            request_id=request_id,
            service=self.service,
            conversation=self.conversation,
            route=self.route,
            outcome=outcome,
            total_ms=elapsed,
            provider_ms=_covered_ms(events),
            stage_count=len(events),
            model_calls=sum(e["stage"] in {"generation", "example", "interpreter"} for e in events),
            searches=sum(e["stage"] == "hybrid_search" for e in events),
            failed_stages=sum(not e["ok"] for e in events),
        )
        logger.info("knowledge_profile %s", json.dumps(summary, separators=(",", ":")))
        # Keep each console line small even on multi-service investigations with retries.
        for offset in range(0, len(events), 6):
            batch = dict(request_id=request_id, offset=offset, stages=events[offset : offset + 6])
            logger.info("knowledge_stages %s", json.dumps(batch, separators=(",", ":")))


_CURRENT: ContextVar[Profile | None] = ContextVar("knowledge_profile", default=None)


@contextmanager
def profiling(service: str, conversation: bool):
    profile = Profile(service, conversation)
    token = _CURRENT.set(profile)
    scope = _SCOPE.set(service)
    try:
        yield profile
    finally:
        _SCOPE.reset(scope)
        _CURRENT.reset(token)


def route(name: str):
    if profile := _CURRENT.get():
        profile.route = name


@dataclass
class Measurement:
    budget_ms: int | None = None
    count: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    failure: str | None = None


@contextmanager
def measure(
    stage: str,
    service: str | None = None,
    *,
    attempt: int | None = None,
    provider: str | None = None,
):
    stats = Measurement()
    profile = _CURRENT.get()
    if profile is None:
        yield stats
        return
    scope = _SCOPE.set(service or _SCOPE.get())
    start = perf_counter_ns()
    success = False
    try:
        yield stats
        success = True
    finally:
        stop = perf_counter_ns()
        event = dict(
            stage=stage,
            service=_SCOPE.get(),
            ok=success,
            start_ms=round((start - profile.started) / 1e6, 3),
            ms=round((stop - start) / 1e6, 3),
        )
        _SCOPE.reset(scope)
        if attempt is not None:
            event["attempt"] = attempt
        if not success and stats.failure in ("timeout", "throttled", "budget_exhausted"):
            event["failure"] = stats.failure
        if provider:
            event["provider"] = provider
        for key, value in vars(stats).items():
            if type(value) is int and value >= 0:
                event[key] = value
        with profile.lock:
            profile.events.append(event)
