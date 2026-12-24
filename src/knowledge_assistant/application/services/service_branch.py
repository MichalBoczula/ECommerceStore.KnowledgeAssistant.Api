"""Contain failures of one independent service, never failures of shared verification."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from traceback import walk_tb

from knowledge_assistant.domain.errors import (
    EvidenceVerificationError,
    ModelCompletionError,
    ModelFormatError,
    ModelSelectionError,
)

from ..errors import DependencyUnavailableError

logger = logging.getLogger(__name__)


def failure_site(exc: Exception) -> str:
    # No exception messages, source lines, provider payloads or local variables.
    frames = list(walk_tb(exc.__traceback__)) if exc.__traceback__ else []
    if not frames:
        return type(exc).__name__
    frame, lineno = frames[-1]
    code = frame.f_code
    return f"{type(exc).__name__}:{Path(code.co_filename).name}:{code.co_name}:{lineno}"


@dataclass
class ServiceBranch:
    service: str
    error: Exception | None = None
    stage: str = ""

    timings: list[tuple[str, int]] = field(default_factory=list)

    def attempt(self, stage, fn, *args, **kwargs):
        start = monotonic()
        try:
            return fn(*args, **kwargs)
        except (ModelSelectionError, ModelCompletionError, ModelFormatError) as exc:
            if stage != "answer":
                raise
            self.error = exc
        except EvidenceVerificationError:
            # Snapshot, source, document, graph and assembly integrity are global.
            raise
        except DependencyUnavailableError as exc:
            self.error = exc
        except (AttributeError, KeyError, IndexError, TypeError, RuntimeError) as exc:
            # Malformed provider objects and runtime failures are local to this call.
            self.error = exc
        finally:
            self.timings.append((stage, round((monotonic() - start) * 1000)))
        self.stage = stage
        return None

    def log_timings(self, request_id: str) -> None:
        logger.info(
            "knowledge_branch_timing request_id=%s service=%s stages_ms=%s",
            request_id,
            self.service,
            self.timings,
        )

    def limitation(self, request_id: str, label: str, polish: bool) -> str:
        assert self.error is not None
        logger.warning(
            "knowledge_branch_failed request_id=%s service=%s stage=%s site=%s",
            request_id,
            self.service,
            self.stage,
            failure_site(self.error),
        )
        if isinstance(self.error, EvidenceVerificationError):
            return (
                f"{label}: pominięto odpowiedź, której nie udało się zweryfikować."
                if polish
                else f"{label}: an unverified answer was omitted."
            )
        return (
            f"{label}: nie udało się pobrać odpowiedzi."
            if polish
            else f"{label} could not be queried."
        )
