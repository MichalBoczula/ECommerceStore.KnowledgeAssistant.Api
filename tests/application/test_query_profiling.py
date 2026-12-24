import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from knowledge_assistant.application.services import profiling as perf


def test_overlapping_provider_intervals_are_not_summed():
    spans = [
        dict(stage="planning", start_ms=0, ms=200),
        dict(stage="generation", start_ms=10, ms=80),
        dict(stage="manifest", start_ms=20, ms=10),
        dict(stage="embedding", start_ms=50, ms=60),
        dict(stage="hybrid_search", start_ms=120, ms=30),
    ]
    assert perf._covered_ms(spans) == 130
    assert perf._covered_ms([]) == 0


def test_parallel_requests_keep_independent_worker_scopes(caplog):
    caplog.set_level("INFO", logger=perf.__name__)
    barrier = Barrier(4, timeout=5)

    def call(service):
        with perf.profiling("all", False) as profile:

            def worker(index):
                with perf.measure("planning", service):
                    barrier.wait()
                    with perf.measure("generation") as metric:
                        metric.input_tokens = 15
                        metric.output_tokens = "private text"

            with perf.QueryPool(2) as pool:
                list(pool.map(worker, range(2)))
            profile.emit(service, "answered")
        with perf.measure("unrelated"):
            pass

    with ThreadPoolExecutor(2) as requests:
        list(requests.map(call, ["users", "products"]))
    assert "private" not in caplog.text
    batches = [
        json.loads(r.message.split(" ", 1)[1])
        for r in caplog.records
        if r.message.startswith("knowledge_stages ")
    ]
    assert len(batches) == 2
    for b in batches:
        assert len(b["stages"]) == 4
        assert {e["service"] for e in b["stages"]} == {b["request_id"]}
        assert sum(e.get("input_tokens", 0) for e in b["stages"]) == 30
