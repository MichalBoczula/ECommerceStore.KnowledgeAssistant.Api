import argparse
import json
import re
from pathlib import Path
from zipfile import BadZipFile

from azure.core.exceptions import AzureError
from openai import OpenAIError

from .application.contracts import Answer
from .infrastructure.clients.embeddings import EmbeddingCache
from .infrastructure.configuration.settings import Settings
from .infrastructure.ingestion.dependencies import attach_dependencies
from .infrastructure.ingestion.faq import FaqCatalog, attach_faq
from .infrastructure.ingestion.json_source import read
from .infrastructure.ingestion.livedocs import ingest_manifest
from .infrastructure.ingestion.publication import publish_import
from .infrastructure.retrieval.azure_indexer import AzureIndexer, IndexingFailure
from .infrastructure.retrieval.index_plan import plan_index
from .infrastructure.retrieval.indexing_io import verified_corpus, write_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Versioned LiveDocs ingestion, indexing and evaluation"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("--manifest", type=Path, required=True)
    ingest.add_argument("--projects", type=Path, required=True)
    ingest.add_argument("--manifest-commit", help="Exact LiveDocs Git commit for the two manifests")
    ingest.add_argument("--cache", type=Path, default=Path(".cache/livedocs"))
    ingest.add_argument("--version")
    ingest.add_argument("--download", action="store_true")
    ingest.add_argument("--output", type=Path, default=Path("artifacts/corpus.json"))
    ingest.add_argument("--report", type=Path, default=Path("artifacts/ingestion-report.json"))
    ingest.add_argument(
        "--strict-links", action="store_true", help="Fail on reconciliation warnings"
    )
    ingest.add_argument("--livedocs-base-url", default="")
    ingest.add_argument("--dependencies", type=Path, help="Reviewed outbound call bindings")
    ingest.add_argument("--faq-catalog", type=Path, help="Reviewed English FAQ question aliases")
    for name in ("plan-index", "index"):
        command = commands.add_parser(name)
        command.add_argument("--corpus", type=Path, required=True)
        command.add_argument("--ingestion-report", type=Path, required=True)
        command.add_argument("--cache", type=Path, default=Path(".cache/embeddings"))
        command.add_argument("--report", type=Path, default=Path(f"artifacts/{name}-report.json"))
        command.add_argument("--allow-demo", action="store_true")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--suite", type=Path, required=True)
    shared.add_argument("--corpus", type=Path, required=True)
    shared.add_argument("--ingestion-report", type=Path)
    shared.add_argument("--case-id", action="append", default=[])
    shared.add_argument("--retrieval-mode", choices=["local", "azure"], default="local")
    shared.add_argument("--allow-demo", action="store_true")
    evaluation = commands.add_parser(
        "evaluate", parents=[shared], help="Run a reviewed question set"
    )
    evaluation.add_argument("--report", type=Path, default=Path("artifacts/evaluation/report.json"))
    evaluation.add_argument("--summary", type=Path)
    evaluation.add_argument(
        "--generation-mode", choices=["evidence", "azure", "foundry"], default="evidence"
    )
    bench = commands.add_parser(
        "benchmark", parents=[shared], help="Compare three evidence strategies"
    )
    bench.add_argument("--report", type=Path, default=Path("artifacts/benchmark.json"))
    bench.add_argument("--generation-mode", choices=["evidence", "azure"], default="evidence")
    bench.add_argument("--top-k", type=int, default=2)
    bench.add_argument("--max-bytes", type=int, default=512000)
    bench.add_argument("--input-usd-per-million", type=float)
    bench.add_argument("--output-usd-per-million", type=float)
    bench.set_defaults(summary=None)
    faq_evaluation = commands.add_parser(
        "evaluate-faq", help="Measure retrieval on unseen FAQ wording"
    )
    faq_evaluation.add_argument("--suite", type=Path, required=True)
    faq_evaluation.add_argument("--corpus", type=Path, required=True)
    faq_evaluation.add_argument("--ingestion-report", type=Path, required=True)
    faq_evaluation.add_argument(
        "--report", type=Path, default=Path("artifacts/faq-evaluation.json")
    )
    faq_evaluation.add_argument("--retrieval-mode", choices=["local", "azure"], default="local")
    faq_evaluation.add_argument("--allow-demo", action="store_true")
    judge = commands.add_parser(
        "judge", parents=[shared], help="Grade semantic cases with Azure OpenAI"
    )
    judge.add_argument("--judge-deployment", default="")
    judge.add_argument(
        "--extended-packets",
        action="store_true",
        help="Share duplicates and allow up to 384000 bytes per judge input",
    )
    judge.add_argument(
        "--conversations",
        action="store_true",
        help="Evaluate a dialogue suite, counting every turn against --max-cases",
    )
    judge.add_argument(
        "--offline",
        action="store_true",
        help="Check local conversation evidence without semantic grading",
    )
    judge.add_argument("--max-cases", type=int, default=5)
    judge.add_argument(
        "--generation-mode", choices=["evidence", "azure", "foundry"], default="evidence"
    )
    judge.add_argument("--report", type=Path, default=Path("artifacts/evaluation/judge.json"))
    commands.add_parser("export-contract")
    args = parser.parse_args()
    if args.command == "judge":
        from .domain.errors import EvidenceVerificationError
        from .infrastructure.evaluation.judge import run_judge

        try:
            report = run_judge(args)
        except (
            ValueError,
            OSError,
            TypeError,
            KeyError,
            AzureError,
            OpenAIError,
            EvidenceVerificationError,
        ):
            parser.exit(
                2, "Check judge settings, verified corpus, suite, case IDs and --max-cases.\n"
            )
        print(json.dumps(report["summary"], indent=2))
        if args.conversations:
            if report["summary"]["successfulConversations"] != report["summary"]["conversations"]:
                parser.exit(1)
        elif report["summary"]["outcomes"].get("pass", 0) != report["summary"]["total"]:
            parser.exit(1)
        return
    if args.command == "benchmark":
        from .application.errors import DependencyUnavailableError
        from .domain.errors import EvidenceVerificationError
        from .infrastructure.evaluation.benchmark import run_benchmark

        try:
            report = run_benchmark(args)
        except (
            ValueError,
            OSError,
            AzureError,
            OpenAIError,
            DependencyUnavailableError,
            EvidenceVerificationError,
        ):
            parser.error(
                "Benchmark failed. Check source pins, limits, rates and provider configuration."
            )
        print(json.dumps(report["summary"], indent=2))
        if report["incomplete"]:
            raise SystemExit(1)
        return
    if args.command == "evaluate-faq":
        from .infrastructure.evaluation.command import run_faq_evaluation

        try:
            report = run_faq_evaluation(args)
        except (ValueError, OSError, KeyError, TypeError, AzureError, OpenAIError):
            parser.exit(
                2,
                "FAQ evaluation setup failed. Check the corpus, suite and retrieval settings.\n",
            )
        print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))
        return
    if args.command == "evaluate":
        from .infrastructure.evaluation.command import run_evaluation

        try:
            report = run_evaluation(args)
        except (ValueError, OSError, KeyError, TypeError, AzureError, OpenAIError):
            parser.exit(
                2,
                "Evaluation setup failed. Check suite/source pins, ingestion report, "
                "output paths and provider configuration.\n",
            )
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "suiteId",
                        "snapshotId",
                        "isDemo",
                        "answerMode",
                        "retrievalMode",
                        "total",
                        "passed",
                        "failed",
                        "expectedSourceRecall",
                        "byService",
                    )
                },
                indent=2,
            )
        )
        if report["failed"]:
            parser.exit(1)
        return
    if args.command == "export-contract":
        output = Path("contracts/answer.schema.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(Answer.model_json_schema(by_alias=True), indent=2) + "\n")
        from .api.app import create_app

        Path("contracts/openapi.json").write_text(
            json.dumps(create_app().openapi(), indent=2, sort_keys=True) + "\n"
        )
        return
    if args.command == "ingest":
        if args.manifest_commit and not re.fullmatch(r"[0-9a-f]{40}", args.manifest_commit):
            parser.error("--manifest-commit must be a full lowercase Git SHA")
        inputs = {args.manifest.resolve(), args.projects.resolve()}
        if args.faq_catalog:
            inputs.add(args.faq_catalog.resolve())
        if args.dependencies:
            inputs.add(args.dependencies.resolve())
        outputs = {args.output.resolve(), args.report.resolve()}
        if len(outputs) != 2 or inputs & outputs:
            parser.error("Corpus, report and input manifests must use different paths")
        try:
            catalog = (
                FaqCatalog.model_validate(read(args.faq_catalog)) if args.faq_catalog else None
            )
            services = []
            corpus = ingest_manifest(
                read(args.manifest),
                args.cache,
                args.version,
                args.download,
                args.livedocs_base_url,
                registry=read(args.projects),
                reports=services,
            )
            if catalog:
                attach_faq(corpus, catalog)
            warnings = (
                attach_dependencies(corpus, read(args.dependencies)) if args.dependencies else []
            )
            if args.strict_links and (warnings or any(s["warnings"] for s in services)):
                raise ValueError(
                    "Strict reconciliation failed; corpus and report were not published"
                )
            report = publish_import(
                corpus, services, args.output, args.report, args.manifest_commit, warnings
            )
        except (ValueError, OSError, KeyError, TypeError, BadZipFile) as error:
            # Avoid tracebacks containing source data, private paths or credentials.
            if type(error) is ValueError:
                parser.exit(1, f"Ingestion failed: {error}\n")
            parser.exit(1, "Ingestion failed: unreadable or invalid documentation input\n")
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "snapshotId",
                        "documents",
                        "documentsByKind",
                        "faqAliases",
                        "corpusBytes",
                        "warnings",
                    )
                },
                indent=2,
            )
        )
        return
    if args.report.resolve() in {args.corpus.resolve(), args.ingestion_report.resolve()}:
        parser.error("Index report must not overwrite corpus or ingestion report")
    indexer = None
    try:
        settings = Settings()
        settings.require_azure()
        corpus = verified_corpus(args.corpus, args.ingestion_report, args.allow_demo)
        plan = plan_index(corpus, settings)
        if args.command == "plan-index":
            cache = EmbeddingCache(args.cache, plan.profile, settings.embedding_dimensions)
            inputs = {r["content"] for r in plan.rows}
            cached = sum(cache.read(text) is not None for text in inputs)
            result = {
                **plan.summary(settings.embedding_dimensions),
                "cachedEmbeddingInputs": cached,
                "newEmbeddingInputs": len(inputs) - cached,
                "embeddingCallsMade": 0,
                "searchIndex": settings.search_index,
                "uploadComplete": False,
            }
        else:
            indexer = AzureIndexer(settings)
            result = indexer.upload(plan, args.cache)
        write_report(args.report, result)
        print(json.dumps(result, indent=2))
        if args.command == "index":
            print("Index upload complete. Deploy the matching corpus separately to activate it.")
    except (ValueError, OSError, AzureError, OpenAIError) as error:
        message = (
            str(error)
            if type(error) in (ValueError, IndexingFailure)
            else (
                "Check corpus/report integrity, Azure configuration, "
                "permissions and provider availability."
            )
        )
        parser.exit(1, f"Indexing failed: {message}\n")
    finally:
        if indexer:
            indexer.close()


if __name__ == "__main__":
    main()
