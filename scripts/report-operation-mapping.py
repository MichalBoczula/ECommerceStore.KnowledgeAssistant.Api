"""Emit a reviewable mapping report alongside refresh evaluation artifacts."""

import json
import sys
from pathlib import Path

from knowledge_assistant.domain.models import Corpus
from knowledge_assistant.domain.semantic.operations import OperationMap

if __name__ == "__main__":
    corpus = Corpus.model_validate_json(Path(sys.argv[1]).read_bytes())
    report = OperationMap(corpus).report()
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
