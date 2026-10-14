import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import PROMPT_VERSION
from .models import SiblingContext, WorkerAnswer


class QueryLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[
            tuple[str, int, int, int, str, str, str],
            dict[str, Any],
        ] = {}
        self._sibling_contexts: dict[
            tuple[str, int, int, str],
            SiblingContext,
        ] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        self._records[self._key(record)] = record
                        if "sibling_context" in record:
                            context_key = (
                                str(record["task_id"]),
                                int(record["node_id"]),
                                int(record.get("query_occurrence", 1)),
                                str(record["prompt_version"]),
                            )
                            self._sibling_contexts[context_key] = (
                                SiblingContext.from_record(record["sibling_context"])
                            )
                    except (
                        json.JSONDecodeError,
                        KeyError,
                        TypeError,
                        ValueError,
                    ) as exc:
                        raise ValueError(
                            f"Invalid query log line {line_number} in {path}: {exc}"
                        ) from exc

    @staticmethod
    def _key(
        record: dict[str, Any],
    ) -> tuple[str, int, int, int, str, str, str]:
        return (
            str(record["task_id"]),
            int(record["node_id"]),
            int(record.get("query_occurrence", 1)),
            int(record["worker_id"]),
            str(record["model"]),
            str(record["prompt_version"]),
            str(record["prompt_fingerprint"]),
        )

    def get(
        self,
        task_id: str,
        node_id: int,
        query_occurrence: int,
        worker_id: int,
        model: str,
        prompt_fingerprint: str,
    ) -> WorkerAnswer | None:
        record = self._records.get(
            (
                task_id,
                node_id,
                query_occurrence,
                worker_id,
                model,
                PROMPT_VERSION,
                prompt_fingerprint,
            )
        )
        if record is None:
            return None
        answer = WorkerAnswer(**record["answer"])
        answer.from_cache = True
        return answer

    def get_sibling_context(
        self,
        task_id: str,
        node_id: int,
        query_occurrence: int,
    ) -> SiblingContext | None:
        return self._sibling_contexts.get(
            (task_id, node_id, query_occurrence, PROMPT_VERSION)
        )

    def append(
        self,
        task_id: str,
        node_id: int,
        query_occurrence: int,
        prompt_fingerprint: str,
        sibling_context: SiblingContext,
        answer: WorkerAnswer,
    ) -> None:
        record = {
            "task_id": task_id,
            "node_id": node_id,
            "query_occurrence": query_occurrence,
            "worker_id": answer.worker_id,
            "model": answer.model,
            "prompt_version": PROMPT_VERSION,
            "prompt_fingerprint": prompt_fingerprint,
            "sibling_context": asdict(sibling_context),
            "created_at_unix": time.time(),
            "answer": asdict(answer),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        self._records[self._key(record)] = record
        self._sibling_contexts[
            (task_id, node_id, query_occurrence, PROMPT_VERSION)
        ] = sibling_context
