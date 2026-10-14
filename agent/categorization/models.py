import json
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field


class BinaryDecision(BaseModel):
    answer: Literal["yes", "no"] = Field(
        description="Whether the product belongs to the candidate category subtree."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the binary decision.",
    )
    rationale: str = Field(
        description="A brief reason grounded in product fields and category paths."
    )


@dataclass(frozen=True)
class CategoryNode:
    id: int
    name: str
    path: str
    description: str
    children: tuple[int, ...]
    inclusion_rules: tuple[str, ...] = ()
    exclusion_rules: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskRecord:
    id: str
    title: str
    description: str
    bullet_points: tuple[str, ...]
    specs: dict[str, str]
    gold_label: int | None = None
    task_difficulty: str | None = None
    ambiguity_tags: tuple[str, ...] = ()

    def prompt_payload(self) -> str:
        return json.dumps(
            {
                "title": self.title,
                "description": self.description,
                "bullet_points": list(self.bullet_points),
                "specifications": self.specs,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    def embedding_text(self) -> str:
        specification_text = "; ".join(
            f"{key}: {value}" for key, value in sorted(self.specs.items())
        )
        sections = [
            f"Title: {self.title}",
            f"Description: {self.description}",
            "Bullet points: " + "; ".join(self.bullet_points),
            f"Specifications: {specification_text}",
        ]
        return "\n".join(
            section for section in sections if section.split(": ", 1)[-1]
        )


@dataclass(frozen=True)
class WorkerSpec:
    id: int
    name: str
    role: str
    model_env: str


@dataclass
class WorkerAnswer:
    worker_id: int
    worker_name: str
    worker_role: str
    model: str
    answer: int
    confidence: float
    rationale: str
    latency_seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    from_cache: bool = False


@dataclass(frozen=True)
class SiblingContext:
    total_siblings: int
    selection_method: str
    names: tuple[str, ...]
    similarities: tuple[float, ...] = ()
    embedding_model: str | None = None

    def prompt_text(self) -> str:
        if not self.names:
            return "- None"
        return "\n".join(f"- {name}" for name in self.names)

    @classmethod
    def from_record(cls, value: dict[str, Any]) -> "SiblingContext":
        return cls(
            total_siblings=int(value["total_siblings"]),
            selection_method=str(value["selection_method"]),
            names=tuple(str(name) for name in value.get("names", [])),
            similarities=tuple(
                float(score) for score in value.get("similarities", [])
            ),
            embedding_model=(
                str(value["embedding_model"])
                if value.get("embedding_model") is not None
                else None
            ),
        )


@dataclass
class ObservationGroup:
    task_idx: int
    task_id: str
    node_id: int
    query_occurrence: int
    sibling_context: SiblingContext
    answers: list[WorkerAnswer]
    is_gold: bool = False


@dataclass
class ObservationDataset:
    num_workers: int
    max_groups: int
    groups: list[ObservationGroup] = field(default_factory=list)

    def add(self, group: ObservationGroup) -> None:
        self.groups.append(group)
        if len(self.groups) > self.max_groups:
            self.groups.pop(0)
