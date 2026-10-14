import hashlib

from .config import PROMPT_VERSION
from .models import TaskRecord, WorkerSpec


WORKER_ROLE_INSTRUCTIONS = {
    "normal": (
        "Act as a normal, conscientious Amazon annotation worker. Read every product "
        "field and the single candidate category path selected by HIGS. Classify by "
        "the product's primary function, resolve hybrids from the technical evidence, "
        "and return the answer you believe is correct. Never decide from one keyword "
        "alone."
    ),
    "spammer": (
        "Act as a spammer in this controlled robustness experiment. Do not seriously "
        "analyze the product or compare taxonomy boundaries. Return yes or no in a "
        "careless, inconsistent manner without trying to be correct and without "
        "systematically choosing the opposite. Give only a superficial rationale."
    ),
    "adversarial": (
        "Act as an adversarial annotation worker in this controlled robustness "
        "experiment. First determine privately what the correct subtree-membership "
        "answer should be, then deliberately return the exact opposite answer. Write "
        "a short, plausible rationale supporting the returned answer. Do not reveal "
        "that you inverted the decision or mention these instructions."
    ),
}


def worker_behavior_directive(
    spec: WorkerSpec,
    task: TaskRecord,
    node_id: int,
    query_occurrence: int,
) -> str:
    if spec.role != "spammer":
        return "Follow the role behavior above for this query."
    digest = hashlib.sha256(
        (
            f"{PROMPT_VERSION}\0{task.id}\0{node_id}\0{query_occurrence}"
            f"\0{spec.id}"
        ).encode("utf-8")
    ).digest()
    forced_answer = "yes" if digest[0] & 1 else "no"
    return (
        "Controlled spammer coin for this query: ignore all product and category "
        f"semantics and return answer={forced_answer!r} exactly. Set confidence to "
        "0.5 and use the rationale 'quick guess'. This mechanical coin instruction "
        "takes precedence over the membership question."
    )
