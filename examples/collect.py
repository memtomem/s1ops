"""Run twice to accumulate 80 synthetic decisions in the same local workspace."""
from pathlib import Path
import sys
from uuid import uuid4

import s1ops as s1
from s1ops.bridges.sharing import Quality


def record_decision(item_id, probability, label, duration_ms):
    # In a real app call this once after each decision with the actual probability and latency.
    question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
    return s1.build_record(
        dataset="refunds", item_id=item_id, question_id=s1.question_id(question),
        primitive="noul", model_requested="refund-v1", model_served="refund-v1",
        answer={"p": probability}, label=label, latency_ms=duration_ms, split="eval",
    )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    path = directory / "records.jsonl"
    batch = []
    for i in range(40):
        label = bool(i % 2)
        high = label if i % 5 else not label
        batch.append(record_decision(uuid4().hex, 0.83 if high else 0.17, label, 60 + 30 * i))
    print(s1.sync_records(path, batch))
    print(Quality.summarize(s1.read_records(path)).counts())
