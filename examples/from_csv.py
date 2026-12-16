"""Turn a CSV of your model's yes/no predictions into a workspace the Workbench can open.

    python examples/from_csv.py predictions.csv s1-data/mine \
        --question "Does the customer ask for a refund?" --model refund-v1

The CSV needs a header with `id` and `p` (the probability of "yes", 0 to 1). `label` is optional:
true/false, yes/no or 1/0, blank while the outcome is unknown. `latency_ms` is optional. Run it
again after filling in labels: rows already written keep their place and only gain the label.
"""
import argparse
import csv
from pathlib import Path

import s1ops as s1

LABELS = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}


def rows(path, question, model, dataset):
    qid = s1.question_id(s1.NoulQuestion(instructions=question))
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"id", "p"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path}: the header needs the column(s) {', '.join(sorted(missing))}")
        for number, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip().lower()
            if label and label not in LABELS:
                raise SystemExit(f"{path}, line {number}: label must be one of {', '.join(LABELS)} or blank")
            try:
                fields = dict(
                    dataset=dataset, item_id=row["id"], question_id=qid, primitive="noul",
                    model_requested=model, model_served=model, answer={"p": float(row["p"])},
                )
                if label:
                    fields["label"] = LABELS[label]
                if row.get("latency_ms"):
                    fields["latency_ms"] = float(row["latency_ms"])
                yield s1.build_record(**fields)
            except ValueError as problem:
                raise SystemExit(f"{path}, line {number}: {problem}") from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="predictions with the columns id, p and optionally label, latency_ms")
    parser.add_argument("workspace", help="folder to write records.jsonl into")
    parser.add_argument("--question", required=True, help="the yes/no question, worded as the model was asked")
    parser.add_argument("--model", required=True, help="the model's name, such as refund-v1")
    parser.add_argument("--dataset", default="default", help="a name for this set of items")
    args = parser.parse_args()
    workspace = Path(args.workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    batch = list(rows(args.csv, args.question, args.model, args.dataset))
    try:
        print(s1.sync_records(workspace / "records.jsonl", batch))
    except ValueError as problem:
        # An id that appears twice with different values, here or against what was already written.
        raise SystemExit(f"{args.csv}: {problem}") from None
