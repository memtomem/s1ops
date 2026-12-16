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


def number(row, column, where):
    # float()'s own message quotes the cell, which may be text that was never meant to be shown.
    try:
        return float(row[column])
    except ValueError:
        raise SystemExit(f"{where}: {column} must be a number") from None


def rows(path, question, model, dataset):
    qid = s1.question_id(s1.NoulQuestion(instructions=question))
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, strict=True)
        try:
            names = reader.fieldnames or []
            missing = {"id", "p"} - set(names)
            if missing:
                raise SystemExit(f"{path}: the header needs the column(s) {', '.join(sorted(missing))}")
            if len(set(names)) != len(names):
                raise SystemExit(f"{path}: the header names a column twice")
            for row in reader:
                where = f"{path}, line {reader.line_num}"
                # A cell count that differs from the header's usually means an unquoted comma has
                # shifted the columns, so the row is refused rather than read from the wrong cells.
                if None in row or None in row.values():
                    raise SystemExit(f"{where}: the row does not have the header's {len(names)} cells")
                row = {name: cell.strip() for name, cell in row.items()}
                label = row.get("label", "").lower()
                if label and label not in LABELS:
                    raise SystemExit(f"{where}: label must be one of {', '.join(LABELS)} or blank")
                fields = dict(
                    dataset=dataset, item_id=row["id"], question_id=qid, primitive="noul",
                    model_requested=model, model_served=model, answer={"p": number(row, "p", where)},
                )
                if label:
                    fields["label"] = LABELS[label]
                if row.get("latency_ms"):
                    fields["latency_ms"] = number(row, "latency_ms", where)
                try:
                    yield s1.build_record(**fields)
                except ValueError as problem:
                    raise SystemExit(f"{where}: {problem}") from None
        except csv.Error:
            raise SystemExit(f"{path}: not well-formed CSV near line {reader.line_num}") from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="predictions with the columns id, p and optionally label, latency_ms")
    parser.add_argument("workspace", help="folder to write records.jsonl into")
    parser.add_argument("--question", required=True, help="the yes/no question every item was asked, without any item's own text")
    parser.add_argument("--model", required=True, help="the model's name, such as refund-v1")
    parser.add_argument("--dataset", default="default", help="a name for this set of items")
    args = parser.parse_args()
    batch = list(rows(args.csv, args.question, args.model, args.dataset))
    try:
        # sync_records creates the folder itself, after the whole batch has been checked.
        print(s1.sync_records(Path(args.workspace) / "records.jsonl", batch))
    except ValueError as problem:
        # An id that appears twice with different values, here or against what was already written.
        raise SystemExit(f"{args.csv}: {problem}") from None
