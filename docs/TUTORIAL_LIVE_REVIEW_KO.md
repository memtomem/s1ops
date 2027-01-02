# 튜토리얼: 자동 처리된 결정이 실제로 얼마나 틀렸는지 표본으로 확인하기

[문서 목록](README.md) / [활용 사례](USE_CASES_KO.md)

**이런 분께:** System 1 모델이 문의를 자동 처리하는 서비스의 운영·QA·CS 리드. 자동 처리된 건에는 정답이 없고, 나중에
알게 되는 정답은 대부분 사람에게 넘어간 건이라 자동 처리 쪽의 품질은 따로 확인해야 합니다. "지난주 자동 처리 가운데
틀린 것이 몇 %인가"를 근거와 함께 보고하고 싶습니다.

**끝나면 얻는 것:** 자동 처리된 결정에서 무작위로 100건을 뽑은 **블라인드 검수 시트**, 그 시트를 채운 뒤 계산한 "자동
처리된 전체 결정 가운데 틀린 것의 95% 상한", 그리고 틀린 건의 목록.

**걸리는 시간:** 20분(실제 검수 시간 제외). 코드는 복사해서 실행하기만 하면 됩니다. pip으로 설치한 SDK만 쓰고, 데이터는
시드를 고정한 가상 데이터입니다.

## 준비

macOS나 Linux 터미널에서, 빈 폴더를 하나 만들어 그 안에서 진행합니다. Python 3.11 이상이 필요합니다.

```bash
mkdir s1-live-review && cd s1-live-review
python3 -m venv .venv
source .venv/bin/activate
python -m pip install s1ops
```

## 1단계: 지난주 운영 기록 만들기

상황은 이렇습니다. 지난달 정답이 달린 2,000건으로 환불 문의 판단 모델 `refund-v2`의 정책(오류 예산 5%)을 정해 두었고,
지난주에는 정답 없이 1,500건을 처리했습니다. 아래 코드가 그 상황을 가상으로 만듭니다. 만드는 파일은 넷입니다.

- `policy.json`: 지난달 정한 정책
- `s1-data/last-week/records.jsonl`: 지난주 결정 기록. 문의 원문은 들어 있지 않고 원문의 해시(`state_sha256`)만 있습니다.
- `states.jsonl`: 검수에 보여 줄 문의 원문. 개인정보가 있을 수 있으니 이 컴퓨터 밖으로 내보내지 않습니다.
- `truth.json`: 가상 검수자가 쓸 정답. 실제로는 이런 파일이 없고, 사람이 검수해서 정답을 알아냅니다.

`make_week.py`로 저장하고 실행하세요.

```python
import json
import random
import s1ops as s1

rng = random.Random(21)
question = s1.NoulQuestion(instructions="이 문의는 환불을 요청하나요?")
qid = s1.question_id(question)


def decision(i: int, labeled: bool):
    is_refund = rng.random() < 0.35
    sure = rng.random() ** 0.4
    right = rng.random() < 0.5 + 0.5 * sure ** 1.3
    says_yes = is_refund if right else not is_refund
    p = 0.5 + 0.5 * sure if says_yes else 0.5 - 0.5 * sure
    text = f"[가상 문의 {i}] " + ("환불해 주세요" if is_refund else "배송 언제 오나요")
    row = s1.build_record(
        dataset="tickets", item_id=f"t-{i:05d}", question_id=qid, primitive="noul",
        model_requested="refund-v2", model_served="refund-v2", answer={"p": round(p, 4)},
        state=text, **({"label": is_refund} if labeled else {}),
    )
    return row, text, is_refund


# 지난달: 정답이 달린 2,000건으로 오류 예산 5% 정책을 정해 두었습니다.
history = [decision(i, labeled=True)[0] for i in range(2000)]
(group,) = s1.select(history).groups
s1.save_policies([s1.tune_policy(group, error_budget=0.05, noul_routing="threshold")], "policy.json")

# 지난주: 정답 없이 운영된 1,500건. 원문은 검수용으로 이 컴퓨터에만 둡니다.
rows, truth = [], {}
with open("states.jsonl", "w", encoding="utf-8") as states:
    for i in range(10_000, 11_500):
        row, text, is_refund = decision(i, labeled=False)
        rows.append(row)
        states.write(json.dumps({"dataset": "tickets", "item_id": row["item_id"], "state": text}, ensure_ascii=False) + "\n")
        truth[row["item_id"]] = is_refund
print(s1.sync_records("s1-data/last-week/records.jsonl", rows))
with open("truth.json", "w", encoding="utf-8") as f:   # 가상 검수자만 쓰는 정답(실제로는 없음)
    json.dump(truth, f)
```

**확인할 것:**

```text
SyncResult(inserted=1500, labels_filled=0, unchanged=0, total=1500)
```

## 2단계: 검수할 표본 100건 뽑기

정책이 **자동 처리한** 결정만 모아, 그 가운데 100건을 무작위로 뽑습니다. 알고 싶은 것이 "자동 처리된 결정의 오류"이므로,
사람 검토로 넘어간 결정은 이 표본의 대상이 아닙니다. 결과는 두 파일입니다.

- `sheet.md`: 검수자에게 주는 시트. 문의 원문과 빈 답 칸만 있고, 모델의 답은 없습니다(블라인드).
- `key.json`: 모델의 답과 뽑은 방법을 담은 열쇠. **검수자에게 보여 주지 마세요.** 모델의 답을 보면 거기에 끌려가기 쉽습니다.

```python
import json
import s1ops as s1
from s1ops.improve.livecheck import plan

question = s1.NoulQuestion(instructions="이 문의는 환불을 요청하나요?")
records = s1.read_records("s1-data/last-week/records.jsonl")
(policy,) = s1.load_policies("policy.json")
text_of = {}
with open("states.jsonl", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        text_of[(row["dataset"], row["item_id"])] = row["state"]

sample = s1.sample_accepted(records, policy, text_of, size=100, question=question, seed=2027)
with open("sheet.md", "w", encoding="utf-8") as f:     # 검수자에게 주는 시트
    f.write(sample.form)
with open("key.json", "w", encoding="utf-8") as f:     # 검수자에게 보이지 않게 보관
    json.dump(sample.key, f, ensure_ascii=False, indent=2)
print(f"자동 처리된 결정 {sample.key['accepted']}건 / 전체 {sample.key['answered']}건 중 100건을 뽑았습니다")
print(plan(sample.key))
```

**확인할 것:**

```text
자동 처리된 결정 651건 / 전체 1500건 중 100건을 뽑았습니다
{'errors_allowed': 1, 'smallest_size': 56}
```

1,500건 가운데 651건이 자동 처리됐고, 그중 100건을 뽑았습니다. `plan`은 검수 **전에** 알 수 있는 것을 알려 줍니다.

- `errors_allowed: 1`: 100건을 검수해서 틀린 것이 1건 이하여야 "예산 5% 충족"을 보일 수 있습니다.
- `smallest_size: 56`: 틀린 것이 하나도 없다면 최소 56건만 검수해도 충족을 보일 수 있습니다.

`seed=2027`은 이 튜토리얼에서 누가 실행해도 같은 표본이 나오게 하려고 넣었습니다. **실제 검수에서는 빼세요.** 빼면 매번
새로 무작위로 뽑고, 그 값은 열쇠에 기록됩니다. 같은 seed를 계속 쓰면 무작위 표본이 아니게 됩니다.

상한이 믿을 만하려면 표본이 무작위여야 합니다. 그래서 자동 처리된 **모든** 결정의 원문이 `states.jsonl`에 있어야 하고,
없으면 뽑기 전에 거부합니다. 원문이 있는 것만 골라 뽑으면 무작위 표본이 아니기 때문입니다.

## 3단계: 시트 채우기

검수자는 `sheet.md`를 편집기로 열어, 항목마다 문의 원문을 읽고 `Answer:` 뒤에 `True`(환불 요청) 또는 `False`를 적습니다.
시트 맨 위의 `Review ID`는 이 시트가 어느 열쇠와 짝인지 나타내므로 지우지 마세요. 모든 항목에 답해야 하고, 어려운 항목을
건너뛰면 무작위 표본이 깨지기 때문에 결과 계산에서 거부됩니다.

이 튜토리얼에서는 아래 코드가 가상 검수자 역할을 합니다. 실제 검수에서는 이 단계의 코드를 실행하지 않습니다.

```python
import json
import re

# 가상 검수자: 실제로는 사람이 sheet.md를 열어 문의 원문을 읽고 답을 적습니다.
# 이 튜토리얼에서는 가상의 정답(truth.json)으로 대신 적습니다.
with open("truth.json", encoding="utf-8") as f:
    truth = json.load(f)
with open("key.json", encoding="utf-8") as f:
    item_of = {str(item["n"]): item["item_id"] for item in json.load(f)["items"]}   # 시뮬레이션에만 쓰는 연결
with open("sheet.md", encoding="utf-8") as f:
    sheet = f.read()

filled = re.sub(
    r"(?<=\n## )(\d+)\n\n> [^\n]*\n\nAnswer: ",
    lambda m: m.group(0) + ("True" if truth[item_of[m.group(1)]] else "False"),
    sheet,
)
with open("sheet.md", "w", encoding="utf-8") as f:
    f.write(filled)
print("답을 적은 항목:", len(re.findall(r"^Answer: (?:True|False)$", filled, re.M)))
```

**확인할 것:**

```text
답을 적은 항목: 100
```

## 4단계: 결과 계산하기

채운 시트와 열쇠를 맞춰, 자동 처리된 651건 전체 가운데 틀린 것이 최대 몇 건일지 계산합니다.

```python
import json
import s1ops as s1

with open("sheet.md", encoding="utf-8") as f:
    form = f.read()
with open("key.json", encoding="utf-8") as f:
    key = json.load(f)
report = s1.estimate_accepted(form, key)
print(f"검수 {report['reviewed']}건 중 System 1과 다른 답 {report['errors']}건 ({report['accepted_error']:.1%})")
print(f"자동 처리된 {report['accepted']}건 가운데 틀린 것은 95% 신뢰로 최대 {report['accepted_errors_upper']}건 "
      f"({report['accepted_error_upper']:.1%}), 예산 {report['error_budget']:.0%} 충족: {report['meets_budget']}")
for wrong in report["wrong"]:
    print(f"  {wrong['item_id']}: System 1 {wrong['predicted']}, 검수 {wrong['reviewed']}")
```

**확인할 것:**

```text
검수 100건 중 System 1과 다른 답 8건 (8.0%)
자동 처리된 651건 가운데 틀린 것은 95% 신뢰로 최대 87건 (13.4%), 예산 5% 충족: False
  t-10248: System 1 True, 검수 False
  t-10769: System 1 True, 검수 False
  t-10657: System 1 False, 검수 True
  t-11442: System 1 True, 검수 False
  t-11475: System 1 False, 검수 True
  t-10032: System 1 True, 검수 False
  t-11350: System 1 True, 검수 False
  t-10563: System 1 True, 검수 False
```

검수한 100건 가운데 8건이 틀렸습니다. 이 결과로 자동 처리된 651건 전체를 보면, 95% 신뢰로 틀린 것이 최대 87건(13.4%)
입니다. 정책을 만들 때 정한 예산 5%를 지킨다고 말할 수 없습니다.

이 상한은 지난주 651건에 대한 것이지 앞으로의 결정에 대한 약속은 아닙니다. 또 표본이 무작위였고 검수자가 맞게 판단했다는
전제가 있습니다. 검수자의 판단이 불확실하면 두 사람이 따로 검수해 맞춰 보세요.

## 결과를 보고 할 일

이 예에서는 예산을 넘었을 수 있다는 신호가 나왔습니다. 할 수 있는 일은 이렇습니다.

- **틀린 건 살펴보기**: `wrong` 목록의 문의를 열어 공통점(특정 표현, 새 유형의 문의)이 있는지 봅니다.
- **정책 다시 정하기**: 새 기준은 자동 처리 건만이 아니라 **전체 운영 기록에서 무작위로 새로 뽑은** 표본에 정답을 달아
  정하고, 그와 겹치지 않는 기록으로 따로 확인하세요. 이번 검수 100건은 자동 처리된 결정에서만 뽑았으므로, 여기에 사람
  검토 건을 더해 기준을 정하면 실제 운영 데이터를 대표하지 못합니다. 근거가 필요하면 [인증된 기준](TUTORIAL_CERTIFY_KO.md)으로
  정합니다. 지난달 정책은 정답을 단 2,000건 안에서만 5%였을 수 있습니다.
- **데이터가 달라졌는지 보기**: 정책을 정할 때 쓴 기록 파일과 지난주 기록을 [드리프트](PYTHON.md#check-later-records-for-drift)로
  비교합니다. 이 튜토리얼은 지난달 기록을 파일로 남기지 않았으니, 실제로는 정책을 정할 때 쓴 기록 파일을 보관해 두세요.

반대로 충족(`True`)이 나왔다면 보고서에 "지난주 자동 처리 651건 가운데 틀린 것은 95% 신뢰로 최대 N건(M%)"이라고 쓰면
됩니다. 다음 주에도 새 표본으로(`seed` 없이) 같은 절차를 반복하세요.

## Docker의 s1 명령으로 하려면

같은 일을 Docker 이미지의 `s1` 명령으로도 할 수 있습니다. 파일 형식이 조금 다르니 [CLI 안내](CLI.md#measure-the-error-of-live-decisions)를
보세요. 명령으로 뽑을 때는 `--states`에 원문 파일을, `--questions`에 질문 파일을 줍니다.

## 다음 단계

- 정답 자체가 의심스러울 때 라벨 오류 후보를 찾아 검수하기: [블라인드 라벨 검수](CLI.md#prepare-a-blind-review)
- 이 상한이 정확히 무엇을 말하는지: [실시간 결정 표본](REFERENCE.md#live-decision-sample-s1-policy-sample)
