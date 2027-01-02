# 튜토리얼: 오류율을 근거 있게 약속하는 자동 처리 기준 정하기

[문서 목록](README.md) / [활용 사례](USE_CASES_KO.md)

**이런 분께:** 직접 만든 분류 모델(게시물 모더레이션, 스팸, 사기 탐지 등)을 운영하는 ML 엔지니어·데이터 사이언티스트.
"확률 0.9 이상이면 자동 처리" 같은 기준을 정했는데, 실제로 틀린 비율이 얼마인지 근거를 대라는 질문을 받습니다.

**끝나면 얻는 것:** 흔한 방법으로 정한 기준이 처음 보는 데이터에서 예산을 넘는 것을 직접 보고, 같은 데이터로 **인증된
기준**을 정해 보지 않은 데이터로 확인합니다. 정답 데이터가 모자랄 때 몇 건을 더 모아야 하는지도 계산합니다.

**걸리는 시간:** 20분. pip으로 설치한 SDK만 씁니다. 모델 출력은 시드를 고정한 가상 데이터입니다.

## 준비

macOS나 Linux 터미널에서, 빈 폴더를 하나 만들어 그 안에서 진행합니다. Python 3.11 이상이 필요합니다.

```bash
mkdir s1-certify && cd s1-certify
python3 -m venv .venv
source .venv/bin/activate
python -m pip install s1ops
```

## 1단계: 모델 출력 기록 만들기

게시물이 운영 정책을 위반하는지 판단하는 모델 `moderation-v3`의 출력에 사람이 정답을 단 기록을 만듭니다. 기준을 정하는
데 쓸 2,000건(`s1-data/tune`)과, 기준을 정할 때 보지 않고 나중에 확인에만 쓸 3,000건(`s1-data/holdout`)입니다. 이 모델도
확신하는 만큼은 맞지 않습니다. `make_records.py`로 저장하고 실행하세요.

```python
import random
import s1ops as s1

rng = random.Random(11)
question = s1.NoulQuestion(instructions="이 게시물은 운영 정책을 위반하나요?")
qid = s1.question_id(question)


def write(path: str, start: int, n: int) -> None:
    rows = []
    for i in range(start, start + n):
        harmful = rng.random() < 0.3
        sure = rng.random() ** 0.5                       # 모델의 확신 정도
        right = rng.random() < 0.5 + 0.5 * sure ** 1.5   # 확신하는 만큼은 맞지 않습니다
        says_harmful = harmful if right else not harmful
        p = 0.5 + 0.5 * sure if says_harmful else 0.5 - 0.5 * sure
        rows.append(s1.build_record(
            dataset="posts", item_id=f"post-{i:05d}", question_id=qid, primitive="noul",
            model_requested="moderation-v3", model_served="moderation-v3",
            answer={"p": round(p, 4)}, label=harmful,
        ))
    print(path, s1.sync_records(path, rows))


write("s1-data/tune/records.jsonl", 0, 2000)       # 기준을 정할 기록
write("s1-data/holdout/records.jsonl", 2000, 3000)  # 기준을 정할 때 보지 않을 기록
```

**확인할 것:**

```text
s1-data/tune/records.jsonl SyncResult(inserted=2000, labels_filled=0, unchanged=0, total=2000)
s1-data/holdout/records.jsonl SyncResult(inserted=3000, labels_filled=0, unchanged=0, total=3000)
```

실제 모델이라면 `answer={"p": ...}`에 모델이 낸 "위반" 확률을, `label`에 사람이 확인한 정답을 넣으면 됩니다. 두 묶음은
같은 곳에서 무작위로 나눠야 하고, 같은 게시물이 양쪽에 들어가면 안 됩니다.

## 2단계: 흔한 방법으로 기준을 정하면 생기는 일

오류 예산을 5%로 놓고, 기준을 정할 때 쓴 기록에서 틀린 비율이 5% 이하가 되는 가장 낮은 확률을 고릅니다. 그다음
처음 보는 3,000건에 같은 기준을 적용해 봅니다. `check_policies`는 확인용 기록 가운데 그 정책이 세는 기록(같은 질문·모델의
답과 정답이 있는 기록)이 기준을 정할 때 쓴 게시물(같은 `dataset`과 `item_id`)이면 `HeldOutItemError`로 거부합니다.
게시물을 알아보는 단서는 이 ID뿐이라 같은 게시물에 다른 ID를 붙이면 걸러지지 않고, 세지 않는 기록은 검사하지 않습니다.
그러니 이 검사에 기대지 말고 두 묶음을 처음부터 따로 나누고, 한 게시물은 늘 같은 ID를 쓰세요.

```python
import s1ops as s1

records, source = s1.read_records_hashed("s1-data/tune/records.jsonl")
(group,) = s1.select(records).groups
plain = s1.tune_policy(group, error_budget=0.05, noul_routing="threshold", source_sha256=source)
s1.save_policies([plain], "s1-data/tune/policy_plain.json")
m = plain.metrics_on_split
print(f"기준 {plain.threshold:.4f}: 자동 처리 {m['accepted']}건 ({m['coverage']:.0%}), 틀린 비율 {m['accepted_error']:.1%}")

tuned, _ = s1.read_tuned_on("s1-data/tune/records.jsonl", [plain])
report = s1.check_policies(s1.read_records("s1-data/holdout/records.jsonl"), [plain], tuned)
(row,) = report["policies"]
print(f"처음 보는 기록에서: 자동 처리 {row['accepted']}건, 틀린 비율 {row['accepted_error']:.1%}, "
      f"95% 상한 {row['accepted_error_upper']:.1%}, 예산 충족 {row['meets_budget']}")
```

**확인할 것:**

```text
기준 0.9300: 자동 처리 512건 (26%), 틀린 비율 4.9%
처음 보는 기록에서: 자동 처리 778건, 틀린 비율 5.7%, 95% 상한 7.2%, 예산 충족 False
```

기준을 고른 2,000건에서는 틀린 비율이 4.9%로 예산 안이었지만, 처음 보는 기록에서는 5.7%입니다. 차이가 나는 이유는
두 가지가 겹칩니다. 관찰한 비율은 표본마다 흔들리고, 여러 후보 기준 가운데 이 표본에서 예산을 지킨 것을 고르면 그
흔들림 중 유리한 쪽을 고르기 쉽습니다. 어느 쪽 때문인지 이 숫자만으로 가를 수는 없지만, 어느 쪽이든 "기준을 고른
데이터에서 4.9%"는 새 데이터에서의 약속이 되지 못합니다. "95% 상한"은 처음 보는 기록에서 관찰한 수로 계산한
실제 오류율의 단측 95% 상한(Clopper-Pearson)이고, 이것이 예산 이하일 때 "예산 충족"이 `True`가 됩니다.

## 3단계: 인증된 기준 정하기

이번에는 같은 2,000건으로 기준을 **인증**합니다. 신뢰수준 0.95로 인증하면, 실제 오류율이 예산을 넘는 기준을 고를
확률이 5%(1 − 0.95) 이하로 묶입니다. 그 대가로 기준이 더 보수적이 됩니다.

예산(5%), 신뢰수준(0.95), 방법(`count`)은 **결과를 보기 전에 정해 두고 한 번만** 인증하세요. 여러 조합을 돌려 보고
마음에 드는 것을 고르면 그 선택은 인증이 세지 못해서 약속이 성립하지 않습니다. 이 튜토리얼에서 2단계를 먼저 돌린 것은
비교를 보여 주기 위해서이고, 운영에 쓸 인증은 3단계의 한 번뿐입니다. 4단계는 운영 결정과 상관없는 별도의 가상 실험입니다.

```python
import s1ops as s1

records, source = s1.read_records_hashed("s1-data/tune/records.jsonl")
(group,) = s1.select(records).groups
policy = s1.tune_policy(
    group, error_budget=0.05, noul_routing="threshold",
    certify=0.95, certify_method="count",       # 미리 정한 예산·신뢰수준·방법으로 한 번만
    source_sha256=source,
)
s1.save_policies([policy], "s1-data/tune/policy.json")
m, cert = policy.metrics_on_split, policy.metrics_on_split["certificate"]
print(f"인증됨: {cert['certified']}, 기준 {policy.threshold:.2f}")
print(f"자동 처리 {m['accepted']}건 ({m['coverage']:.0%}), 틀린 비율 {m['accepted_error']:.1%}")

tuned, _ = s1.read_tuned_on("s1-data/tune/records.jsonl", [policy])
report = s1.check_policies(s1.read_records("s1-data/holdout/records.jsonl"), [policy], tuned)
(row,) = report["policies"]
print(f"처음 보는 기록에서: 자동 처리 {row['accepted']}건, 틀린 비율 {row['accepted_error']:.1%}, "
      f"95% 상한 {row['accepted_error_upper']:.1%}, 예산 충족 {row['meets_budget']}")
```

**확인할 것:**

```text
인증됨: True, 기준 0.98
자동 처리 178건 (9%), 틀린 비율 1.1%
처음 보는 기록에서: 자동 처리 240건, 틀린 비율 1.2%, 95% 상한 3.2%, 예산 충족 True
```

인증된 기준은 0.98로, 2단계의 0.93보다 높습니다. 자동 처리 비율이 26%에서 9%로 크게 줄지만, 처음 보는 3,000건에서
틀린 비율이 1.2%이고 95% 상한도 3.2%로 예산 안입니다. 9%는 이번 한 번의 인증이 근거를 댈 수 있었던 자동 처리
비율입니다. 바로 아래 기준(0.97)이 예산을 넘는다는 뜻은 아니고, 2,000건으로는 그 기준을 인증할 만큼 증거가 모자랐다는
뜻입니다. 확인용 기록에서 더 낮은 기준이 좋아 보인다고 그 기준으로 바꾸면 그것도 한 번의 선택이 되어 약속이 사라집니다.
더 많이 자동 처리하려면 새로 정답 기록을 더 모아 다시 한 번 인증하거나, 모델을 개선하세요.

인증이 약속하는 것은 전제가 맞을 때 "예산을 넘는 기준을 고를 확률이 5% 이하"라는 것입니다. 전제는 이렇습니다
([자세히](REFERENCE.md#certify-a-threshold-before-automating)).

- 정답 있는 기록이 앞으로 들어올 데이터에서 무작위로, 서로 독립적으로 뽑혔고 정답이 맞습니다. 같은 사용자나 같은 글에서
  나온 기록이 많으면 함께 틀리기 쉬워서 약속이 약해집니다.
- 한 번만 인증합니다. 예산·신뢰수준·방법·버전을 바꿔 가며 여러 번 돌리고 가장 좋은 것을 고르지 않습니다.
- 저장된 기준을 손으로 고치지 않습니다.

운영 중 데이터가 달라지면 전제가 깨지므로 [드리프트](PYTHON.md#check-later-records-for-drift)를 함께 보세요.

## 4단계: 정답 데이터가 모자랄 때

정답 있는 기록이 300건뿐이었다면 어떨까요? 이 단계는 3단계와 별개인 가상 실험입니다. 실제로 300건으로 인증을 돌렸다가
실패해서 새 표본으로 다시 인증한다면, 새 표본이라도 그것은 또 한 번의 시도로 셉니다.

```python
import s1ops as s1

records = s1.read_records("s1-data/tune/records.jsonl")[:300]   # 정답이 300건뿐이라면
(group,) = s1.select(records).groups
policy = s1.tune_policy(group, error_budget=0.05, noul_routing="threshold", certify=0.95, certify_method="count")
cert = policy.metrics_on_split["certificate"]
print(f"인증됨: {cert['certified']}, 기준 {policy.threshold}")
nearest = cert.get("nearest")   # 인증되면 이 키가 없습니다
if nearest is not None:
    print(f"가장 가까운 기준 {nearest['threshold']:.2f}: 새로 정답을 달 기록 약 {nearest['records_needed']}건")
```

**확인할 것:**

```text
인증됨: False, 기준 None
가장 가까운 기준 0.95: 새로 정답을 달 기록 약 3100건
```

300건으로는 어떤 기준도 인증되지 않아, 정책은 모든 게시물을 사람 검토로 넘깁니다(`threshold`가 `None`). `nearest`는
후보 기준 가운데 인증에 필요한 정답 기록 수가 가장 적을 것으로 추정되는 기준과, 그 기록 수(`records_needed`, 정답 있는
기록 전체 수)의 **대략적인 계획**입니다. 작은 표본에서 정규 근사로 낸 추정이라 몇 배 틀릴 수 있고, 아무것도 증명하지
않습니다. 그 한 기준만 놓고 낸 계획이라, `count` 방법에서는 그보다 높은 기준이 먼저 실패해 이 기준까지 가지 못할 수도
있습니다. 또 `count` 방법에서는 처음 실패한 기준과 그보다 높은 기준만 후보로 봅니다(실패한 기준이 없었다면 전부).
그래서 가까운 후보가 없어 `nearest`가 `None`이어도, 그보다 낮은 기준까지 모두 가망이 없다는 뜻은 아닙니다.

이때는 기존 300건에 조금씩 더하면서 인증될 때까지 다시 돌리지 마세요. 돌릴 때마다 한 번의 시도가 되어 약속이 약해집니다.
`nearest`에 `note`가 없다면 **새 표본을 약 3,100건 한 번에** 모아 한 번 인증하는 것이 맞습니다. `note`는 필요한
**자동 처리 답**(정답 기록 전체가 아님)이 1만 건을 넘는다고 추정될 때 붙습니다. 그때 지금 자동 처리된 답이 적었다면
추정이 거칠어서, 더 큰 새 표본에서는 훨씬 적게 필요할 수도 있습니다. 자동 처리된 답이 많았는데도 그렇다면 모델을
개선하거나 예산을 높이는 것을 검토하세요([자세히](REFERENCE.md#certify-a-threshold-before-automating)).

## 운영에 적용하기

저장한 `s1-data/tune/policy.json`을 운영 코드에서 `DecisionGate`로 읽어 씁니다.

```python
import s1ops as s1

question = s1.NoulQuestion(instructions="이 게시물은 운영 정책을 위반하나요?")
gate = s1.DecisionGate.from_files("s1-data/tune/policy.json")
for p in (0.99, 0.60, 0.01):
    decision = gate.evaluate_noul(question_id=s1.question_id(question), model_served="moderation-v3", p_raw=p)
    print(p, decision.action)
```

**확인할 것:**

```text
0.99 ALLOW
0.6 ESCALATE
0.01 BLOCK
```

`ALLOW`는 "위반"으로 자동 처리, `BLOCK`은 "위반 아님"으로 자동 처리, `ESCALATE`는 사람 검토입니다. 기준 0.98이므로
0.99와 0.01(반대쪽 확률 0.99)은 자동 처리되고 0.60은 검토로 갑니다. 운영에서 예외 처리는
[LLM 분류 튜토리얼의 5단계](TUTORIAL_LLM_ROUTING_KO.md#5단계-운영-코드에서-쓰기)와 같습니다.

## 다음 단계

- 운영 중 자동 처리된 건이 실제로 얼마나 틀리는지 표본 검수로 확인하기: [실시간 결정 표본](REFERENCE.md#live-decision-sample-s1-policy-sample)
- 증명이 궁금하다면: [`count` 방법의 증명](CERTIFY_COUNT.md)
- 확률 자체를 보정하고 싶다면: [Python SDK](PYTHON.md#bring-your-own-records)
