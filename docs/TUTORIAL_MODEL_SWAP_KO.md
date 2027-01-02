# 튜토리얼: 공급사가 모델 버전을 바꿀 때 안전하게 갈아타기

[문서 목록](README.md) / [활용 사례](USE_CASES_KO.md)

**이런 분께:** System 1 모델을 운영하는 MLOps·플랫폼 엔지니어. 공급사가 별칭(`jev-latest`) 뒤의 모델을 새 버전으로 바꿨거나
바꿀 예정입니다. 새 버전이 더 좋다고 하지만, 지금 정책을 그대로 써도 되는지, 조용히 나빠지는 곳은 없는지 배포 전에
확인하고 싶습니다.

**끝나면 얻는 것:** 같은 문항에 두 버전이 답한 기록을 비교하는 방법, 운영 기록에서 모델이 바뀐 것을 잡아내는 드리프트
검사, 새 버전의 정책을 인증하고 확인하는 절차, 그리고 이 검사를 CI에서 자동으로 돌리는 설정.

**걸리는 시간:** 25분. 1~4단계는 pip으로 설치한 SDK만 씁니다. 5단계의 CI 설정은 Docker 이미지의 `s1` 명령을 씁니다.
데이터는 시드를 고정한 가상 데이터입니다.

## 준비

macOS나 Linux 터미널에서, 빈 폴더를 하나 만들어 그 안에서 진행합니다. Python 3.11 이상이 필요합니다.

```bash
mkdir s1-model-swap && cd s1-model-swap
python3 -m venv .venv
source .venv/bin/activate
python -m pip install s1ops
```

## 1단계: 두 버전의 기록 만들기

환불 문의 판단에 `jev-latest`를 부르고 있고, 그 뒤의 모델이 `jev-1.13.0`에서 `jev-1.14.0`으로 바뀌는 상황입니다. 만드는 기록은
다섯 개입니다. 모두 사람이 확인한 정답이 있습니다.

| 파일 | 내용 |
| --- | --- |
| `reference.jsonl` | 지난달 1.13.0의 기록 2,000건. 지금 정책을 정한 기록이자 드리프트의 기준 |
| `eval-1.13.jsonl`, `eval-1.14.jsonl` | 같은 평가 문항 1,000건에 두 버전이 각각 답한 기록 |
| `tune-1.14.jsonl`, `holdout-1.14.jsonl` | 1.14.0의 기록 1,000건씩. 새 정책을 정하는 데 하나, 확인하는 데 하나 |

가상의 1.14.0은 1.13.0보다 조금 더 정확하지만 훨씬 더 자신 있게 답합니다. 실제 버전 교체에서 자주 보이는 모습입니다.
`make_records.py`로 저장하고 실행하세요.

```python
import random
import s1ops as s1

rng = random.Random(33)
question = s1.NoulQuestion(instructions="이 문의는 환불을 요청하나요?")
qid = s1.question_id(question)


def answer(i: int, is_refund: bool, model: str) -> float:
    """같은 문의는 두 버전에게 비슷하게 어렵습니다. jev-1.14.0은 조금 더 정확하지만 훨씬 더 자신 있게 답합니다."""
    item = random.Random(i)                          # 문의마다 정해진 난이도
    hard, luck = item.random(), item.random()
    new = model == "jev-1.14.0"
    sure = hard ** (0.25 if new else 0.5)
    right = luck < 0.5 + 0.5 * sure ** (2.2 if new else 1.5) + (0.03 if new else 0.0)
    says_yes = is_refund if right else not is_refund
    return round(0.5 + 0.5 * sure if says_yes else 0.5 - 0.5 * sure, 4)


def record(i: int, model: str, is_refund: bool, labeled: bool) -> dict:
    return s1.build_record(
        dataset="tickets", item_id=f"t-{i:05d}", question_id=qid, primitive="noul",
        model_requested="jev-latest", model_served=model, answer={"p": answer(i, is_refund, model)},
        **({"label": is_refund} if labeled else {}),
    )


truth = {i: rng.random() < 0.35 for i in range(5000)}
# 지난달 1.13.0의 기록(정답 있음): 지금 정책을 정한 기준 기록
s1.sync_records("s1-data/reference.jsonl", [record(i, "jev-1.13.0", truth[i], True) for i in range(0, 2000)])
# 같은 평가 문항 1,000건에 두 버전이 각각 답한 기록(정답 있음)
s1.sync_records("s1-data/eval-1.13.jsonl", [record(i, "jev-1.13.0", truth[i], True) for i in range(2000, 3000)])
s1.sync_records("s1-data/eval-1.14.jsonl", [record(i, "jev-1.14.0", truth[i], True) for i in range(2000, 3000)])
# 새 버전의 정답 있는 기록 2,000건: 1.14.0의 정책을 정하고 확인할 기록
s1.sync_records("s1-data/tune-1.14.jsonl", [record(i, "jev-1.14.0", truth[i], True) for i in range(3000, 4000)])
s1.sync_records("s1-data/holdout-1.14.jsonl", [record(i, "jev-1.14.0", truth[i], True) for i in range(4000, 5000)])
print("기록 다섯 개를 만들었습니다")
```

**확인할 것:**

```text
기록 다섯 개를 만들었습니다
```

## 2단계: 같은 문항에서 두 버전 비교하기

같은 문항(`dataset`, `item_id`, 질문)끼리 짝을 지어 두 버전의 답을 비교합니다.

```python
import s1ops as s1

report = s1.compare_records("s1-data/eval-1.13.jsonl", "s1-data/eval-1.14.jsonl")
(q,) = report["questions"]
print(f"짝지은 문항 {q['n']}건, 답이 뒤집힌 비율 {q['flip_rate']:.1%}")
p = q["mcnemar"]["p"]
print(f"정확도 1.13.0 {q['primary_accuracy']:.1%} -> 1.14.0 {q['shadow_accuracy']:.1%}, "
      f"McNemar p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}")
print(f"그대로 바꿔도 되는가(replaceable): {q['replaceable']}")
```

**확인할 것:**

```text
짝지은 문항 1000건, 답이 뒤집힌 비율 6.5%
정확도 1.13.0 79.8% -> 1.14.0 86.3%, McNemar p < 0.001
그대로 바꿔도 되는가(replaceable): False
```

1.14.0이 정확도는 6.5%p 높고, McNemar 검정으로 봐도 우연으로 보기 어려운 차이입니다. 그런데 `replaceable`은 `False`입니다.
s1ops의 기본 기준은 "답이 뒤집힌 문항이 3% 이하일 것, 그리고 정답 있는 짝이 있으면 정확도가 2%p 넘게 떨어지지 않을 것"인데,
6.5%의 문항에서 답이 바뀌었기 때문입니다. 예/아니오 질문에서 "뒤집혔다"는 두 버전의 `p >= 0.5` 판단이 다르다는 뜻이고,
좋아진 쪽으로 바뀐 것도 뒤집힌 것으로 셉니다. 그러니 `False`는 "새 버전이 나쁘다"가 아니라 "기존
결정과 같다고 보고 그대로 갈아 끼울 수는 없다"는 뜻입니다. 기준은 `max_flip_rate`, `max_accuracy_drop`으로 바꿀 수 있습니다.

## 3단계: 운영 기록에서 모델이 바뀐 것을 잡아내기

정답이 없는 운영 기록으로도 모델 교체를 알아챌 수 있습니다. 지난달 기록을 기준으로, 새 버전이 답한 기록을 비교합니다.
여기서는 `eval-1.14.jsonl`을 최근 운영 기록으로 씁니다. 최근 기록에는 정답이 없어도 되고, 아래의 모델 교체·분포 변화 경고는
정답과 상관없이 나옵니다.

```python
import s1ops as s1

audit = s1.audit_drift("s1-data/reference.jsonl", "s1-data/eval-1.14.jsonl")
(q,) = audit["questions"]
print(f"상태 {q['status']}, 모델 바뀜: {q['model_drift_detected']} ({q['ref_models']} -> {q['cur_models']})")
print(f"환불일 확률 p의 중앙값 {q['quantiles_ref']['p50']:.2f} -> {q['quantiles_cur']['p50']:.2f}, PSI {q['psi']:.2f}")
for alert in q["alerts"]:
    print(" -", alert)
```

**확인할 것:**

```text
상태 CRITICAL, 모델 바뀜: True (['jev-1.13.0'] -> ['jev-1.14.0'])
환불일 확률 p의 중앙값 0.30 -> 0.18, PSI 0.55
 - model_served changed from ['jev-1.13.0'] to ['jev-1.14.0']; existing fits.json and policy.json are invalidated
 - 1000/1000 current records have model_requested != model_served
 - severe probability distribution shift: PSI=0.553 >= 0.25 (p < 0.01, n_ref=2000, n_cur=1000)
```

경고가 세 가지입니다.

- 답한 모델이 1.13.0에서 1.14.0으로 바뀌었고, 그래서 기존 보정(`fits.json`)과 정책(`policy.json`)은 더 이상 맞지 않습니다.
- 요청한 이름(`jev-latest`)과 답한 이름이 다릅니다. 별칭으로 부르면 늘 그렇지만, 별칭 뒤의 버전이 언제 바뀌었는지 알려면
  기록에 실제 버전 이름이 남아 있어야 합니다. 기록을 만들 때 `model_served`에는 응답이 알려 준 실제 버전을 넣으세요.
- 확률 분포가 크게 움직였습니다(PSI 0.55). 새 버전이 더 자신 있게 답하기 때문입니다.

드리프트는 답이 **달라졌다**는 것을 보여 줄 뿐 **틀렸다**는 것은 보여 주지 못합니다. 정확도는 2단계처럼 정답 있는 기록으로 봐야 합니다.

## 4단계: 새 버전의 정책 정하기

정책은 모델 버전마다 따로입니다. 1.13.0 정책에 1.14.0의 답을 넣으면 게이트가 받지 않습니다. 1.14.0의 정답 있는 기록으로
정책을 새로 인증하고, 기준을 정할 때 보지 않은 기록으로 확인합니다.

```python
import s1ops as s1

question = s1.NoulQuestion(instructions="이 문의는 환불을 요청하나요?")
qid = s1.question_id(question)

# 지금 쓰는 1.13.0 정책을 1.14.0의 답에 그대로 쓰면
records, source = s1.read_records_hashed("s1-data/reference.jsonl")
(group,) = s1.select(records, allow_model_mismatch=True).groups
old = s1.tune_policy(group, error_budget=0.05, noul_routing="threshold", source_sha256=source)
s1.save_policies([old], "s1-data/policy-1.13.json")
try:
    s1.DecisionGate([old]).evaluate_noul(question_id=qid, model_served="jev-1.14.0", p_raw=0.99)
except s1.ModelServedMismatchError:
    print("1.13.0 정책: 1.14.0의 답은 받지 않습니다 (ModelServedMismatchError)")

# 1.14.0의 정책을 새로 인증하고, 기준을 정할 때 보지 않은 기록으로 확인합니다
records, source = s1.read_records_hashed("s1-data/tune-1.14.jsonl")
(group,) = s1.select(records, allow_model_mismatch=True).groups
new = s1.tune_policy(group, error_budget=0.05, noul_routing="threshold",
                     certify=0.95, certify_method="count", source_sha256=source)
s1.save_policies([new], "s1-data/policy-1.14.json")
tuned, _ = s1.read_tuned_on("s1-data/tune-1.14.jsonl", [new])
(row,) = s1.check_policies(s1.read_records("s1-data/holdout-1.14.jsonl"), [new], tuned)["policies"]
print(f"1.14.0 정책: 인증 {new.metrics_on_split['certificate']['certified']}, 기준 {new.threshold:.2f}")
print(f"처음 보는 1,000건에서 자동 처리 {row['coverage']:.0%}, 틀린 비율 {row['accepted_error']:.1%} "
      f"(95% 상한 {row['accepted_error_upper']:.1%}), 예산 충족 {row['meets_budget']}")
```

**확인할 것:**

```text
1.13.0 정책: 1.14.0의 답은 받지 않습니다 (ModelServedMismatchError)
1.14.0 정책: 인증 True, 기준 0.96
처음 보는 1,000건에서 자동 처리 30%, 틀린 비율 2.0% (95% 상한 4.0%), 예산 충족 True
```

게이트가 옛 정책으로 새 버전의 답을 판단하지 않는 것은 의도된 동작입니다. 옛 정책이 예산을 지킨다는 근거는 1.13.0의
기록에서 나왔으므로, 모델이 바뀌면 그 근거가 새 버전으로 옮겨 가지 않습니다. 3단계의 분포 변화만으로는 확률의 의미(보정)가
바뀌었는지 알 수 없습니다(들어오는 문의의 구성이 달라져도 분포는 움직입니다). 그것은 정답 있는 기록으로 따로 확인해야 하고,
새 정책을 정답 있는 1.14.0 기록으로 정하는 이유가 그것입니다. 새 정책은 인증됐고 처음 보는 1,000건에서도 예산 안입니다.
인증의 전제와 읽는 법은 [인증 튜토리얼](TUTORIAL_CERTIFY_KO.md)에 있습니다.

배포는 이 순서로 합니다. 1.14.0 정책 파일을 운영에 먼저 올리고, 공급사 쪽 버전이 바뀐 것이 확인되면 게이트가 새 정책으로
판단합니다. 그 사이 옛 버전이 답한 건은 옛 정책이 판단하도록 두 정책을 한 게이트에 함께 넣을 수 있습니다
(`DecisionGate([old, new])`, 모델 버전이 다르면 한 질문에 정책이 둘이어도 됩니다).

## 5단계: CI에서 자동으로 확인하기

2~4단계를 손으로 할 필요는 없습니다. Docker 이미지의 `s1` 명령은 결과를 종료 코드로 알려 주므로 CI가 배포를 멈출 수 있습니다.

| 명령 | 실패 코드 | 실패하는 때 |
| --- | --- | --- |
| `s1 policy check ... --require-budget` | 5 | 정책이 보지 않은 정답 기록에서 예산을 지킨다고 보일 수 없을 때 |
| `s1 drift ... --fail-on-critical` | 4 | 한 질문이라도 `CRITICAL`일 때(모델 교체 포함) |

정책 PR마다 아래 작업이 돌게 하고, 저장소 설정(브랜치 보호 규칙이나 ruleset)에서 이 `check` 작업을 **필수 상태 검사**로
지정하세요. 그래야 새 정책이 확인용 기록에서 예산을 못 지킬 때 병합이 막힙니다. 작업을 돌리기만 해서는 실패해도 병합할 수 있습니다. 파일은 저장소의 `s1/`
폴더에 둔다고 가정합니다.

```yaml
name: policy
on: pull_request
permissions:
  contents: read
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - name: The new policy keeps its error budget
        run: |
          docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/s1:/data:ro" ghcr.io/memtomem/s1ops-community:0.30.0 \
            s1 policy check holdout-1.14.jsonl --policy policy-1.14.json --tuned-on tune-1.14.jsonl --require-budget
```

드리프트는 매일 정해진 시각에 돌려, 별칭 뒤의 버전이 예고 없이 바뀌면 알림을 받게 하세요. 설정 전체와 주의할 점(확인용
파일을 PR이 고칠 수 없게 하기, 통과할 때까지 확인용 파일로 다시 정하지 않기)은 [CI에서 확인하기](CI.md)에 있습니다.

## 다음 단계

- 새 정책이 운영에서 실제로 얼마나 틀리는지 주기적으로 확인하기: [자동 처리된 결정 표본 검수](TUTORIAL_LIVE_REVIEW_KO.md)
- 직접 학습한 체크포인트를 승격할 때의 한 번에 도는 검사(`s1 promote`): [학습과 승격](TRAINING.md)
