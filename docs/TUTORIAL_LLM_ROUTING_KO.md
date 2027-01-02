# 튜토리얼: LLM 분류 답을 믿을지 사람에게 넘길지 정하기

[문서 목록](README.md) / [활용 사례](USE_CASES_KO.md)

**이런 분께:** GPT 같은 LLM에 "이 문의는 환불 요청인가요?"처럼 예/아니오로 묻는 기능을 이미 만들었거나
만들 참인 개발자. 대부분은 맞지만 가끔 틀리고, 틀린 답이 그대로 처리되면 곤란합니다. 그렇다고 전부
사람이 다시 보면 LLM을 쓴 의미가 없죠.

**끝나면 얻는 것:** LLM 답마다 "이대로 처리" 또는 "사람 검토"를 고르는 코드 열 줄 남짓과, 그 기준이
되는 정책 파일(`policy.json`). 기준은 "자동 처리한 답 가운데 틀린 비율을 5% 안으로"처럼 오류율로 정합니다.

**걸리는 시간:** 20분. API 키와 Docker는 필요 없습니다. LLM 호출 기록은 시드를 고정한 가상 데이터로 만들어
누가 실행해도 같은 숫자가 나옵니다.

## 어떻게 동작하나요

LLM에 `logprobs=True`를 주고 물으면 답의 토큰(글자 조각)마다 그 토큰이 나올 확률의 로그 값이 함께 옵니다.
`top_logprobs`를 주면 그 자리에 올 수 있었던 다른 후보 토큰들의 값도 옵니다. "Yes"가 97%였는지 55%였는지,
"No"는 몇 %였는지 알 수 있는 것이죠. s1ops는 이 값으로 세 가지를 합니다.

1. 호출 기록을 s1ops 기록(`s1-record/1`)으로 바꿉니다. `"Yes"`, `" yes"`처럼 모양만 다른 토큰은 합쳐서 세고,
   Yes와 No 후보의 확률만으로 다시 나눠 합이 1이 되게 합니다. 이렇게 합친 Yes 쪽 확률과 No 쪽 확률 가운데
   큰 쪽이 s1ops가 보는 "답"이고, 그 확률이 "확신"입니다. LLM이 실제로 뽑은 토큰과 드물게 다를 수 있는데,
   그때도 s1ops는 확률이 큰 쪽을 답으로 봅니다. 기준도 이 규칙으로 정하고 운영에서도 같은 규칙을 씁니다.
2. 사람이 정답을 확인한 기록으로, 확률이 얼마 이상일 때 믿어도 되는지 기준을 정합니다.
3. 운영 코드에서 새 답이 올 때마다 그 기준으로 자동 처리할지 사람에게 넘길지 고릅니다.

## 준비

macOS나 Linux 터미널에서, 빈 폴더를 하나 만들어 그 안에서 진행합니다. Python 3.11 이상이 필요합니다.
이 튜토리얼이 쓰는 `record_from_chat_completion`은 0.30.0 다음 릴리스에 들어갑니다. 그 전까지는 저장소에서
설치하세요.

```bash
mkdir s1-llm-routing && cd s1-llm-routing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "s1ops @ git+https://github.com/memtomem/s1ops"
```

실제 서비스에서는 LLM을 아래처럼 부릅니다. 핵심은 `logprobs=True`와 `top_logprobs`이고, 답을 한 단어로
제한하는 것입니다. **이 튜토리얼에서는 이 코드를 실행하지 않습니다.**

```python
# 참고: 실제 호출 코드입니다. 튜토리얼에서는 아래 1단계의 가상 기록을 씁니다.
from openai import OpenAI

PROMPT = "이 문의는 환불을 요청하나요? Yes 또는 No로만 답하세요."   # s1.NoulQuestion에도 이 값을 씁니다
client = OpenAI()
completion = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": ticket_text},
    ],
    max_tokens=1,
    logprobs=True,
    top_logprobs=5,
)
```

`top_logprobs`는 5 이상으로 주세요. 응답에 후보가 하나뿐이면 반대 답과 비교할 수 없어서 s1ops가 그 응답을 읽지
않고 `LogprobsError`(`missing_logprobs`)를 냅니다. 대개 호출 설정 문제이므로, 2단계의 `on_unmatched="error_record"`를
주어도 실패 기록으로 바꾸지 않고 오류를 냅니다. 또 응답에 No 쪽 후보가 하나도 없으면 No의 확률을 0으로 계산하니,
No 쪽 후보까지 보일 만큼 넉넉히 주는 것이 좋습니다.

## 1단계: 호출 기록 600건과 검토 결과 400건 만들기

가상의 CS 문의 600건을 LLM이 판단한 기록(`calls.jsonl`)과, 그중 앞의 400건을 사람이 확인한 결과
(`reviewed.jsonl`)를 만듭니다. 이 LLM은 대체로 맞지만 스스로 확신하는 만큼은 맞지 않습니다. 또 100건에 한 번은
답은 Yes나 No로 했지만, 그 자리에 전혀 다른 토큰(`"I"`, 문장을 시작하는 말)이 올 확률이 60%나 됐던 흔들린 호출입니다.

`make_calls.py`로 저장하고 `python make_calls.py`로 실행하세요.

```python
import json
import math
import random

rng = random.Random(7)


def completion(p_yes: float, junk: float) -> dict:
    """gpt-4o-mini가 logprobs=True, top_logprobs=5로 "Yes"나 "No"를 답했을 때의 응답."""
    rest = 1 - junk
    probs = {"Yes": p_yes * rest * 0.9, " yes": p_yes * rest * 0.1,
             "No": (1 - p_yes) * rest * 0.9, " no": (1 - p_yes) * rest * 0.1, "I": junk}
    token = "Yes" if p_yes >= 0.5 else "No"
    top = [{"token": t, "logprob": math.log(max(p, 1e-9))} for t, p in probs.items()]
    return {
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": token},
            "logprobs": {"content": [{"token": token, "logprob": math.log(probs[token]), "top_logprobs": top}]},
        }],
    }


with open("calls.jsonl", "w", encoding="utf-8") as log, open("reviewed.jsonl", "w", encoding="utf-8") as reviewed:
    for i in range(600):
        is_refund = rng.random() < 0.4
        sure = rng.random() ** 0.3                     # 대부분의 문의에 확신하지만
        right = rng.random() < 0.5 + 0.5 * sure ** 2   # 확신하는 만큼은 맞지 않습니다
        says_yes = is_refund if right else not is_refund
        p_yes = 0.5 + 0.5 * sure if says_yes else 0.5 - 0.5 * sure
        junk = 0.6 if i % 100 == 99 else 0.01          # 100건에 한 번은 다른 토큰에 60%가 갑니다
        log.write(json.dumps({"id": f"t-{i:03d}", "completion": completion(p_yes, junk)}) + "\n")
        if i < 400:                                     # 앞의 400건은 사람이 확인했습니다
            reviewed.write(json.dumps({"id": f"t-{i:03d}", "label": is_refund}) + "\n")
print("calls.jsonl 600건, reviewed.jsonl 400건")
```

**확인할 것:**

```text
calls.jsonl 600건, reviewed.jsonl 400건
```

## 2단계: s1ops 기록으로 바꾸기

호출 기록마다 `record_from_chat_completion`으로 기록 한 줄을 만들고, 사람이 확인한 건에는 정답(`label`)을
붙입니다. `sync_records`는 같은 결정(같은 `item_id`·질문·모델 버전)을 같은 답으로 다시 넣으면 중복으로 쌓지 않고
없던 정답만 채웁니다. 그래서 정답이 나중에 더 생기면 같은 호출 기록으로 이 스크립트를 다시 실행하면 됩니다. 같은
결정에 다른 답을 넣으면 충돌로 거부되니, 같은 문의를 LLM에 다시 물은 새 답은 다른 `item_id`로 넣으세요. `to_records.py`로 저장하고 실행하세요.

```python
import json
import s1ops as s1

question = s1.NoulQuestion(instructions="이 문의는 환불을 요청하나요? Yes 또는 No로만 답하세요.")
labels = {}
with open("reviewed.jsonl", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        if labels.get(row["id"], row["label"]) != row["label"]:
            raise SystemExit(f"{row['id']}: reviewed.jsonl에 서로 다른 정답이 두 번 있습니다")
        labels[row["id"]] = row["label"]

rows = []
with open("calls.jsonl", encoding="utf-8") as f:
    for line in f:
        call = json.loads(line)
        extra = {"label": labels[call["id"]]} if call["id"] in labels else {}
        rows.append(s1.record_from_chat_completion(
            call["completion"], dataset="refunds", item_id=call["id"], question=question,
            model_requested="gpt-4o-mini", on_unmatched="error_record", **extra,
        ))
print(s1.sync_records("s1-data/refunds/records.jsonl", rows))
print("답하지 못한 호출:", sum(r["model_served"] is None for r in rows))
```

**확인할 것:**

```text
SyncResult(inserted=600, labels_filled=0, unchanged=0, total=600)
답하지 못한 호출: 6
```

"답하지 못한 호출" 6건은 1단계에서 만든 흔들린 호출입니다. 답은 Yes나 No였지만 Yes와 No 후보를 다 합쳐도
확률이 40%밖에 되지 않아(기본 하한 `min_mass=0.5` 미만) 그 비율을 믿을 수 없습니다. `on_unmatched="error_record"`를
주었기 때문에 이런 호출은 오류를 내지 않고 "실패한 호출"(`model_served`가 비어 있고 `error_code`가
`low_mass`)로 남습니다. 빼 버리지 않고 남기는 이유는, 운영에서 이런 답이 얼마나 자주 나오는지도 알아야
하기 때문입니다.

질문 문장(`instructions`)은 실제 시스템 프롬프트와 똑같이 적으세요. s1ops는 이 문장으로 질문 ID를 만들어서,
문장이 한 글자라도 바뀌면 다른 질문으로 따로 셉니다. 단, s1ops는 실제로 보낸 프롬프트를 볼 수 없고 `NoulQuestion`에
적은 문장만 압니다. 운영 코드에서는 위 참고 코드의 `PROMPT`처럼 한 상수를 만들어 API 호출과 `NoulQuestion`에 함께
쓰세요. 그래야 프롬프트를 고쳤을 때 옛 정책이 조용히 계속 쓰이지 않고, 5단계의 게이트가 정책 없음(`KeyError`)으로
사람 검토에 넘깁니다.

## 3단계: LLM이 스스로 말하는 만큼 맞는지 보기

```python
import s1ops as s1

MODEL = "gpt-4o-mini-2024-07-18"              # 실제로 답한 모델 버전
records = s1.read_records("s1-data/refunds/records.jsonl")
groups = s1.select(records, allow_model_mismatch=True).groups   # 정답이 있는 기록을 모델 버전별로
group = next(g for g in groups if g.model_served == MODEL)
confidence = group.P.max(axis=1)              # 확률이 더 큰 쪽 답의 확률
correct = group.P.argmax(axis=1) == group.y
print(f"정답 있는 기록 {group.n}건")
print(f"평균 확신 {confidence.mean():.1%}, 실제 정확도 {correct.mean():.1%}")
```

**확인할 것:**

```text
정답 있는 기록 396건
평균 확신 87.4%, 실제 정확도 81.6%
```

정답이 있는 400건 가운데 답하지 못한 4건을 빼면 396건입니다. 이 LLM은 평균 87.4% 확신하지만 실제로는
81.6%만 맞습니다(여기서 확신은 합친 Yes·No 확률 가운데 큰 쪽입니다). **확률을 그대로 믿으면 안 된다**는 뜻이고, 그래서 다음 단계에서 기준을 실제 정답으로 정합니다.

`select`는 기본으로, 요청한 모델 이름과 실제로 답한 모델 이름이 다른 기록을 빼 둡니다(빠진 건수는
`select(...).model_mismatch`로 볼 수 있습니다). 여기서는 요청한 이름이 별칭 `gpt-4o-mini`이고 OpenAI가 실제
버전 이름 `gpt-4o-mini-2024-07-18`을 돌려주었기 때문에, 그대로 두면 모든 기록이 빠집니다.
`allow_model_mismatch=True`는 이 차이가 예상된 것이니 그 기록도 넣으라는 뜻입니다. `select`는 실제로 답한 모델
버전마다 따로 묶으므로, 버전이 둘 이상이면 묶음도 둘 이상입니다. 그래서 `MODEL`로 기준을 정할 버전을 골랐습니다. s1ops는 실제로 답한 모델 기준으로 묶기 때문에, 나중에 OpenAI가 별칭 뒤의 버전을 바꾸면 그 기록은
다른 모델로 따로 셉니다.

## 4단계: 자동 처리 기준 정하기

"자동 처리한 답 가운데 틀린 비율"을 **오류 예산**이라고 부릅니다. 예산을 5%와 10%로 놓고 각각 기준 확신과
자동 처리 건수를 비교한 뒤, 5% 정책을 파일로 저장합니다.

```python
import s1ops as s1

MODEL = "gpt-4o-mini-2024-07-18"
records, source = s1.read_records_hashed("s1-data/refunds/records.jsonl")
groups = s1.select(records, allow_model_mismatch=True).groups
group = next(g for g in groups if g.model_served == MODEL)
for budget in (0.05, 0.10):
    policy = s1.tune_policy(group, error_budget=budget, noul_routing="threshold", source_sha256=source)
    m = policy.metrics_on_split
    if policy.threshold is None:   # 어떤 기준으로도 예산을 지킬 수 없으면 모두 사람 검토
        print(f"오류 예산 {budget:.0%}: 기준 없음, 모두 사람 검토")
    else:
        print(f"오류 예산 {budget:.0%}: 기준 확신 {policy.threshold:.4f}, "
              f"자동 처리 {m['accepted']}건 ({m['coverage']:.0%}), 그중 틀린 답 {m['errors']}건")
    if budget == 0.05:
        s1.save_policies([policy], "s1-data/refunds/policy.json")
```

**확인할 것:**

```text
오류 예산 5%: 기준 확신 0.9711, 자동 처리 82건 (21%), 그중 틀린 답 4건
오류 예산 10%: 기준 확신 0.8691, 자동 처리 235건 (59%), 그중 틀린 답 23건
```

예산 5%에서는 확률이 더 큰 쪽 답의 확률이 기준(약 0.9711) 이상일 때만 자동 처리합니다. 기준 확신은 소수
다섯째 자리에서 반올림해 넷째 자리까지 보인 값이므로, 운영에서 0.97처럼 손으로 옮겨 적지 말고 저장된 `policy.json`을 그대로 쓰세요. 396건 가운데 82건(21%)이고, 그중 4건이
틀렸습니다(4.9%). 예산을 10%로 늘리면 자동 처리가 235건(59%)으로 늘지만 틀린 답도 23건이 됩니다. 어느 쪽이
맞는지는 틀린 환불 처리 한 건의 비용과 사람이 한 건을 검토하는 비용을 비교해서 정하세요. 내 데이터에서는 어떤
기준으로도 예산을 지킬 수 없을 수도 있습니다. 그때는 "기준 없음, 모두 사람 검토"가 나오고, 저장된 정책은 모든
답을 사람에게 넘깁니다.

> [!WARNING]
> 이 숫자는 **기준을 고를 때 쓴 바로 그 396건**에서 잰 값입니다. 처음 보는 문의에서는 틀린 비율이 이보다 높을
> 수 있습니다. 근거가 필요하면 [기준을 인증하세요](REFERENCE.md#certify-a-threshold-before-automating). 신뢰수준을
> 95%로 인증하면, 실제 오류율이 예산을 넘는 기준을 고를 확률이 5%(1 − 0.95) 이하로 묶입니다. 전제가 있습니다.
> 정답 있는 기록이 앞으로 들어올 문의에서 서로 독립적으로 무작위로 뽑혔고, 정답이 맞고, 예산과 방법을 미리 하나로
> 정해 한 번만 인증해야 합니다. 위처럼 예산 여러 개를 비교한 뒤 마음에 드는 것을 고르면 그 약속은 성립하지 않습니다.
> 인증해도 앞으로 관찰될 오류가 늘 5% 안이라는 뜻은 아닙니다. 기준을 고를 때 쓰지 않은 기록으로 [다시 확인하는 방법](PYTHON.md#check-a-policy-on-held-out-records)도 있습니다.

## 5단계: 운영 코드에서 쓰기

이제 새 답이 올 때마다 정책으로 판단합니다. 아래 `next_step` 함수가 운영 코드에 들어갈 부분입니다. 답을 읽을 때도
2단계와 같은 `record_from_chat_completion`을 써서, 모델의 거부나 콘텐츠 필터, logprobs 누락, 공백이 아닌 토큰이
둘 이상인 답을 같은 규칙으로 걸러 냅니다. 나머지는 아직 아무도 보지 않은 200건(401번째부터)과 이상한 응답 세 가지에 적용해
결과를 세는 코드입니다. `route.py`로 저장하고 실행하세요.

```python
import json
import s1ops as s1

question = s1.NoulQuestion(instructions="이 문의는 환불을 요청하나요? Yes 또는 No로만 답하세요.")
gate = s1.DecisionGate.from_files("s1-data/refunds/policy.json")


def next_step(ticket_id: str, completion: dict) -> str:
    """LLM의 답 하나를 받아 자동 처리할지, 사람에게 넘길지 정합니다."""
    try:
        # 2단계와 같은 검사: 거부, 콘텐츠 필터, logprobs 누락, 여러 토큰 답을 모두 걸러 냅니다.
        record = s1.record_from_chat_completion(
            completion, item_id=ticket_id, question=question, model_requested="gpt-4o-mini",
        )
        decision = gate.evaluate_noul(
            question_id=record["question_id"], model_served=record["model_served"], p_raw=record["p"],
        )
    except (s1.ModelServedMismatchError, KeyError):   # 정책에 없는 모델 버전이나 바뀐 질문 문장
        return "사람 검토 (정책에 없는 모델이나 질문)"
    except ValueError:           # LogprobsError를 포함해, 읽을 수 없는 응답
        return "사람 검토 (답을 읽을 수 없음)"
    if decision.escalated:
        return "사람 검토"
    return "환불 절차 시작" if decision.predicted else "일반 문의로 분류"


with open("calls.jsonl", encoding="utf-8") as f:
    calls = [json.loads(line) for line in f][400:]   # 아직 아무도 보지 않은 200건
steps = [next_step(call["id"], call["completion"]) for call in calls]
for step in ("환불 절차 시작", "일반 문의로 분류", "사람 검토", "사람 검토 (답을 읽을 수 없음)"):
    print(f"{step}: {steps.count(step)}건")

# 운영에서 만날 수 있는 이상한 응답 세 가지
filtered = json.loads(json.dumps(calls[0]["completion"]))
filtered["choices"][0]["finish_reason"] = "content_filter"
no_logprobs = json.loads(json.dumps(calls[0]["completion"]))
no_logprobs["choices"][0]["logprobs"] = None
new_model = json.loads(json.dumps(calls[0]["completion"]))
new_model["model"] = "gpt-4o-mini-2025-01-01"
for name, odd in (("콘텐츠 필터", filtered), ("logprobs 없음", no_logprobs), ("새 모델 버전", new_model)):
    print(f"{name}: {next_step('t-odd', odd)}")
```

**확인할 것:**

```text
환불 절차 시작: 8건
일반 문의로 분류: 20건
사람 검토: 170건
사람 검토 (답을 읽을 수 없음): 2건
콘텐츠 필터: 사람 검토 (답을 읽을 수 없음)
logprobs 없음: 사람 검토 (답을 읽을 수 없음)
새 모델 버전: 사람 검토 (정책에 없는 모델이나 질문)
```

200건 가운데 28건은 사람 없이 처리되고 172건이 검토로 갑니다. 이상한 응답은 모두 검토로 갑니다. 운영 코드에서는
세 가지를 지켜 주세요.

- **`escalated`를 먼저 확인하세요.** 사람 검토로 넘어간 답에도 `predicted` 값이 들어 있습니다.
- **판단할 수 없을 때는 사람에게 넘기세요.** `record_from_chat_completion`은 읽을 수 없는 응답에 `ValueError`
  (`LogprobsError` 포함)를 내고, `evaluate_noul`은 정책에 없는 모델이 답하면 `ModelServedMismatchError`를, 질문
  문장(`NoulQuestion`)이 바뀌어 정책이 없으면 `KeyError`를 냅니다. 위 코드처럼 모두 잡아 검토 큐로 보내세요. OpenAI가 별칭 뒤의
  버전을 바꾸거나 프롬프트를 고치면 이 오류가 나므로, 새 기록으로 기준을 다시 정해야 한다는 신호로 쓰면 됩니다.
- **원래 답과 검토 결과를 모두 남기세요.** 사람이 확인한 결과를 2단계처럼 `label`로 붙여 두면 기준을 다시 정할
  재료가 됩니다.

## 내 데이터로 바꾸려면

가상 데이터와 섞이지 않도록 **새 폴더에서** 시작하세요. 바꿀 곳은 단계마다 이렇습니다.

| 단계 | 튜토리얼에서 | 실제 데이터에서 |
| --- | --- | --- |
| 1 | `make_calls.py`가 가상 기록을 만듦 | 운영 코드가 호출할 때마다 `{"id": 문의 번호, "completion": completion.model_dump()}`를 `calls.jsonl`에 한 줄씩 남기고, 사람이 확인한 결과를 `{"id": ..., "label": true}` 형식으로 `reviewed.jsonl`에 적음. `id`는 두 파일에서 같은 번호여야 정답이 붙음 |
| 2 | 그대로 | 그대로 |
| 3·4 | `MODEL = "gpt-4o-mini-2024-07-18"` | `MODEL`을 내 응답의 `model`에 찍힌 버전으로 바꿈 |
| 5 | `next_step` 함수와, 그 아래 가상 기록 200건·이상한 응답으로 시험하는 코드 | 운영 코드에는 `next_step` 함수만 넣고, 응답이 올 때마다 `next_step(문의 번호, completion.model_dump())`를 부름. 아래쪽 시험 코드는 쓰지 않음 |

한 번에 모아 처리한다면 [OpenAI Batch API](https://platform.openai.com/docs/guides/batch) 결과 파일을
`examples/from_logprobs.py`로 바로 기록으로 바꿀 수 있습니다. 이 명령이 1·2단계를 대신하며(`custom_id`가
`item_id`가 됨), 3·4단계에서는 기록 경로를 `s1-data/real-refunds/records.jsonl`로, 정책 경로를
`s1-data/real-refunds/policy.json`으로 바꿉니다.

```bash
curl -fsSLO https://raw.githubusercontent.com/memtomem/s1ops/main/examples/from_logprobs.py
python from_logprobs.py batch_output.jsonl s1-data/real-refunds --dataset refunds \
  --question "이 문의는 환불을 요청하나요? Yes 또는 No로만 답하세요." --model gpt-4o-mini --on-unmatched error-record
```

검토 결과가 생기면 Batch 결과 파일의 해당 줄에 `"label": true` 또는 `"label": false`를 더하고 같은 명령을 다시
실행하세요. 예측은 그대로 두고 정답만 채웁니다.

여러 선택지 중 하나를 고르는 질문이라면 `ChoiceQuestion`을 쓰고, 프롬프트에서 "A, B, C 중 하나로만 답하라"고
했다면 `aliases={"billing": ["A"], ...}`로 토큰과 선택지를 이어 주세요([Python SDK](PYTHON.md#convert-openai-or-vllm-chat-completion-logprobs)).

## 다음 단계

- 정한 신뢰수준에서 근거 있는 기준 정하기: [기준 인증](REFERENCE.md#certify-a-threshold-before-automating)
- 운영 중인 자동 처리가 실제로 얼마나 틀리는지 표본으로 확인하기: [실시간 결정 표본](REFERENCE.md#live-decision-sample-s1-policy-sample)
- 화면에서 기준을 바꿔 보며 비교하기: [Workbench](WORKBENCH.md)
