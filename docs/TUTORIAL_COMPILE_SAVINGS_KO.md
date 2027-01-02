# 튜토리얼: LLM 호출 대부분을 작은 로컬 모델로 바꾸기

[문서 목록](README.md) / [활용 사례](USE_CASES_KO.md)

**이런 분께:** 환불 문의 분류처럼 단순한 판단에 LLM API를 매번 부르느라 비용이 드는 소규모 팀. 정답을 단 문의가 몇천 건
있습니다. 확실한 문의는 돈이 들지 않는 작은 모델이 처리하고, 애매한 문의만 LLM에 넘기고 싶습니다.

**끝나면 얻는 것:** 정답 데이터로 만든 작은 모델 파일(`.s1c`, CPU에서 바로 실행)과 그 안에 들어 있는 인증된 정책, 그리고
새 문의 1,000건 가운데 LLM을 부르지 않아도 되는 비율.

**걸리는 시간:** 20분. pip으로 설치한 SDK만 씁니다(GPU, API 키 불필요). 문의 문장은 시드를 고정한 가상 데이터입니다.

## 언제 잘 맞나요

이 모델은 문장에 든 단어와 글자 조각으로 판단합니다. "환불", "취소", "돌려받고"처럼 **단어가 답을 드러내는** 분류(주제,
의도, 라우팅, 스팸)에 잘 맞습니다. 행간을 읽거나 상식이나 계산이 필요한 판단에는 맞지 않고, 그럴 때는 자동 처리하는 비율이
아주 낮게 나옵니다. 그것도 그대로 믿으면 되는 결과입니다. 자세한 설명은 [작은 모델 만들기](COMPILE.md)에 있습니다.

## 준비

macOS나 Linux 터미널에서, 빈 폴더를 하나 만들어 그 안에서 진행합니다. Python 3.11 이상이 필요합니다.

```bash
mkdir s1-compile && cd s1-compile
python3 -m venv .venv
source .venv/bin/activate
python -m pip install s1ops
```

## 1단계: 문의 데이터 만들기

파일 세 개를 만듭니다. 형식은 한 줄에 `{"item_id": ..., "state": 문의 문장, "label": true/false}`입니다.

| 파일 | 내용 |
| --- | --- |
| `labeled.jsonl` | 예전에 정답을 단 문의 2,000건. 모델을 학습하는 데 씁니다 |
| `live.jsonl` | **최근 문의에서 무작위로 뽑아** 정답을 단 1,000건. 학습에는 쓰지 않고, 자동 처리 기준을 인증하는 데 씁니다 |
| `incoming.jsonl` | 앞으로 들어올 문의 1,000건. 정답 없이 들어온다고 보고, 결과를 채점하는 데만 가상 정답(`truth`)을 둡니다 |

가상 데이터에는 실제와 비슷한 어려움을 넣었습니다. 양쪽 표현이 섞인 애매한 문의가 있고, 예전 학습 데이터(`labeled.jsonl`)는
정답을 단 사람이 가끔 틀리며, 최근 문의에는 예전 데이터에 없던 표현("구독 해지하고 남은 금액 돌려주세요" 등)이 섞여 있습니다.
인증용(`live.jsonl`)과 채점용(`incoming.jsonl`)에는 깨끗한 정답을 둡니다. `make_data.py`로 저장하고 실행하세요.

```python
import json
import random

rng = random.Random(55)
REFUND = ["환불해 주세요", "결제 취소하고 돈 돌려받고 싶어요", "반품하고 환불 받으려면", "두 번 결제됐어요 환불 부탁드립니다",
          "환불 요청합니다", "카드 취소 부탁드려요", "주문 취소하고 환불해 주세요"]
OTHER = ["배송 언제 오나요", "비밀번호를 잊어버렸어요", "주소를 바꾸고 싶어요", "쿠폰이 적용이 안 돼요", "영업시간이 어떻게 되나요",
         "포인트는 언제 쌓이나요", "교환은 어떻게 하나요", "상품 재입고 되나요"]
FILLER = ["안녕하세요", "급해요", "어제 주문했는데", "앱에서", "고객센터에 문의드려요", "감사합니다", "확인 부탁드립니다", "오늘 안에"]


NEW = ["구독 해지하고 남은 금액 돌려주세요", "이중 청구된 것 같아요", "멤버십 그만두고 싶어요", "택배가 파손돼서 왔어요"]


def ticket(i: int, new_phrases: bool = False, noisy: bool = False) -> dict:
    if new_phrases and rng.random() < 0.10:     # 최근에 생긴, 예전 학습 데이터에는 없던 표현
        core = rng.choice(NEW)
        is_refund = core in NEW[:2] or (core == NEW[2] and rng.random() < 0.5)
    else:
        is_refund = rng.random() < 0.35
        core = rng.choice(REFUND if is_refund else OTHER)
        if rng.random() < 0.15:                 # 애매한 문의: 반대쪽 표현이 섞이고, 정답도 갈립니다
            core += " " + rng.choice(OTHER if is_refund else REFUND)
            is_refund = is_refund if rng.random() < 0.6 else not is_refund
    if noisy and rng.random() < 0.03:           # 예전 학습 데이터에는 잘못 단 정답이 섞여 있습니다
        is_refund = not is_refund
    words = rng.sample(FILLER, 2) + [core]
    rng.shuffle(words)
    return {"item_id": f"t-{i:05d}", "state": " ".join(words), "label": is_refund}


def write(path: str, start: int, n: int, labeled: bool, recent: bool, noisy: bool = False) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for i in range(start, start + n):
            row = ticket(i, new_phrases=recent, noisy=noisy)
            if not labeled:
                row["truth"] = row.pop("label")      # 튜토리얼에서 결과를 채점할 때만 씁니다
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


write("labeled.jsonl", 0, 2000, True, False, noisy=True)    # 학습용: 예전에 정답을 단 문의(노이즈 3%)
write("live.jsonl", 2000, 1000, True, True)                  # 인증용: 최근 문의에서 무작위로 뽑아 검수한 정답
write("incoming.jsonl", 5000, 1000, False, True)            # 앞으로 들어올 문의(정답 없음)
print("labeled.jsonl 2000건, live.jsonl 1000건, incoming.jsonl 1000건")
```

**확인할 것:**

```text
labeled.jsonl 2000건, live.jsonl 1000건, incoming.jsonl 1000건
```

`live.jsonl`이 가장 중요합니다. 자동 처리의 오류율을 약속하는 근거가 이 파일이므로, 모델이 실제로 만날 문의에서
**무작위로** 뽑아 정성껏 정답을 다세요. 같은 문장이 여러 번 나오면 그대로 두세요. 실제로도 반복되기 때문입니다.

## 2단계: 작은 모델 만들기

`compile_question`이 `labeled.jsonl`로 모델을 학습하고, `live.jsonl`로 자동 처리 기준을 인증합니다. 인증용 기록의 5분의 1은
보정에, 나머지 5분의 4는 인증에 쓰고, 어느 것도 학습에는 쓰지 않습니다.

```python
import json
import s1ops as s1


def rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


question = s1.NoulQuestion(instructions="이 문의는 환불을 요청하나요?")
made = s1.compile_question(question, rows("labeled.jsonl"), certify_rows=rows("live.jsonl"),
                           error_budget=0.05, certify=0.95, seed=7)
made.save("refund.s1c")
s1.save_policies([made.policy], "policy.json")
summary = made.summary
print(f"인증됨: {summary['certified']}, 기준 {summary['threshold']}")
if summary["certified"] and summary["accepted_error"] is not None:
    print(f"인증용 기록에서 자동 처리 {summary['accepted_share']:.0%}, 그중 틀린 비율 {summary['accepted_error']:.1%}")
```

**확인할 것:**

```text
인증됨: True, 기준 0.69
인증용 기록에서 자동 처리 82%, 그중 틀린 비율 3.2%
```

기준 0.69가 오류 예산 5%, 신뢰수준 0.95로 인증됐습니다. 인증에 쓴 기록에서 82%를 자동 처리했고, 그중 3.2%가 틀렸습니다.
`refund.s1c` 한 파일에 모델과 정책이 함께 들어 있고, `policy.json`은 나중에 확인할 때 쓸 정책 사본입니다.

`seed=7`은 이 튜토리얼에서 누가 실행해도 같은 모델이 나오게 하려고 넣었습니다. **실제로 만들 때는 빼세요.** 빼면 매번 새로
무작위로 나누고, 그 값은 결과(`summary["seed"]`)와 파일에 기록됩니다. 같은 seed를 계속 쓰면 문의 ID 순서에 따라 늘 같은 자리가
뽑혀 무작위 추출이 아니게 되고, 인증의 약속이 약해집니다.

인증되지 않으면(`certified`가 `False`) 파일은 그대로 만들어지지만 정책이 모든 문의를 LLM으로 넘깁니다. 그때는 인증용 정답을
더 모으거나, 단어로 판단하기 어려운 분류가 아닌지 다시 보세요. 이 95% 신뢰수준 약속은 **한 번의 인증 시도**에만 적용되므로,
통과할 때까지 여러 번 다시 만들 계획이라면 실패 확률을 시도 횟수만큼 나눠야 합니다([인증 범위와 한계](COMPILE.md#what-is-certified-and-what-is-not)).

## 3단계: 새 문의에 적용하기

새 문의가 올 때마다 `decide`를 부릅니다. 자동 처리(`escalated`가 `False`)면 그 답을 쓰고, 아니면 LLM을 부릅니다.
API도 네트워크도 필요 없습니다.

```python
import json
from collections import Counter
import s1ops as s1

model = s1.load_compiled("refund.s1c")
where, wrong = Counter(), 0
with open("incoming.jsonl", encoding="utf-8") as f:
    for line in f:
        ticket = json.loads(line)
        decision = model.decide(ticket["state"])
        if decision.escalated:
            where[f"LLM ({decision.reason})"] += 1   # unsure: 확신 부족, unfamiliar: 처음 보는 유형
        else:
            where["로컬 모델"] += 1
            wrong += decision.predicted != ticket["truth"]
local = where["로컬 모델"]
for name in ("로컬 모델", "LLM (unsure)", "LLM (unfamiliar)"):
    print(f"{name}: {where[name]}건")
err_text = f"{wrong / local:.1%}" if local else "해당 없음"
print(f"LLM 호출 {1 - local / 1000:.0%}만 남음, 로컬에서 처리한 것 중 틀린 답 {wrong}건 ({err_text})")
```

**확인할 것:**

```text
로컬 모델: 814건
LLM (unsure): 73건
LLM (unfamiliar): 113건
LLM 호출 19%만 남음, 로컬에서 처리한 것 중 틀린 답 22건 (2.7%)
```

1,000건 가운데 814건을 로컬 모델이 처리해서, LLM은 186건(19%)만 부르면 됩니다. LLM으로 넘어간 이유는 둘입니다.

- `unsure`: 답은 있지만 확신이 기준(0.69)에 못 미칩니다.
- `unfamiliar`: 학습한 문장과 너무 달라 답 자체를 내지 않습니다. 예전 데이터에 없던 새 표현이 주로 여기로 갑니다.

로컬에서 처리한 것 가운데 2.7%가 틀렸습니다. 이 1,000건 한 묶음에서 관찰한 값이고, 인증의 약속은 이 숫자가 아니라 "실제
오류율이 5%를 넘는 기준을 고를 확률이 5% 이하"라는 것입니다. 전제(인증용 기록이 앞으로 볼 문의에서 무작위로 뽑혔고 정답이
맞음)가 깨지면 약속도 깨집니다.

## 운영하며 지켜볼 것

- **처음 보는 유형이 늘어나는지**: `unfamiliar`가 늘어나면 문의 유형이나 문체·형식이 달라졌을 신호일 수 있습니다(단순 표본
  변동일 수도 있습니다). 묶음마다 변화를 확인하려면 `TrafficMonitor`를 쓰세요([작은 모델 만들기](COMPILE.md#use-it)).
- **실제 오류율**: 로컬 모델이 처리한 건에서 무작위로 표본을 뽑아 검수하세요([표본 검수 튜토리얼](TUTORIAL_LIVE_REVIEW_KO.md)).
  작은 모델도 `s1 probe --backend compiled --compiled-model refund.s1c --no-expand-probes`로 기록을 만들면 다른 모델과
  같은 방법으로 점검할 수 있습니다([작은 모델 만들기](COMPILE.md#use-it)).
- **다시 만들 때**: 최근 문의로 `live.jsonl`을 **새로** 뽑아 정답을 달고 다시 만드세요. 95% 인증 약속은 **한 번의 시도**에
  적용됩니다. 같은 인증용 기록으로 골라 뽑으면 물론이고, 새 `live.jsonl`로라도 통과할 때까지 반복해서 시도하면 잘못 인증될
  위험이 쌓입니다. 여러 번 시도할 계획이라면 실패 확률을 미리 나누세요(예: 새 인증용 기록으로 두 번까지 시도해 전체 위험을
  5% 이하로 두려면 두 번 모두 `certify=0.975`). 자세한 설명은 [인증 범위와 한계](COMPILE.md#what-is-certified-and-what-is-not)를
  보세요.

## Docker의 s1 명령으로 하려면

같은 일을 `s1 compile` 명령으로 할 수 있습니다. 파일 이름만 맞추면 됩니다.

```bash
s1 compile questions.json --states labeled.jsonl --certify-states live.jsonl -o refund.s1c \
  --policy-output policy.json --records-output kept.jsonl
```

`questions.json`에는 질문을 이름과 함께 적습니다. 명령과 옵션은 [작은 모델 만들기](COMPILE.md#compile)를 보세요.

## 다음 단계

- 확실한 것은 작은 모델이, 나머지는 LLM이 처리할 때 LLM 쪽 답도 믿을지 정하기: [LLM 분류 튜토리얼](TUTORIAL_LLM_ROUTING_KO.md)
- 작은 모델과 LLM 등 여러 모델의 답을 하나로 합치기: [모델 합치기](COMBINE.md)
