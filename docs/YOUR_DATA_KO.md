# 내 데이터 넣기

[문서 목록](README.md) / [저장소](../README.md) / [시작하기](GETTING_STARTED_KO.md) / [English](YOUR_DATA.md)

[시작하기](GETTING_STARTED_KO.md)에서 가상의 기록 300건으로 첫 분석을 해 봤다면, 이번에는
내 모델의 예측을 넣을 차례입니다. 이 문서는 예/아니오로 답하는 모델(`noul`)을 기준으로
합니다. 명령은 macOS와 Linux 터미널 기준이고, SDK가 설치된 가상 환경에서 실행합니다.

## 필요한 것은 세 가지입니다

| 값 | 뜻 | 없으면 |
| --- | --- | --- |
| 식별자 | 예측 한 건을 가리키는 고유한 이름입니다. 티켓 번호, 요청 ID처럼 다시 실행해도 같은 값이어야 합니다. | 넣을 수 없습니다. |
| "예"일 확률 | 0과 1 사이 숫자입니다. | 넣을 수 없습니다. |
| 정답 | 나중에 확인된 실제 결과입니다. | 넣을 수는 있지만, 정답이 채워지기 전에는 정확도와 보정을 볼 수 없습니다. |

**확률은 "답에 대한 확신"이 아니라 "예일 확률"입니다.** 모델이 "아니오, 92% 확신"이라고
했다면 넣을 값은 0.92가 아니라 0.08입니다.

모델이 확률 없이 "예" 또는 "아니오"만 돌려준다면 s1ops로 볼 수 있는 것이 거의 없습니다.
어느 답을 믿고 어느 답을 다시 볼지 나누려면 답마다 다른 확신 값이 필요하기 때문입니다.
로그 확률(logprobs)이나 점수를 함께 받도록 호출을 바꾼 뒤 시작하세요.

식별자에는 고객 이름이나 이메일 같은 개인 정보를 쓰지 마세요. 문의 내용 같은 원문도
기록에 넣지 않습니다. 기록 파일에는 식별자, 데이터 묶음 이름, 질문 ID, 모델 이름, 확률, 정답과
(넣었다면) 응답 시간이 남습니다.

## CSV 파일에서 가져오기

예측을 표로 뽑을 수 있다면 가장 빠른 길입니다. 아래처럼 `id`와 `p` 열이 있는 CSV를
준비합니다. `label`과 `latency_ms`는 없어도 됩니다.

```csv
id,p,label,latency_ms
t-1,0.91,yes,120
t-2,0.08,no,95
t-3,0.64,,130
```

`label`은 `true`/`false`, `yes`/`no`, `1`/`0` 가운데 하나로 쓰고, 아직 모르면 비워 둡니다.

변환 스크립트 [from_csv.py](../examples/from_csv.py)를 내려받아 실행합니다.

```bash
curl -fsSLO https://raw.githubusercontent.com/memtomem/s1ops/v0.25.0/examples/from_csv.py
python from_csv.py predictions.csv s1-data/mine \
  --question "Does the customer ask for a refund?" --model refund-v1
```

- `--question`에는 모든 예측에 공통으로 물은 질문 문장을 씁니다. 고객별 문의 원문은 넣지
  않습니다. 문장이 달라지면 다른 질문으로 취급해 따로 집계합니다.
- `--model`은 모델 이름입니다. 영문자나 숫자로 시작하고, 영문자, 숫자와 `._:/@+-`만 쓸 수
  있습니다. 공백은 안 되고 최대 128자입니다.

**확인할 것** · 마지막 줄에 `inserted=3`처럼 넣은 건수가 보입니다. `s1-data/mine/records.jsonl`
파일이 생깁니다.

정답이 나중에 확인되면 같은 CSV의 `label` 칸을 채우고 **같은 명령을 다시 실행**합니다.
`labels_filled=1`처럼 채워진 건수가 나오고, 기존 기록은 그대로 유지됩니다.

## 모델 호출 로그에서 가져오기

로그가 한 줄에 한 건씩 있는 JSON(JSONL)이라면 몇 줄로 바꿀 수 있습니다. 아래는 로그 한 줄이
`{"request_id": "r-17", "answer": "no", "confidence": 0.92}`처럼 생겼다고 가정한 예입니다.
필드 이름은 내 로그에 맞게 바꾸세요.

```python
import json
import s1ops as s1

question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
rows = []
with open("calls.jsonl", encoding="utf-8") as log:
    for line in log:
        call = json.loads(line)
        confidence = call["confidence"]
        answer = str(call["answer"]).strip().lower()
        if answer not in ("yes", "no"):   # "unknown" 같은 답을 "아니오"로 세지 않습니다.
            raise SystemExit(f"{call['request_id']}: answer must be yes or no")
        rows.append(s1.build_record(
            dataset="refunds", item_id=call["request_id"],
            question_id=s1.question_id(question), primitive="noul",
            model_requested="refund-v1", model_served="refund-v1",
            answer={"p": confidence if answer == "yes" else 1 - confidence},
        ))
print(s1.sync_records("s1-data/mine/records.jsonl", rows))
```

이 로그에는 정답이 없는데, 신뢰도 보정과 자동 분류 시뮬레이터에는 정답이 필요합니다. 정답을 알게 되면
그 건의 `build_record`에 `label=True` 또는 `label=False`를 넣고 다시 실행하세요. 정답만 채워지고
나머지는 그대로 유지됩니다.

운영 중인 프로그램에서 예측이 나올 때마다 한 건씩 쌓고 정답을 나중에 붙이는 방법은
[Sync a batch and add labels later](PYTHON.md#sync-a-batch-and-add-labels-later)에 있습니다.
건수가 많거나 계속 들어온다면 [실시간 모니터](MONITOR.md#한국어-빠른-시작)를 쓰세요. 여러 선택지 중
하나나 단계를 고르는 모델이라면 [Choice and score questions](PYTHON.md#choice-and-score-questions)를 보세요.

## Workbench로 열기

변환 명령을 실행한 것과 **같은 폴더**에서 실행합니다(`s1-data/mine` 안이 아닙니다). [시작하기 3-3단계](GETTING_STARTED_KO.md#3-3-workbench로-열기)와
같은 명령이고 폴더 이름만 다릅니다.

```bash
docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8775:8765 \
  -v "$PWD/s1-data/mine:/data:ro" \
  ghcr.io/memtomem/s1ops-community:0.25.0 \
  s1 web --workspace /data --host 0.0.0.0 --port 8765
```

`http://127.0.0.1:8775/?lang=ko`를 엽니다.

**확인할 것** · 개요의 **예측 품질**에 넣은 건수가 보입니다. 정답이 없는 건은 **정답 대기**로
세고, 정답이 하나도 없으면 분석 칸에 **정답 필요**가 나옵니다.

정답이 있는 기록이 수백 건은 되어야 보정 판정을 믿을 수 있습니다. 한 그룹에 100건이 안 되면
신뢰도 보정 화면에 표본이 작다는 `WARN` 안내가 나옵니다.

## 자주 만나는 오류

| 메시지 | 원인 | 해결 방법 |
| --- | --- | --- |
| `p must be in [0, 1], got 91.0` | 확률을 백분율로 넣었습니다. | 100으로 나눠 0과 1 사이 값으로 넣습니다. |
| `label must be one of true, yes, 1, false, no, 0 or blank` | 정답 칸에 다른 글자가 있습니다. | 여섯 가지 가운데 하나로 바꾸거나 비웁니다. |
| `the header needs the column(s) id` | CSV 첫 줄에 `id` 또는 `p` 열 이름이 없습니다. | 첫 줄의 열 이름을 `id`, `p`로 맞춥니다. |
| `p must be a number` | `p` 칸이 비었거나 숫자가 아닙니다. | 0과 1 사이 숫자를 넣습니다. |
| `the row does not have the header's 4 cells` | 그 줄의 칸 수가 첫 줄과 다릅니다. 쉼표가 든 값을 따옴표로 감싸지 않았을 때 흔합니다. | 칸 수를 맞추거나 쉼표가 든 값을 큰따옴표로 감쌉니다. |
| `model_served must be a model name` | 모델 이름에 공백이나 허용되지 않는 글자가 있습니다. | `refund-v1`처럼 영문자나 숫자로 시작하고 영문자, 숫자와 `._:/@+-`만 씁니다. |
| `Conflicting decision at batch row N` | N은 열 이름 줄을 뺀 데이터의 순서입니다. 빈 줄이나 여러 줄짜리 값이 없다면 CSV의 N+1번째 줄입니다. 같은 식별자가 다른 값으로 두 번 나왔거나, 이미 넣은 건의 확률이나 정답을 바꾸려 했습니다. | 식별자가 겹치지 않게 합니다. 다시 실행한 예측은 새 식별자로 넣습니다. 이미 넣은 정답을 고치려면 고친 CSV를 새 폴더에 다시 가져옵니다. |

질문 문장을 바꾼 뒤 같은 CSV를 다시 넣으면 오류 없이 **새 질문의 기록으로 한 번 더** 들어갑니다.
개요의 그룹이 둘로 늘었다면 `--question` 문장이 달라졌는지 확인하세요.

## 내 프로그램에서 기준 적용하기

Workbench에서 기준을 정했다면 프로그램이 그 기준대로 움직이게 할 수 있습니다. 정답이 있는 기록이
필요한 단계입니다. **자동 분류 시뮬레이터**에서 하한과 상한을 고른 뒤, 아래 두 방법 중 하나로 정책
파일을 만듭니다. 0.25.0 다음 버전부터는 시뮬레이터의 오류 예산이 기본값 0.10이면 어느 쪽이든 같은
정책이 나옵니다. 예산을 바꿨다면 Python 쪽에 `error_budget=`도 적습니다. 0.25.0 이미지가 보여 주는
명령에는 항상 예산이 들어 있으므로, 그 명령과 같은 정책을 만들려면 화면에 보이는 예산을 적습니다
(바꾸지 않았다면 `error_budget=0.10`).

**Python으로** (0.25.0 다음 버전부터), 변환 명령을 실행한 폴더에서 실행합니다. 고른 하한과 상한을
`band`에 적습니다. 직접 적는 대신 **Python으로 재현**의 **코드 복사**를 눌러 값이 채워진 코드를
`s1-data/mine`에서 실행하고 `cd -`로 돌아와도 됩니다. 이 코드는 아무것도 출력하지 않고 마지막 줄의
파일 이름으로 저장하므로, 아래에서 `policy.json` 대신 그 이름을 씁니다.

```python
import s1ops as s1

question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
wanted = (s1.question_id(question), "refund-v1", "noul")   # 시뮬레이터에 보이는 질문과 모델

records, source = s1.read_records_hashed("s1-data/mine/records.jsonl")
group = next(g for g in s1.select(records).groups if g.key == wanted)   # 그 질문·모델의 정답 있는 기록
policy = s1.tune_policy(group, band=(0.20, 0.80), source_sha256=source)
s1.save_policies([policy], "s1-data/mine/policy.json")
counts = policy.metrics_on_split
print(policy.n, "건 중", counts["accepted"], "건을 검토 없이 처리, 그중", counts["errors"], "건이 틀림")
```

**확인:** 정답이 있는 기록 가운데 이 기준이 스스로 처리하는 건수와 그중 틀린 건수가 출력되고,
`s1-data/mine/policy.json`이 생깁니다. 복사한 코드를 실행했다면 출력 없이, 코드 마지막 줄에 적힌 파일이
`s1-data/mine`에 생깁니다.

**Workbench가 보여 주는 명령으로:**

1. **CLI로 재현**의 **명령 복사**를 누릅니다.
2. 복사한 명령이 `docker run`으로 시작하면(0.23.0부터, 작업 공간을 `/data`에 연결한 경우)
   `s1-data/mine` 폴더로 이동해 그대로 붙여 넣습니다. 이 명령은 그 폴더를 쓰기 가능하게
   연결하므로 따로 셸을 열 필요가 없습니다. 실행이 끝나면 `cd -`로 변환 명령을 실행한 폴더로
   돌아옵니다. 아래 Python 예제는 그 폴더를 기준으로 파일을 찾습니다.

   `cd`로 시작하는 명령이면 변환 명령을 실행한 폴더에서 이미지 안의 셸을 열고, 그 셸에
   붙여 넣은 뒤 `exit`로 나옵니다. 파일을 써야 하므로 `:ro`가 없습니다.

   ```bash
   docker run --rm -it --user "$(id -u):$(id -g)" \
     -v "$PWD/s1-data/mine:/data" \
     ghcr.io/memtomem/s1ops-community:0.25.0 sh
   ```
3. 정책 파일이 `s1-data/mine`에 생깁니다. 파일 이름은 명령의 `-o` 뒤에 적힌 그대로입니다(모델
   이름에 `:`, `/`, `@`, `+`가 있으면 `_`로 바뀌고 뒤에 짧은 해시가 붙습니다). 아래 예제의 `policy.json` 자리에 그 이름을 씁니다.

이제 프로그램에서 정책 파일을 읽습니다.

```python
import s1ops as s1

question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
gate = s1.DecisionGate.from_files("s1-data/mine/policy.json")

def next_step(p):
    decision = gate.evaluate_noul(
        question_id=s1.question_id(question), model_served="refund-v1", p_raw=p,
    )
    if decision.escalated:
        return "검토"          # System 2로 넘깁니다. 추론 모델을 부르거나 검토 대기열에 넣습니다.
    return "예" if decision.predicted else "아니오"

print(next_step(0.93), next_step(0.55), next_step(0.04))
```

하한 0.20, 상한 0.80으로 저장한 정책이라면 `예 검토 아니오`가 나옵니다.

- `DecisionGate`는 **어디로 보낼지만 정합니다.** System 2를 부르는 일은 내 프로그램이 합니다.
- `escalated`를 먼저 확인하세요. 넘기는 건에도 `predicted` 값은 들어 있습니다.
- 넘긴 건도 System 1의 원래 예측은 그대로 기록해 두세요. 나중에 정답과 비교해야 기준이
  여전히 맞는지 볼 수 있습니다.
- 질문 문장이나 모델이 바뀌면 정책을 다시 만들어야 합니다. 정책은 만든 질문과 모델에만
  적용되고, 다른 모델 이름으로 부르면 오류가 납니다.

## 기준이 아직 맞는지 확인하기

한 달 뒤 새 예측을 **다른 폴더**(예: `s1-data/next`)로 가져옵니다. `--question`과 `--model`은 그대로 두고
식별자는 새것을 씁니다. 다음 확인에는 정답이 필요 없습니다.

```python
import s1ops as s1

policies = s1.load_policies("s1-data/mine/policy.json")
report = s1.audit_drift("s1-data/mine/records.jsonl", "s1-data/next/records.jsonl", policies=policies)
for question in report["questions"]:
    print(question["status"], "검토로 보낸 비율:", question["escalation_rate_ref"], "->", question["escalation_rate_cur"])
```

`WARN`이나 `CRITICAL`은 무언가 달라졌다는 뜻이고, 무엇이 달라졌는지는 `question["alerts"]`에 있습니다.
`OK`는 경고가 없었다는 뜻입니다. 예측이 적을 때는 큰 의미가 없습니다. 통계적으로 유의한 변화만 경고하기
때문입니다. 검토로 보낸 비율은 경고를 만들지 않으니 두 숫자를 직접 비교하세요.
아무것도 출력되지 않으면 두 폴더에 같은 질문이 없는 것이니 질문 문장을 비교하세요.

틀린 건수를 세려면 새 예측 중 일부의 정답이 필요합니다. **정답을 확인할 건은 새 예측 전체에서 무작위로
고르세요.** 틀려 보이는 건이나 검토로 보낸 건만 고르면 안 됩니다. 정답이 있는 예측만 세기 때문입니다.
정답을 채운 뒤 실행합니다.

```python
import s1ops as s1

policies = s1.load_policies("s1-data/mine/policy.json")
tuned, _ = s1.read_tuned_on("s1-data/mine/records.jsonl", policies)
row = s1.check_policies(s1.read_records("s1-data/next/records.jsonl"), policies, tuned)["policies"][0]
print(row["n"], "건 중", row["accepted"], "건을 검토 없이 처리, 그중", row["errors"], "건이 틀림")
print("오류율의 상한:", row["accepted_error_upper"])
```

- 마지막 숫자는 검토 없이 처리한 결정이 틀리는 비율의 95% 신뢰수준 상한입니다. 무작위로 고른 예측일 때만
  성립합니다([영어 문서: 이 상한의 전제](REFERENCE.md#held-out-policy-check-s1-policy-check)). 건수가 적으면
  눈에 보이는 오류율보다 훨씬 높게 나올 수 있습니다. 검토 없이 처리한 건이 없으면 `None`입니다.
- `row["meets_budget"]`은 이 상한을 정책의 `error_budget`과 비교합니다. 직접 고른 밴드에는 예산을 따로
  정하지 않으면 예산이 없고, 이 값은 `None`입니다. 판정이 필요하면 위에서 정책을 만들 때 `error_budget=`을 적습니다.
  0.25.0 이미지가 보여 주는 명령은 예산을 넣으며, 화면에서 바꾸지 않았다면 0.10입니다.
- `s1-data/mine/records.jsonl`은 정책을 만들 때 그대로여야 합니다. 그 뒤에 정답을 채웠다면 정책을 다시
  만드세요. 식별자는 새것을 쓰세요. 정책을 만드는 데 쓴 식별자가 정답과 함께
  다시 나오면 거부합니다.

더 자세한 내용은 영어 문서 [Evaluate a policy](PYTHON.md#evaluate-a-policy)와
[Handle an escalation](PYTHON.md#handle-an-escalation)에 있습니다.
