# Probes and costs

[Documentation](README.md) / [Repository](../README.md)

Start with the [mock example](CLI.md#run-the-mock-probe-and-check-routing).
Live probes send item state to the configured service and can incur charges. Review the
[security policy](../SECURITY.md), rates, destination and budget first.

## Optional clients

These pip extras add Python clients to the SDK environment. They do not modify the
Community image. The default container supports the mock walkthrough. For live CLI probes,
use [a development checkout](../CONTRIBUTING.md#development-setup) with the extras installed
and replace `s1` with `uv run --all-extras scripts/s1`. Review costs before running live probes.

```bash
pip install s1ops                # or: uv add s1ops
pip install "s1ops[langfuse]"    # optional: the Langfuse client, for your own upload of `s1 export` files
pip install "s1ops[typesafe]"    # optional: Python System One client
pip install "s1ops[openai]"      # optional: Python OpenAI client
```

## Backend selection

- **TypeSafe `/v1/systemone`**: `jev-1.13.0`, `kev-1.0`, `laya`, `von` (`noul`, `choice`, `score`)
- **OpenAI `/v1/decisions`**: `gpt-6-luna` (`predicate`, `choice`, `score`)
- **Compiled model**: a file from [`s1 compile`](COMPILE.md), answered on this computer at no cost: `--backend compiled --compiled-model FILE`
- **Local / Custom Heads**: DeBERTa, ModernBERT, BGE rerankers, and constrained logprob classifiers emitting normalized probability distributions.

## Live probes

`s1 probe --backend systemone` sends each state and question to `POST /v1/systemone` (key in `TYPESAFE_API_KEY`, endpoint in `TYPESAFE_BASE_URL` or `--base-url`); `--backend openai` sends them to OpenAI's `POST /v1/decisions` (`OPENAI_API_KEY`, `OPENAI_BASE_URL`) with prompt caching disabled.

Both need `--model`. The offline mock has a default, and `--backend compiled` takes the name of its [compiled model](COMPILE.md#use-it). For structured `state` values: `--backend systemone` sends JSON objects and arrays unchanged (refusing states past TypeSafe's documented 64 container levels, and refusing any string or structured state whose own UTF-8 bytes exceed TypeSafe's 32 MiB body limit, before reserving — a lower bound on the HTTP body, since the body also carries the question and envelope so a state just under 32 MiB may still be refused by the server), whereas `--backend openai` wraps a JSON object or an array of JSON objects in a user message `input_json` part (refusing arrays with non-object elements, or states past OpenAI's documented 32 container levels, 10,000 values, or 256 KiB compact UTF-8, before reserving); custom `Backend` classes receive strings only unless they set `accepts_json_state = True`.

A custom backend is trusted with the contents of what it returns: `s1 probe` and `run_batch` copy only the answer keys, `model_served`, `latency_ms` and a failure's `error_code`, record a model name that is not one (letters, digits and `._:/@+-`, starting with a letter or digit, at most 128 characters), a latency that is not a finite number >= 0 or a code that is not one (letters, digits and `._:-`, starting with a letter or digit, at most 64 characters) as `invalid_response`, and check that the record reads back, but do not compare an answer's options or levels with the question or tell a code from text shaped like one, which the shipped backends do themselves; a custom backend that puts state text into an answer or a code writes it to the records.

Because live token billing for structured states has not been measured on either API, both live backends reserve conservatively on `indent=2` JSON (plus the `input_json` envelope on OpenAI), keeping their string `reserve_overhead_tokens` defaults (300 and 200).

A response that reports a cache write has no known price and is settled at its full reservation; cached reads, which are discounted, are charged at the full input price, an upper bound. A question that API cannot take as written — a Noul with `criteria`, object (rather than string or input-part list) instructions, or option and level counts outside its limits — is refused before anything is reserved (an input part's own payload is left to the server to check), rather than sent in a different form under the same `question_id`.

A refused answer is recorded with `error_code: "refusal"`. `/v1/systemone` resolves an alias to the version that answered (`jev-latest` came back as `jev-1.14.0`), so a silent upgrade shows in `model_served`; `/v1/decisions` returned the alias `gpt-6-luna` itself, so a model change behind it is visible only as distribution drift.

`model_served` is whatever the server reports: a compatible server that echoes the request records the name you passed, and one that names every checkpoint alike leaves a checkpoint change visible only as distribution drift too, since drift's model comparison and the exit 3 of `s1 apply` and `s1 gate` compare names.

The APIs report billable input tokens, not dollars, so `--usd-per-input-token` is required. Every attempt reserves an estimated worst case first (`--worst-usd-per-token`, plus `--reserve-overhead-tokens` for the prompt tokens a server bills on top of the state and question: 300 for systemone and 200 for openai by default: a short state was billed up to 216 and 98 tokens more than estimated, and about 236 and 118 extrapolated to an empty one) and is settled as measured, or, when the request may have been billed without a usable reported cost (timeout, connection error, HTTP error), at its full reservation.

The estimate is not a bound: a measured cost above the reservation is recorded as spent, so spending can pass `--cap-usd` by that call, and the run stops before reserving again. Timeouts, connection errors, 408, 429 and 5xx are retried up to `--max-retries` times.

An item that still fails is written as a record with `model_served: null` and an `error_code`, which `s1 drift` counts as a failure. Records are written as they arrive, so a run stopped by `--cap-usd` or by a measured cost above its reservation keeps what it paid for.

Error messages carry only an error code, never server text, since a server may echo the request.

## Asking several questions at once

By default `s1 probe` asks one question per request. With `--fan-out` (which needs `--no-expand-probes`, since a twin or an inverse asked beside its question is no longer asked as written) it asks each state's questions together: up to 32 per request on `systemone` (TypeSafe documents no limit; 32 is this package's choice) and up to 400 on `openai` (the API's limit), splitting a longer list into several requests in order.

Each request is reserved, settled and retried as a whole: the reservation counts the state and `--reserve-overhead-tokens` once, and the summary adds `n_requests`, the attempts this run reserved for, retries and attempts that were never sent included.

The records have the fields and order the questions asked alone would leave, with no mark of the request; every answer of a request carries the request's `latency_ms`, and an answer may differ from the one asked alone (below).

A question that fails on its own (an OpenAI refusal, an answer missing or not fitting its question) is that question's failure record and its siblings keep their answers; on `systemone` the SDK checks the whole response, so one answer that breaks the response schema fails every question of that request.

A request over TypeSafe's 32 MiB body limit is refused before anything is reserved; the check counts the state and every question as compact UTF-8 JSON, a lower bound on the body, so a request just under it may still be refused by the server.

Answers asked together can differ from answers asked alone, so probe the way production asks. One measurement, on 2026-12-13 against a local Kev server (`jaredpalmer/kev-0.8b`, MLX) with 30 AG News states (a topic Choice and four topic Nouls, asked together) and 30 Yelp states (a star Score and a recommend Noul): repeated requests returned identical probabilities; asked together rather than alone, a question's largest probability change was between 0.0006 and 0.0175, with no top answer changed and no effect from the order of the questions in the request.

A second run tuned two policies with `s1 policy tune` on answers asked alone (calibration and development states: the defaults, and `--noul-routing threshold`) and asked 534 question-and-state pairs of held-out states both ways: 435 pairs' probabilities differed, by at most 0.0182, and none changed its routing action under either policy, but only 20 pairs (defaults) and 7 (threshold) lay within 0.0175 of a policy boundary, so this says little about answers near one.

It says nothing about other servers, models or questions.

## Run a batch from Python

`run_batch` is what `s1 probe` runs. This example uses the offline mock, so it needs no key and costs
nothing. For a live backend, install its extra, pass `HttpSystemOneBackend` or `OpenAIDecisionsBackend`
with its price per token, set `worst_usd_per_token` in `run_batch` to at least that price (each
request is reserved at it, and its default suits the mock), and set `cap_usd` to what you are ready
to spend. A ledger needs macOS, Linux or WSL2.

```python
import json
import s1ops as s1

states = [{"item_id": "t-1", "state": "Please refund my order."},
          {"item_id": "t-2", "state": "Where is my parcel?"}]
questions = {"refund": s1.NoulQuestion(instructions="Does the customer ask for a refund?")}

with open("records.jsonl", "x", encoding="utf-8") as out, s1.Ledger("ledger.jsonl", cap_usd=1.0) as ledger:
    s1.run_batch(
        states, questions, backend=s1.DeterministicMockBackend(), ledger=ledger, model_requested="mock-1",
        on_record=lambda row: print(json.dumps(row, sort_keys=True), file=out, flush=True),
    )
```

`on_record` keeps each answer as it arrives. The output is opened with `"x"`, so a second run stops
instead of replacing answers you paid for: give it a new name, and keep the ledger, whose cap counts
both runs. When the next request could pass the cap, `run_batch`
raises `s1.BudgetExceeded`, and when a measured cost passes its reservation, `s1.LedgerUnusable`.

## Probe coherence

Unless `--no-expand-probes` is given, `s1 probe` sends each Noul with string instructions, or with a supplied inverse (below), three ways: as written (`probe_role: "noul"`), as a yes/no Choice with the same instructions (`twin`), and as its inverse (`inverse`). `s1 lint probe-audit` then reports, per question and served model, the twin gap `|p - p_yes|` and the inverse error `|p + p_inv - 1|`. Write the inverse yourself when you can, under the question's lint extension:

```json
{"positive": {"type": "noul", "instructions": "Is this movie review positive?",
              "criteria": {"true": "positive", "false": "negative"},
              "x-s1-lint": {"inverse": {"instructions": "Is this movie review negative?",
                                        "criteria": {"true": "negative", "false": "positive"}}}}}
```

The extension is stripped before hashing, so the question keeps the `question_id` `s1 lint check` gives it. Without one, the inverse is generated as `"Is it false that: <instructions>"` with the true/false criteria swapped; a model that reads that sentence literally answers it like the original, so its error can measure the generated wording more than the model (on a local Kev, s1ops 0.6.0's generated inverse, which also dropped the criteria, gave an inverse flip rate of 1.0 next to a twin gap of 0.012).

A Noul with object or list instructions and no supplied inverse is sent once, as written, and the audit skips it. Each inverse record says which wording it got (`probe_inverse`: `supplied` or `generated`), and the audit reports it as `inverse_source` (`null` for records from before the tag, or a mix).

A question and model whose inverse records carry more than one `question_id` are refused rather than pooled, so audit the output of one wording at a time. A question carries `x-s1-lint` or `x-jev-lint`, not both, and `s1 probe` refuses an extension it cannot parse before the ledger or the output is opened; `s1 lint check` also reports an attempt to suppress a rule that cannot be suppressed, which `s1 probe` lets through.
