# Community changelog

## 0.22.0 (unreleased)

- Connect SDK or file data in the authenticated Live Workbench, compare adjacent ingestion periods and explore confidence bands in English or Korean.
- Follow new batches or freeze a filtered log page. SQLite computes bounded summaries and preserves earlier records in all-time results.
- Back up before opening a store. See [monitor upgrades](docs/MONITOR.md#upgrade-a-local-monitor).

실시간 Workbench에서 데이터 연결, 기간 비교, 자동 승인 기준 시뮬레이션과 호출 탐색을 지원합니다. [한국어 빠른 시작](docs/MONITOR.md#한국어-빠른-시작)

## 0.21.0

- Switch between English and Korean in the installed Workbench and live monitor. The Workbench keeps your current view and practice answers when you change language.
- Use `?lang=ko` or `?lang=en` before the view fragment to override the browser preference. Model names, raw records, commands and original diagnostics keep their source text.
- The SDK remains available through pip. Run the Workbench and CLI in Docker. Stop writers and back up the monitor before changing images. See the [installation and upgrade guide](docs/WORKBENCH.md#install-0210).

설치형 Workbench와 실시간 모니터에서 영어와 한국어를 선택할 수 있습니다. 화면 언어를 바꿔도 분석 중인 데이터와 검토 답변은 유지됩니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-0210)

## 0.20.0

The Python package became SDK-only. Community added local monitoring, CSV and JSONL import, report export, and SQLite backup and restore. See the [release notes](https://github.com/memtomem/s1ops/releases/tag/v0.20.0).
