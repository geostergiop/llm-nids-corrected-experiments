# Phase 8 Packet-Prefix Study

Phase 8 uses a fixed 200-session subset, minimal per-packet features, no memory
examples, four maximum row limits, and three API repeats. It runs 2,400 logical
decisions/provider. Mercury is rejected because its normalized packet position
depends on the complete extracted record.

## Preflight and local RF

```bash
: "${TRAFFIC_DB_PATH:?TRAFFIC_DB_PATH is not set}"

python run_all.py --phase 8 --session-mode llm --dry-run \
  --provider openai \
  --session-run-id phase8_preflight_v1

python run_all.py --phase 8 --session-mode local \
  --provider openai \
  --session-run-id phase8_local_v1
```

## GPT-5.6 Sol

```bash
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"

python run_all.py --phase 8 --session-mode llm \
  --provider openai \
  --session-run-id phase8_gpt56_v1 \
  --allow-large-llm-run

unset OPENAI_API_KEY
```

## Claude Sonnet 5

```bash
: "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY is not set}"

python run_all.py --phase 8 --session-mode llm \
  --provider anthropic \
  --session-run-id phase8_sonnet5_v1 \
  --allow-large-llm-run

unset ANTHROPIC_API_KEY
```

## Audit

Locate the two final JSON files, their matching `.journal.jsonl` files, and the
Phase 8 local JSON, then run:

```bash
python scripts/analyze_corrected_4e.py \
  --llm results/<phase8-gpt-final>.json \
  --journal results/<phase8-gpt-journal>.journal.jsonl \
  --llm results/<phase8-sonnet-final>.json \
  --journal results/<phase8-sonnet-journal>.journal.jsonl \
  --local results/<phase8-local-final>.json \
  --output results/phase8_analysis_v1.json \
  --expected-prefixes 5,10,20,50 \
  --expected-api-replicates 3 \
  --expected-folds 5 \
  --expected-test-per-fold 40 \
  --max-terminal-invalid-rate 0.05
```

The analyzer checks exact cohort identity, nested inputs, model and provider
provenance, call order, retry history, journal coverage, and invalid rates.
Phase 8 is bounded extracted-record-prefix sensitivity, not online alert time.
