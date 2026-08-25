# Phase 7 Mercury Session Summaries

The immutable `paper_mercury_3rep` profile evaluates the same 1,000 sessions,
both prompt contexts, and three API repeats: 6,000 logical decisions/provider.

## GPT-5.6 Sol

```bash
: "${TRAFFIC_DB_PATH:?TRAFFIC_DB_PATH is not set}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"

python run_all.py --phase 7 --session-mode llm \
  --provider openai \
  --session-split-mode source_balanced_5fold \
  --session-eval-mode balanced \
  --session-budget-profile paper_mercury_3rep \
  --session-llm-context both \
  --session-llm-api-replicates 3 \
  --session-llm-memory-family-mode neutral \
  --session-openai-api-path responses \
  --session-run-id phase7_mercury3_gpt56_v1 \
  --allow-large-llm-run

unset OPENAI_API_KEY
```

## Claude Sonnet 5

```bash
: "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY is not set}"

python run_all.py --phase 7 --session-mode llm \
  --provider anthropic \
  --session-split-mode source_balanced_5fold \
  --session-eval-mode balanced \
  --session-budget-profile paper_mercury_3rep \
  --session-llm-context both \
  --session-llm-api-replicates 3 \
  --session-llm-memory-family-mode neutral \
  --session-run-id phase7_mercury3_sonnet5_v1 \
  --allow-large-llm-run

unset ANTHROPIC_API_KEY
```

Add `--dry-run` to each command before paid execution.

## Provider and journal gate

```bash
python scripts/validate_and_compare_llm_providers.py \
  --openai-run-id phase7_mercury3_gpt56_v1 \
  --anthropic-run-id phase7_mercury3_sonnet5_v1 \
  --evaluation-mode balanced \
  --expected-feature-set mercury \
  --expected-budget-profile paper_mercury_3rep \
  --expected-contexts blind,memory \
  --expected-api-replicates 3 \
  --expected-folds 5 \
  --expected-test-per-fold 200 \
  --expected-validation-per-fold 0 \
  --max-terminal-invalid-rate 0.05 \
  --output results/phase7_mercury3_provider_comparison_v1.json
```

The validator requires exact write-ahead journal coverage. A dangling paid
attempt fails closed before resume.

For the minimal-versus-Mercury comparison, run
`scripts/validate_cross_feature_llm_pairing.py` with the generated minimal and
Mercury result paths, five reference repeats, three candidate repeats, five
folds, and 200 test sessions/fold. Only common repeat indices 0--2 are paired.
