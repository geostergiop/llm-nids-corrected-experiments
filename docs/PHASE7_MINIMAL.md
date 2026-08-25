# Phase 7 Minimal Session Summaries

This profile evaluates the same 1,000 balanced held-out sessions with no-memory
and training-only memory prompts. Five API repeats produce 10,000 logical
decisions per provider.

## Preflight

```bash
: "${TRAFFIC_DB_PATH:?TRAFFIC_DB_PATH is not set}"

python run_all.py --phase 7 --session-mode llm --dry-run \
  --provider openai \
  --session-split-mode source_balanced_5fold \
  --session-eval-mode balanced \
  --session-budget-profile paper_primary \
  --session-llm-context both \
  --session-llm-memory-family-mode neutral \
  --session-openai-api-path responses \
  --session-llm-api-replicates 5 \
  --session-llm-max-calls 10000
```

Repeat the dry run with `--provider anthropic`.

## GPT-5.6 Sol

```bash
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"

python run_all.py --phase 7 --session-mode llm \
  --provider openai \
  --session-split-mode source_balanced_5fold \
  --session-eval-mode balanced \
  --session-budget-profile paper_primary \
  --session-llm-context both \
  --session-llm-memory-family-mode neutral \
  --session-openai-api-path responses \
  --session-llm-api-replicates 5 \
  --session-run-id phase7_minimal_gpt56_v1 \
  --session-llm-max-calls 10000 \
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
  --session-budget-profile paper_primary \
  --session-llm-context both \
  --session-llm-memory-family-mode neutral \
  --session-llm-api-replicates 5 \
  --session-run-id phase7_minimal_sonnet5_v1 \
  --session-llm-max-calls 10000 \
  --allow-large-llm-run

unset ANTHROPIC_API_KEY
```

## Provider gate

```bash
python scripts/validate_and_compare_llm_providers.py \
  --openai-run-id phase7_minimal_gpt56_v1 \
  --anthropic-run-id phase7_minimal_sonnet5_v1 \
  --evaluation-mode balanced \
  --expected-feature-set minimal \
  --expected-budget-profile paper_primary \
  --expected-contexts blind,memory \
  --expected-api-replicates 5 \
  --expected-folds 5 \
  --expected-test-per-fold 200 \
  --expected-validation-per-fold 0 \
  --max-terminal-invalid-rate 0.05 \
  --output results/phase7_minimal_provider_comparison_v1.json
```

Use `--session-resume` only with the exact original command and run ID. Never
replace terminal-invalid rows selectively.
