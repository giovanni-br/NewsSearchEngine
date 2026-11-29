"""USD per million tokens, from https://platform.claude.com/docs/en/about-claude/pricing
(checked 2026-11-29). Base (non-batch, uncached) rates."""

from newssearch.eval.llm_cache import Price

QUERYGEN_MODEL = "claude-haiku-4-5-20251001"
# Opus 4.5 (the original choice) returns 404 on this account; Opus 4.6 is the only
# available Opus released (2026-02-04) before the March 2-6 corpus window (ADR-014).
JUDGE_MODEL = "claude-opus-4-6"

PRICES: dict[str, Price] = {
    QUERYGEN_MODEL: Price(input_per_mtok=1.0, output_per_mtok=5.0),
    JUDGE_MODEL: Price(input_per_mtok=5.0, output_per_mtok=25.0),
}
