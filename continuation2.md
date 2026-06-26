# Continuation 2

## Added streamlined generation command

Created `scripts/generate_continuation.py` so generation needs only:

- `--model`
- `--prompt`

Supported model inputs:
- `standard`
- `precision`
- `precision semantic` (or `precision_semantic`, or `semantic`)

Defaults are automatic:
- picks latest known checkpoint per model family
- uses `data/realworld/spm_wt2_ptb/spm_wt2_ptb.model`
- disables semantic probe at inference for speed

## Example commands

```bash
python scripts/generate_continuation.py --model standard --prompt "The government said that"
python scripts/generate_continuation.py --model precision --prompt "The government said that"
python scripts/generate_continuation.py --model precision semantic --prompt "The government said that"
```

## Notes
- Optional knobs still exist (`--max_new_tokens`, `--temperature`, `--top_k`, `--checkpoint`, `--spm_model`), but are not required.
- Script prints model, checkpoint, prompt, continuation, and full text in one run.
