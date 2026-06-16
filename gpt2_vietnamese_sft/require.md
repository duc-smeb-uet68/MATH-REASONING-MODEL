# Fine-tune Vietnamese GPT-2 for Math Word Problems


Technical note:

```python
SAFE_EOS_ID = 50256
```

Use `SAFE_EOS_ID = 50256` for both `pad_token_id` and `eos_token_id` to avoid token-id errors during training or generation.


# Scoring

For each example:

```text
relative_error = |prediction - gold| / max(1, |gold|)
```

Per-example score:

| Condition | Score |
|---|---:|
| `relative_error <= 0.01` | 10 |
| `relative_error <= 0.10` | 5 |
| `relative_error <= 0.50` | 1 |
| Answer not extractable or too inaccurate | 0 |

`raw_score` is the sum of all per-example scores.

If the test set has `N` examples:

```text
max_raw_score = 10 * N
score_10 = raw_score / N
```
---