# LiveKit eot-bench

Harness `github.com/livekit/eot-bench` @ `d9b5675`; data `livekit/eot-bench-data` @ `ae834af`.

| Lead | Status | Evidence |
| --- | --- | --- |
| Smart Turn v3.2 adapter | confirmed | `eot_harness/smart_turn_adapter.py`, fp32 model |
| VAD-only baseline | confirmed, no VAD runs | silence timeout on annotated pause lengths (`metrics.py`, `comparison.py`) |
| `eot-harness predict` | confirmed | ran on Hindi |
| `eot-harness compute-metrics` | not checked | read only |
| Published outputs in `output/` | confirmed | predictions, metrics, reports |
| 14 languages, about 400 turns each | confirmed except English | en 2288, hi 400 (dataset card) |
| Pauses labelled hold / eot, word timestamps | confirmed | parquet schema |
| en false cutoffs at 300 ms: Smart Turn 46.8 %, VAD 79.3 % | confirmed, reproduced | `scripts/repro_baseline.py` |
| en delay at 5 % false cutoffs: 1384 ms, 1600 ms | confirmed, reproduced | same |
| Data licence | conflict | dataset card: `license: cc-by-4.0`. eot-bench README: "Apache-2.0 alongside this repo". `LICENSE` (Apache-2.0) is in the code repo; the dataset repo has none. Attribute under CC-BY 4.0 and ask LiveKit. |

## Data

- Size: en 591 MB (2 files), hi 101 MB, all languages about 2.0 GB.
- Fields: `id`, `audio` (16 kHz WAV bytes), `language`, `duration`, `silence_spans` (`start`, `end`, `label`), `words` (`start`, `end`, `word`), `messages`, `cohort`.
- en cohorts: general 400, accented 800, short_turns 1088. Half of short_turns have no eot pause.
- Scored pauses: en 3902 (2158 hold, 1744 eot), hi 952 (552 hold, 400 eot). Holds under 0.2 s or over 5 s are dropped.
- Turn length (en): median 5.1 s, 27 % over 8 s, max 85 s.

## Scoring

- One score per pause, on audio from turn start to 0.2 s into the pause. Nothing later is seen.
- Policy: end the turn `action_delay` (0.2 to 1.0 s) into a pause if `p > threshold`, else at `timeout` (1 to 3.5 s).
- False cutoff: share of holds where that fires before speech resumes. Latency: mean wait over eot pauses.

## Matters for ablations

- Clips are not cut at pause onset: audio runs to the end of the last pause. `eval/data.py` does the cut.
- eot pauses last exactly 1.5 or 3.5 s (one exception) and are mostly digital zeros: looks like added padding. Do not use audio past the score point.
- The 200 ms the model hears has more exact zeros before eot than before hold (hi 49 % vs 38 %, en general 38 % vs 24 %). Possible shortcut cue; control for it in silence edits.
- Edits get `pause.start` and `pause.words` to locate the final word and the pause.
- Clips over 8 s are truncated from the front; shorter ones are left-padded with zeros. Edits that change length move this boundary.
