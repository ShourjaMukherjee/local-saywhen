# Smart Turn v3.2

Upstream: `github.com/pipecat-ai/smart-turn` @ `4e12f2b`; weights `pipecat-ai/smart-turn-v3` @ `f766f81`.

| Lead | Status | Evidence |
| --- | --- | --- |
| Weights on Hugging Face | confirmed | `smart-turn-v3.2-{cpu,gpu}.onnx` |
| 16 kHz mono, last 8 s, zero-padded at the start | confirmed | `audio_utils.py`, README |
| Whisper-tiny encoder | confirmed (read) | README |
| About 8 MB int8 ONNX | confirmed | cpu 8.7 MB; gpu (fp32) 32.4 MB |
| BSD-2 | confirmed | `LICENSE`; model card tag `bsd-2-clause` |
| `inference.py` has `predict_endpoint()` | confirmed | but it loads `smart-turn-v3.1.onnx` by relative path |

## Facts

- `SmartTurn` matches `predict_endpoint()` on 12 clips with v3.2-cpu: max abs difference 0.0.
- M3 CPU, median per clip: int8 17 ms, fp32 25 ms.
- CoreML provider loads but is slower (int8 44 ms, fp32 63 ms) and changes scores (max difference int8 0.28, fp32 0.003). Use CPU.
- int8 and fp32 disagree per pause: mean |p difference| 0.09 (en), 0.21 (hi), max 0.95. Aggregate metrics are close. Fix one variant per study.
- eot-bench publishes the fp32 (`gpu`) model, not the int8 one.
