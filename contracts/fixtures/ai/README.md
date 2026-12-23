# AI service fixtures

`predict_ii_v_i_c.json` is a real response of the chord-recognition service (`POST /predict`) for `DE/data/demo/demo-ii_v_i_c.wav`.

- Date: 2026-11-24
- Model: `model_v5_1_fullsong_p3.onnx` (arch_version 5), CPU, Demucs off
- Expected chords: Dm7 (0-1973 ms), G7 (1973-4000 ms), Cmaj7 (4000-8000 ms)
- JSON is pretty-printed (2-space indent); values are exactly as returned.

Regenerate (start the service first with `powershell -File scripts/run-ai-service.ps1`):

```
curl -F file=@DE/data/demo/demo-ii_v_i_c.wav "http://127.0.0.1:8001/predict?separate=false&include_silence=false" > raw.json
python -c "import json;print(json.dumps(json.load(open('raw.json')),indent=2,ensure_ascii=False))" > contracts/fixtures/ai/predict_ii_v_i_c.json
```
