# GLM-TTS offline voice cloning

[PR #11962](https://github.com/vllm-project/vllm-omni/pull/11962) · [Measurements and transcripts](measurements.json) · [352 CPU tests](cpu-tests.json)

**Synthesis text** — 今天天气真不错，适合出去散散步。

**Reference transcript** — 他当时还跟线下其他的站姐吵架，然后，打架进局子了。

The [reference recording](https://github.com/vllm-project/vllm-omni/blob/9ca49bcf22d7b9c77691ce817d5e1f4d26177338/tests/assets/glm_tts/jiayan_zh.wav) is 5.469 seconds long. Its SHA-256 is recorded with every output. The WAV files below are the files passed to Whisper by the test, copied before deletion.

| Run | Mode | Audio | ASR transcript | Text cosine |
| --- | --- | --- | --- | ---: |
| before | sync | [20.200 s WAV](before/sync.wav) | BBBBBB真PSI真不错适合出去上台步C可去上台步 | 0.160 |
| before | async_chunk | [20.200 s WAV](before/async_chunk.wav) | BIN不变叛P起不真配合C真不错适合曲曲三层步三步C个曲三层步 | 0.094 |
| after | sync | [3.380 s WAV](after/sync.wav) | 今天天气真不错,适合出去散散步 | 1.000 |
| after | async_chunk | [3.380 s WAV](after/async_chunk.wav) | 今天天气真不错,适合出去散散步 | 1.000 |

Both base outputs lasted 20.200 s, longer than the 5.469 s reference. Both fell below 0.9 with Whisper small. Both base cases failed with `urllib.error.URLError` during ASR escalation because OpenAI Whisper's large-v3 .pt file was absent offline. To check independently we decoded the same WAV files using the locally cached Transformers version of [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) on CPU. [Detailed results](second-asr.json) document that separate check, including the WAV hashes. The independent text cosines for sync and async respectively were 0.722 and 0.218 on the base, and 1.000 and 1.000 on the head. Both head cases passed the actual test without escalation. The test requires a text cosine above 0.9 and a shorter output than this particular reference clip.

## Configuration

- Base `9ca49bcf22d7b9c77691ce817d5e1f4d26177338` and head `86e0f1f0250447eff0fc13864d1d54569ed99851`
- One NVIDIA L20X, driver 570.133.20, Python 3.12.13, PyTorch 2.14.0+cu130, vLLM 0.35.0, Transformers 5.22.0, openai-whisper 20250625, SoundFile 0.12.1 and pytest 9.1.0
- [GLM-TTS checkpoint](https://huggingface.co/zai-org/GLM-TTS/tree/b3feb691fa4cf590eec4418f6275f95220e58844), [deployment defaults](https://github.com/vllm-project/vllm-omni/blob/86e0f1f0250447eff0fc13864d1d54569ed99851/vllm_omni/deploy/glm_tts.yaml) and [test overrides](https://github.com/vllm-project/vllm-omni/blob/86e0f1f0250447eff0fc13864d1d54569ed99851/tests/e2e/offline_inference/test_glm_tts_expansion.py#L67-L83)
- One request per case. Both stages run eagerly. The AR stage uses seed 42 and bfloat16, the DiT stage float32. Each revision ran both modes once. The reference speaker encoder was [CosyVoice campplus](https://huggingface.co/FunAudioLLM/CosyVoice-300M/tree/24c40509c3c5ea6fe06b5f8790ff99e3714a6bee). Offline `async_chunk` refers to the internal stage handoff. The test reads the completed offline output.
- Cosines use the repository's text metric on the Whisper small Chinese transcript. This test checks the target text and reference-prefix cropping. It does not quantify speaker similarity or streaming performance.

## Reproduction

Use a clean checkout of each revision with the same cached model and test dependencies. Keep the [capture plugin](glm_capture.py) in a separate directory and set `CAPTURE_DIR` to its absolute path. The plugin saves the pytest WAV and records the input, ASR result and duration while leaving the test assertions in place. The exports were verified against each commit's Git tree. Only on the base, remove the test's CUDA skip for issue #10979 so pytest runs it. The base model and test assertions remain unchanged. The candidate already enables both cases. Use an isolated test checkout for the command below. The run used cached models and cached Python package discovery. The installed vLLM-Omni package reported stale version metadata, so we verified the imported source directory for each revision.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$CAPTURE_DIR"
label=after
state=clean
if [ "$(git rev-parse HEAD)" = "9ca49bcf22d7b9c77691ce817d5e1f4d26177338" ]; then
  sed -i '/^@_SKIP_ISSUE_10979$/d' tests/e2e/offline_inference/test_glm_tts_expansion.py
  label=before
  state=dirty
fi
export GLM_AB_RESULTS="$CAPTURE_DIR/artifacts/$label"
echo "$(date -u +%FT%TZ) $(git rev-parse HEAD) $state" > .h200_sync_info
python -m pytest -q -s -p glm_capture -p no:cacheprovider --disable-warnings --tb=short \
  tests/e2e/offline_inference/test_glm_tts_expansion.py
```

[Stage events](stage-trace.json) show both engines starting, one completed prompt, the WAV checksum and each stage shutting down. The [independent ASR script](independent_asr.py) reads the captured WAVs. From the head checkout, run it with the cached Hugging Face checkpoint after both modes finish on both revisions.

```bash
export PYTHONPATH="$PWD:$CAPTURE_DIR"
(cd "$CAPTURE_DIR" && CUDA_VISIBLE_DEVICES="" python independent_asr.py)
```

The CPU checks ran at the head with CUDA devices hidden and `VLLM_TARGET_DEVICE=cpu`.

```bash
CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=cpu python -m pytest -q -m cpu \
  tests/model_executor/models/test_glm_tts_prompt_len.py \
  tests/model_executor/stage_input_processors/test_glm_tts_async_chunk.py \
  tests/worker_v2/test_omni_model_state.py \
  tests/worker_v2/test_omni_ar_model_runner.py \
  tests/model_executor/models/ming3_tts/test_ming3_model_state.py \
  tests/core/sched/test_omni_ar_scheduler_logprobs.py \
  tests/worker_v2/test_mooncake_capture.py
```
