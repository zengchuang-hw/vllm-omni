import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def capture_generated_audio(request, monkeypatch):
    module = request.module
    if request.node.originalname != "test_offline_voice_clone_zh":
        return
    import soundfile as sf
    from tests.helpers.media import cosine_similarity_text

    out = Path(os.environ["GLM_AB_RESULTS"])
    out.mkdir(exist_ok=True, parents=True)
    name = request.node.callspec.id
    original_concat = module._concat_audio
    original_asr = module.convert_audio_file_to_text
    original_check = module.assert_audio_speech_response
    ref = Path(module.REFERENCE_PROMPT_WAV_PATH)
    info = {
        "mode": name,
        "revision": Path(".h200_sync_info").read_text().split()[-2],
        "reference_text": module.REF_TEXT,
        "reference_wav": ref.name,
        "reference_sha256": hashlib.sha256(ref.read_bytes()).hexdigest(),
        "reference_duration_s": sf.info(ref).duration,
    }

    def record():
        (out / f"{name}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        print("GLM-AB", json.dumps(info, ensure_ascii=False), flush=True)

    def concat(value):
        if isinstance(value, list):
            info["returned_audio_lengths"] = []
            for index, chunk in enumerate(value):
                if chunk is None:
                    continue
                samples = original_concat(chunk)
                info["returned_audio_lengths"].append(len(samples))
                if len(samples):
                    (out / f"{name}-{index:03d}.f32").write_bytes(samples.astype("<f4").tobytes())
        return original_concat(value)

    def asr(path, *args, **kwargs):
        wav = out / f"{name}.wav"
        shutil.copyfile(path, wav)
        meta = sf.info(wav)
        info.update(sample_rate=meta.samplerate, samples=meta.frames, duration_s=meta.duration,
                    audio_sha256=hashlib.sha256(wav.read_bytes()).hexdigest())
        record()
        transcript = original_asr(path, *args, **kwargs)
        info["transcript"] = transcript
        record()
        return transcript

    def check(response, request_config, **kwargs):
        target = request_config["input"]
        info["synthesis_text"] = target
        info["similarity"] = float(cosine_similarity_text(info["transcript"].strip().lower(), target.strip().lower()))
        record()
        return original_check(response, request_config, **kwargs)

    monkeypatch.setattr(module, "_concat_audio", concat)
    monkeypatch.setattr(module, "convert_audio_file_to_text", asr)
    monkeypatch.setattr(module, "assert_audio_speech_response", check)

