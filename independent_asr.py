import hashlib
import json
from pathlib import Path
import time

import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from tests.helpers.media import cosine_similarity_text

identifier = "openai/whisper-large-v3"
revision = "06f233fe06e710322aca913c1bc4249a0d71fce1"
args = {"local_files_only": True, "revision": revision}
processor = WhisperProcessor.from_pretrained(identifier, **args)
model = WhisperForConditionalGeneration.from_pretrained(identifier, dtype=torch.float32, **args).eval()
results = []
for label in ("before", "after"):
    for mode in ("sync", "async_chunk"):
        file = Path("artifacts") / label / (mode+".wav")
        deadline = time.time() + 1800
        while not file.with_suffix(".json").exists() and time.time() < deadline:
            time.sleep(5)
        info = json.loads(file.with_suffix(".json").read_text())
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        assert digest == info["audio_sha256"]
        samples, rate = sf.read(file, dtype="float32")
        assert rate == 24000
        samples = resample_poly(samples, 2, 3)
        features = processor(samples, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            tokens = model.generate(**features, language="zh", task="transcribe", do_sample=False)
        text = processor.batch_decode(tokens, skip_special_tokens=True)[0]
        target = "今天天气真不错，适合出去散散步。"
        result = dict(file=str(file.relative_to("artifacts")), model=identifier, revision=revision,
                      backend="transformers", audio_sha256=digest, transcript=text, target=target,
                      similarity=float(cosine_similarity_text(text.strip().lower(),target.strip().lower())))
        print(result,flush=True)
        results.append(result)
        Path("second-asr.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")

