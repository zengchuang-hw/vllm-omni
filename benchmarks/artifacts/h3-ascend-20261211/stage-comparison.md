| SP0 profiler field / derived residual | Upstream (s) | Disabled (s) | Layout (s) | Layout + resident 16 (s) |
| --- | ---: | ---: | ---: | ---: |
| `MiniMaxH3Pipeline.encode_prompt` | 0.966 | 0.942 | 0.936 | 1.073 |
| `MiniMaxH3Pipeline._encode_local_media` | 1.272 | 1.349 | 1.271 | 1.377 |
| `MiniMaxH3Pipeline.diffuse` | 193.958 | 193.514 | 188.685 | 182.616 |
| `MiniMaxH3Pipeline.audio_vae.decode_latent` | 1.062 | 1.054 | 1.062 | 1.054 |
| `MiniMaxH3Pipeline.forward` | 203.346 | 202.621 | 197.884 | 192.377 |
| E2E minus forward (unattributed) | 0.593 | 0.845 | 0.917 | 0.972 |
| Forward minus named sub-stages (unattributed) | 5.951 | 5.896 | 5.908 | 5.937 |
