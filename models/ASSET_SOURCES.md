# Model asset sources and notices

## HuBERT base checkpoint

- File: `hubert_base.pt`
- Source: [`lj1995/VoiceConversionWebUI` on Hugging Face](https://huggingface.co/lj1995/VoiceConversionWebUI)
- Pinned revision: `e6d0c1a17da07c33557852f9dfa2bd44cc75737d`
- Download URL: <https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/hubert_base.pt>
- Repository-declared license: MIT (the model card README is empty; review the source repository's license before redistribution).
- Downloaded size: 189,507,909 bytes
- Local SHA-256: `f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96`
- The checkpoint is excluded from Git; this file records provenance only.

## CosyVoice 3

- Model: `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`
- Source: <https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512>
- Pinned revision: `29e01c4e8d000f4bcd70751be16fa94bf3d85a18`
- Model-card license: Apache-2.0; the upstream code is also Apache-2.0.
- Downloaded inference subset: `models/cosyvoice3/` (about 5.1 GiB). Includes the LLM, flow, vocoder, English base, speaker embedding model, and speech tokenizer. Optional duplicate batch/RL and TensorRT artifacts were not downloaded.
- Model files are excluded from Git; see `.gitignore`.

RVC target-speaker checkpoints (`.pth`) and retrieval indexes (`.index`) are not included. Add only checkpoints you have permission to use, and verify their source/license and compatibility before loading. PyTorch checkpoint files may contain pickle data; do not load files from untrusted sources.
