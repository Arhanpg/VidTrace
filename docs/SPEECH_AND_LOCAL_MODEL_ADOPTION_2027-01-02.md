# Speech and local-model source adoption — VidTrace — 2 January 2027

## Sources

- [Hugging Face Speech-to-Speech](https://github.com/huggingface/speech-to-speech), Apache-2.0: VAD/streaming ASR event and cancellation patterns. The repository uses only relevant audio-stage boundaries; the voice-dialogue and TTS stack is not imported.
- [AlexsJones/LLMFit](https://github.com/AlexsJones/llmfit), MIT: local hardware/model fit estimates, which do not replace measured extractor benchmarks.
- [Panniantong/Agent-Reach](https://github.com/Panniantong/Agent-Reach), MIT: source adapter/session ownership reference only, not a permission grant or replacement acquisition engine.

## Existing architecture preserved

VidTrace remains authoritative for shared decode, PTS/timebase, temporal TimelineEvents, ASR/OCR/scene lanes, caching, retrieval and evidence frames. BharatASR remains canonical for Indic ASR language/domain evaluation. ShortsLM owns its source discovery and acquisition flow. No duplicate downloader, OCR engine or ASR worker is added by this document.

## Central skills referenced

- `data-ai.local-speech-pipeline-orchestration`
- `data-ai.local-model-capacity-planning`
- `market-research.permissioned-web-intelligence` (optional source intake)

All references are instruction-only. Actual extractor adapters require implementation, source permission, artifact lineage, schema tests and measured performance.
