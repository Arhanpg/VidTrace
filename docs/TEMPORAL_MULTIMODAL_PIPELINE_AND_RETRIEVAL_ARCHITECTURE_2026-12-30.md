# VidTrace: temporal multimodal extraction, retrieval and pipeline architecture

**Status:** architecture extension and benchmark plan. Existing VidTrace is an actual local-first extractor with transcript/OCR/scene/timeline artifacts and a recorded local RTX 3050 test; measured results are specific to those three runs and are not universal throughput claims.

## 1. System role

VidTrace converts authorized video into a searchable, timestamped evidence artifact: speech, screen text, code-like regions, visual/scene changes and linked evidence frames. This is useful for owner-created video research, tutorial knowledge, production review and internal multimodal memory. It does not by itself grant rights to fetch, transcribe, retain or train on a third-party YouTube video.

## 2. Five pipeline architectures

| Candidate | Design | Strength | Limitation |
|---|---|---|---|
| V1 transcript-only | ASR and word timestamps | Cheap speech retrieval | No visual/screen context |
| V2 uniform frame + OCR | Fixed interval screenshots and OCR | Simple visual text extraction | Wastes compute on static screens and misses brief changes |
| V3 adaptive multimodal lanes | ASR/VAD + adaptive frame sampling + OCR/scene/motion, each with timestamp | Efficient coverage and source modality evidence | Cross-modal fusion needs schema discipline |
| V4 unified VLM/video model | Model reasons over selected frames, transcript and context | High-level summarization and semantic scene labels | High cost, hallucination, coarse timestamps, GPU constraints |
| V5 temporal evidence graph | Unified TimelineEvent graph with transcript, OCR, scene, code, audio events, entities and evidence frames; hybrid search/RAG | Time-aware retrieval, cross-modal citations and downstream reasoning | More indexing and evaluation complexity |

**Provisional target:** V5 logical timeline with V3 extraction. Introduce V4 selectively for ambiguous scenes and narrative/visual questions. Do not replace currently working adapters without same-input evaluation.

## 3. Timeline schema

Each TimelineEvent should include:
- event ID, source asset hash and parent artifact;
- modality (speech, OCR, scene, code, screenshot, audio);
- start/end PTS and rational timebase, source stream and frame/sample index;
- text/payload, language, bounding box/region if visual;
- confidence, quality state and missingness reason;
- extractor/model/version/config and run ID;
- evidence-frame/artifact hashes and rights reference.

Retain source PTS/timebase and explicit offset mapping when segments are chunked. Do not assume every video is constant-frame-rate. Never discard uncertain/failed stages and represent them as silence or empty scenes.

## 4. Decode and sampling strategy

Probe once with FFprobe. Use a shared decode plan where practical. Audio is extracted once for VAD/ASR and signal analysis. Visual sampling is adaptive:
- sparse samples for static regions;
- higher density around scene changes, OCR changes or high motion;
- optional targeted frame extraction around transcript phrases or human bookmarks;
- bounded maximum frames/minute and image size.

The current adaptive sampling approach should be preserved and benchmarked against uniform 0.5s, 1s, 2s and scene-change-only baselines. Choose thresholds from Recall vs compute, not intuition.

## 5. Five retrieval architectures

1. lexical full-text search over transcript/OCR;
2. dense text embeddings;
3. hybrid lexical+dense retrieval with reranking;
4. visual late-interaction retrieval over keyframes/screens;
5. temporal evidence retrieval combining text, image, time-range, event graph and rights filters.

Start with lexical retrieval and the current unified timeline. Add embeddings only after Recall@k and MRR/nDCG improve on manually judged queries. Apply source-rights/tenant filters before retrieval. Results cite precise time span and evidence artifact.

## 6. Model and hardware routing

Current README describes sequential GPU usage: Whisper then release memory, PaddleOCR then release memory, then CPU fusion. Preserve the single-GPU-slot scheduler for the RTX 3050 4 GB. Record exact run hardware, checkpoint, device, precision, memory peak, runtime and failure reason. Do not generalize the three lecture test timings to other videos or machines.

Use CPU for hashing, metadata, simple motion/sampling and deterministic fusion where efficient. Batch VLM requests only for approved material and when the question needs semantic interpretation.

## 7. Evaluation

Create a human-labelled set with precise word/audio timestamps, OCR boxes/text, scene boundaries, code changes and cross-modal associations. Measure:
- ASR WER/CER by language and alignment deviation;
- OCR character/word error and bounding-box overlap;
- scene-boundary temporal F1/IoU;
- adaptive sampler event recall vs frames/minute;
- retrieval Recall@k, MRR/nDCG and time-span overlap;
- hallucinated event/citation rate;
- throughput, p95 latency, peak RAM/VRAM and cost per accepted hour.

The existing 3-video RTX run is a reproducible case study, not a multi-machine benchmark; preserve its raw logs and environment.

## 8. Integrations

BharatASR supplies optional ASR candidate adapters; it is not automatically selected as best. Shorts-Language-Model can consume VidTrace feature outputs through a shared timeline schema, but must not duplicate the same decode/ASR/OCR computation. Video-Editor-Agent can consume timestamped shot/transcript markers as edit suggestions. Rights and source policy are checked by the owning platform/asset repository before this pipeline starts.

## 9. Release gate

Every stage must be resumable, content-hash cacheable, bounded by time/frame/storage budgets and independently inspectable. A report must expose missingness and source PTS. Before changing default model/sampling settings, run same-asset regression and publish exact hardware and quality/cost deltas.
