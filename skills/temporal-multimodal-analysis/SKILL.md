---
name: temporal-multimodal-analysis
description: Extract and retrieve authorized video evidence using a PTS-preserving timeline, shared audio/visual decode, ASR, OCR, scenes and temporal evidence references with measured quality and resource budgets.
---

# Temporal Multimodal Analysis

## Purpose
Turn authorized video into a reproducible, timestamped evidence timeline. A timeline event is a grounded observation, not an unrestricted story summary or proof of media rights.

## When to use
Use for transcript/OCR/scene/code-region extraction, adaptive frame sampling, timeline indexing and temporal evidence retrieval. Do not fetch or train on third-party media without the owning workflow's operation-specific permission.

## Workflow
1. Verify source authority, operation scope, ArtifactRef/hash, duration and retention policy.
2. Probe once with FFprobe; capture streams, VFR/timebase, audio presence, rotation and decode errors.
3. Use a shared decode plan; preserve source PTS, rational timebase and offset mapping.
4. Run VAD/ASR, adaptive visual sampling, OCR, scene/motion analysis and optional code-region recognition as separate versioned lanes.
5. Represent every event with source asset hash, start/end PTS, timebase, modality, payload, confidence, extractor/config version, missingness and evidence refs.
6. Preserve uncertainty and extraction failures; do not represent them as absent events.
7. Cache by content hash + extractor version/config; checkpoints and reprocessing must be deterministic.
8. Begin retrieval with lexical timeline search; add dense embeddings only after judged Recall@k/MRR improvements on a labelled query set.
9. Filter by rights/tenant before retrieval; return precise timestamps and evidence frame refs.
10. Profile actual CPU/GPU, memory, frames/minute, latency, throughput and cost; serialize GPU work on constrained devices.

## Verification
Test VFR, non-zero timebase, corrupt/decode-fail frames, audio-only/video-only, subtitle/overlay changes, timestamp drift, OCR and ASR ground truth, scene-boundary IoU, event recall vs frames/minute, retrieval Recall@k/MRR, hallucinated citation rate, hash mismatch, rights revocation, cache invalidation and cancellation.

## Deliverables
Input manifest, PTS/timebase media manifest, timestamped TimelineEvents, transcript/OCR/scene outputs, retrieval results, extractor versions, rights lineage, quality report and hardware profile.

## Future skill architecture phases
Add SkillManifest and SkillPacks for media preflight, extraction lanes, retrieval and evaluation. Share a canonical timeline with ShortsLM/BharatASR; never duplicate decode/ASR/OCR without a measured reason. A Boss adapter returns artifact references, not raw media in queue messages.
