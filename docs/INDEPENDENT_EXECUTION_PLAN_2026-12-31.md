# VidTrace — independent capability execution plan

**Date:** 31 December 2026  
**Capability role:** Standalone local-first temporal multimodal extraction/retrieval pipeline. Owns decode-once/PTS timeline extraction where selected; must not duplicate ShortsLM stages.

**Status:** adjacent reusable technical capability, not one of the 23 primary specialist/control repositories. This document is a phase plan, not a claim that its phases are complete.

## Phases

### Phase 0 — code/runtime/source audit

Map current CLI, ASR/OCR/scene extraction, storage, CUDA usage, data flow and 3-video benchmark evidence. Verify rights assumptions and exact tool versions.

**Exit gate:** clean baseline run, environment snapshot and reproducible smoke fixtures.

### Phase 1 — canonical media/timeline contract

Define content-addressed input manifest, PTS/timebase, media stream metadata, TimelineEvent, missingness, extractor/config versions and parent/child artifact lineage.

**Exit gate:** schemas validate variable-frame-rate and non-zero timebase fixtures.

### Phase 2 — decode-once and adaptive extraction

Probe once, preserve PTS, share audio/video decode and compare adaptive frame selection against uniform and scene-based baselines.

**Exit gate:** event recall vs frame budget is measured on an authorized labelled set.

### Phase 3 — modality adapters

Stabilize ASR, OCR, scene/motion/code-region extraction behind typed adapters; expose confidence, source locator and failure status.

**Exit gate:** per-modality tests report accuracy/coverage and never hide failed extraction as absence.

### Phase 4 — temporal retrieval

Build lexical and hybrid retrieval over transcript/OCR/timeline events; add dense embeddings only when judged Recall@k/MRR improves.

**Exit gate:** queries return evidence spans with exact timestamp/frame refs and rights filter applied before retrieval.

### Phase 5 — evaluation and hardware profile

Create manually labelled timestamp, OCR, scene and retrieval test set; benchmark p95/runtime, VRAM/RAM, hallucinated events and cost.

**Exit gate:** benchmark reproduces on clean environment; existing three-run RTX 3050 result is not generalized.

### Phase 6 — resilient packaging

Add content-hash cache, checkpointing, bounded frame/storage budget, local CLI/API, structured events, cancellation and backup/cleanup.

**Exit gate:** interrupted jobs resume safely; no duplicate or orphan artifact writes.

### Phase 7 — ShortsLM and Boss adapter

Publish TimelineEvent/ArtifactRef output schema; ShortsLM reuses these outputs rather than recomputing the same ASR/OCR/decode. Add Boss wrapper only if it is operationally useful.

**Exit gate:** cross-contract tests ensure one canonical timeline, rights lineage, PTS fidelity and reproducible output.

## Dependencies

New-Architecture Task/Artifact/Evidence/Rights/Evaluation contracts; BharatASR optional ASR candidate; Reverse-Engineering-Output- for immutable artifacts.

## Consumers

Shorts-Language-Model, Video-Editor-Agent, Youtube-Agent owner-media workflows, Brain-Strom and Boss-Agent.

## Architecture and evidence guardrails

Rights approval precedes any capture/transcription/retention. Preserve PTS and missingness. Do not duplicate decode/ASR/OCR with ShortsLM or claim multi-machine throughput from three local tests.

## Standalone release gate

A capability is independently usable only after clean install/build, deterministic sample workflow, reproducible results, rights/license review, negative/failure tests, environment/model version capture and an operator runbook. A table or architecture report alone is not runtime evidence.

## Boss integration rule

Keep this as a reusable library/CLI/worker unless a genuine cross-agent runtime need requires a wrapper. A service adapter needs a manifest, health/readiness, typed input/output, cancellation, idempotency, artifact/evidence references and passing contract tests. No capability is `BOSS_READY` until its own evaluation/release gates pass.

## First task

Reproduce the current three-video baseline from a clean checkout and turn it into a golden fixture with exact PTS, artifacts, raw logs and hardware profile.


### Phase 8 — Timeline SkillManifest and modality SkillPacks

**Status:** PLANNED after the existing local baseline has a reproducible clean-checkout run.

- Publish SkillManifest for decode/probe, timeline extraction, ASR, OCR, scene/motion and temporal retrieval.
- Compose modality packs with clear dependencies and PTS/timebase compatibility.
- Declare one canonical decode/ASR/OCR owner; consumers such as ShortsLM must reuse results rather than duplicate compute.
- Bind every media operation to RightsEnvelope and ArtifactRef.

**Exit:** packs resolve exact extractor versions and rights; missing dependency/timebase mismatch blocks.

### Phase 9 — Multimodal skill evaluation and federated reuse

- Evaluate PTS fidelity, ASR/OCR/scene accuracy, event recall vs frames/minute, retrieval quality, hallucinated citations and actual hardware resource use.
- Include no-audio, VFR, corrupted input, cancellation, rights revocation, duplicate extraction and cache invalidation cases.
- Publish TimelineEvent/FeatureBundle version and EvaluationRun references for ShortsLM/BharatASR consumers.

**Exit:** consumer contract tests pass with no duplicated extraction; existing three-run RTX 3050 results remain scoped to their exact fixtures.


## SkillPack and future architecture references

- [Repository phase SkillPack](../skill-packs/phase-skill-pack.v1.json)
- [Append-only post-roadmap architecture extensions](POST_ROADMAP_ARCHITECTURE_EXTENSIONS_2027.md)
- [Central skill adoption and governance programme](https://github.com/Arhanpg/Skills.md-/blob/main/docs/SKILL_ADOPTION_AND_PHASE_EXTENSION_2026-12-31.md)

The SkillPack is a phase-selection overlay, not proof of runtime skill loading or callable capability readiness. Preserve the canonical phase numbering above.
