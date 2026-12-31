# VidTrace — post-roadmap architecture extensions (2027)

**Status:** PROPOSED, append-only architecture horizon. **Current canonical final phase:** 7. Existing roadmaps and ADRs remain authoritative.

## Preservation and adoption rules

Do not renumber, delete, reorder or silently redefine an existing phase. The following additions are proposed only after the current canonical sequence and require owner approval before implementation. They are not completion evidence. Use the local `skill-packs/phase-skill-pack.v1.json` as a selection aid; generic lifecycle IDs are workflow overlays, not numeric phases. Resolve exact skill owner/version/path before use. The most restrictive approval policy wins.

## Proposed phases

### Phase 8 — Decode-once timeline contract

Define media identity, timebase, PTS, frame/audio intervals, gaps and synchronization metadata with lossless round-trip fixtures.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 9 — Modality adapter and plugin architecture

Add isolated ASR/OCR/scene/audio/vision adapters with versioned feature outputs, caching and explicit skip/reuse decisions.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 10 — Temporal retrieval and provenance graph

Support timestamped evidence queries, cross-modal references, confidence and lineage to source frames/segments.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 11 — Evaluation, uncertainty and failure taxonomy

Measure timestamp drift, extraction quality, missingness, retrieval recall, calibration and robustness across devices/codecs/languages.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 12 — Memory, I/O and resource optimization

Add adaptive sampling, streaming decode, bounded caches, CPU/GPU scheduling and duplicate-work prevention with ShortsLM.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 13 — ShortsLM/Boss worker adapter

Publish bounded worker contracts, status/progress/cancel and artifact refs only after conformance; preserve local-first library/CLI use.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

## Execution gates

For each phase, audit the latest commit and actual baseline; define scope, dependencies and acceptance tests; design before implementation; preserve domain ownership; run relevant unit, integration, contract, negative, security/rights, cancellation/recovery, performance and domain evaluations; update runbooks and rollback evidence. Mark PASS only with exact commit, toolchain, commands, results and retained artifacts. Boss readiness is a separate gate after standalone quality and contract conformance.

**No automatic deployment, publication, spend, merge or destructive data action is authorized by this proposal.** See the [ecosystem phase and skills adoption programme](https://github.com/Arhanpg/Skills.md-/blob/main/docs/SKILL_ADOPTION_AND_PHASE_EXTENSION_2026-12-31.md) and [shared skill contract architecture](https://github.com/Arhanpg/New-Architecture-/blob/main/docs/SKILL_CONTRACTS_AND_PHASED_ADOPTION_2026-12-31.md).



## 6. Social evidence and media timeline provenance extension (proposed)

MoneyPrinterTurbo's render artifacts and script/task records support source-to-output traceability. Monid exposes provider/endpoint/run IDs, structured outputs and actual cost/status; use those as acquisition provenance, not as a substitute for media temporal lineage.

### VidTrace phases 14–19 (append-only)
- **Phase 14:** Add source-run provenance nodes: platform, provider, endpoint, query hash, run ID, retrieval time, output hash and cost.
- **Phase 15:** Link each public post/video/comment/transcript record to canonical URL/ID, publish time and observed-at metric timestamp.
- **Phase 16:** Map downloaded/approved video segments and transcript spans to source PTS/timebase, scene IDs and timeline ranges.
- **Phase 17:** Track trim/speed/crop/transition/overlay transformations from source frames to output frames.
- **Phase 18:** Build queryable lineage from social signal → creative brief → selected asset → render-project revision → final artifact.
- **Phase 19:** Validate missing lineage, inconsistent timestamps, stale signed URLs, content hash changes and retention/deletion events.

