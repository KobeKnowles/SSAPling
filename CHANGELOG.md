# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/). Before 1.0, a minor release may
change the public interface; every such change is listed here.

## [Unreleased]

## [0.2.0] - 2026-11-29

### Added

- **Binary parts in documents** (`ssapling.data`): a codec with the
  optional methods `encode_document` and `decode_document` (the
  `DocumentCodec` protocol) keeps a document's large binary values, such as
  a model's weights in a checkpoint, as raw bytes in files of their own
  (`documents/<name>.parts/`), not as base64. `save_document` and
  `load_document` are called as before, so the `checkpoint` stage and
  `Runner.resume` use parts whenever the run's store has such a codec
  (`output=RecordStore(path, codec=...)`). Parts are written before the
  document's lines, so an interrupted save never leaves a document that
  reads as complete, and a missing or wrong-size part raises `StoreError`.
  Records and collections do not have parts.

### Changed

- `STORE_VERSION` is 2. A store is version 1 until a document is first
  written with `encode_document`, and version 2 from then on. Stores written
  by 0.1.0 read as before, and existing codecs write the same bytes as
  before. SSAPling 0.1.0 refuses a version 2 store and asks for an upgrade.
- A document file whose second line is not the document's body raises
  `StoreError`, as other damaged files do, where it raised `KeyError`.

## [0.1.0] - 2026-11-17

The first release. Every area is built, tested and documented.

### Added

- **Core** (`ssapling.core`): registries that map names to implementations,
  with "did you mean" errors; settings declared as dataclasses, checked with
  every problem reported at once, and exported as JSON Schema; YAML (with the
  `yaml` extra) and JSON configuration files, with errors that give the file,
  line and path; building components from settings; a catalogue of every
  registered component; `Execution`, which calls sync and async methods alike;
  `load_named` for `MODULE:NAME` references.
- **Tasks** (`ssapling.tasks`): `Instance`, with inputs, reference,
  descriptors and an equivalence key; `Score`, which is never invented;
  generated and enumerated tasks; partial checks and teaching resources.
- **Teachers** (`ssapling.teachers`): requests and responses, with
  contributions by kind and agent; the teacher contract; `TeacherRunner`, for
  sync and async teachers, in place or in a thread, with timeouts.
- **Models** (`ssapling.models`): act-only and buffered models, and
  `as_buffered`; participants and lanes; state; learning operations and the
  learning signals a model declares; descriptions, with `Refusal` for a model
  that refuses one and says why; diagnostics.
- **Environments** (`ssapling.environments`): reset and step results, keyed by
  agent, with termination and truncation kept apart; turn order;
  capabilities; `EnvironmentRunner`.
- **Data** (`ssapling.data`): records of every attempt, step by step;
  `Instances`, a source of instances made in code; samplers (`uniform`, `stratified`, `generated`); collections that never
  share a problem, with held-out collections served only to assessments;
  provenance; `RecordStore`, a directory of JSON-lines files, optionally
  gzip-compressed, that never overwrites; codecs; batching, optionally in
  worker processes.
- **Interaction** (`ssapling.interaction`): `run_episode`, the episode loop,
  with an optional teacher that observes or intervenes, timing
  (`turn_based`, `deadline`, `real_time`) and lanes; `solve`, for static
  solving; `in_process`, which runs a component in its own process.
- **Evaluate** (`ssapling.evaluate`): the `standard` assessment;
  measurements; aggregation with `group_by`, `where` and equal or pooled
  weighting, where a missing value is never counted as zero; saved and
  reloaded results.
- **Train** (`ssapling.train`): procedures of stages with `once`, `every`,
  `until` and `when` triggers and a stop condition; the built-in stages
  `interact`, `learn_from_data`, `learn_operation`, `update_sampler`, `assess`
  and `checkpoint`; run files that describe a whole run; a run checked in full
  before it starts; seeds derived by name from one root seed (`derive_seed`);
  checkpoints and `Runner.resume`; controllers that decide as the run goes,
  with every decision logged and replayable (`ReplayController`).
- `ssapling.registries`: every area's registry in one place.
- Documentation: an overview with a glossary, a usage guide, an extension
  guide, and one guide per area.
- `examples/arithmetic/`: a complete small project, in which a learner learns
  addition from a tutor.

[Unreleased]: https://github.com/KobeKnowles/SSAPling/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/KobeKnowles/SSAPling/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/KobeKnowles/SSAPling/releases/tag/v0.1.0
