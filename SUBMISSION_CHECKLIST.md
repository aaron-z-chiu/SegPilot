# SegPilot submission checklist

Technical completion is supported by `experiments/research_completion_20261104/report-final-quality-verification.json`. The manuscript is ready for student review and course-specific packaging.

- [x] Existing local research environment and CUDA pipeline verified.
- [x] Dataset preprocessing/annotation semantics audited; no invalidating defect found.
- [x] Original 20-epoch evidence preserved; 114-file inventory recorded.
- [x] Reliable separate 60-epoch supervised reference completed and reloaded metrics verified.
- [x] Configuration, split, source, checkpoint and compute tracing implemented.
- [x] Instrumented student/EMA resume, validation-loss regression and runner-lock checks passed.
- [x] Full four-method core comparison and clean-validation teacher diagnostics completed and audited.
- [x] Annotation-efficiency training, validation and frozen test comparison at 5%, 10%, and 20% completed.
- [x] Evidence-driven threshold/band-CE ablations and matched supervised objective control completed and interpreted.
- [x] Principal final comparison trained with three independent training seeds; all fifteen selected validation checkpoints reloaded exactly.
- [x] All fifteen checkpoints frozen before new official-test access; manifest timestamp/hash recorded.
- [x] All fifteen final evaluations and report figures/tables generated from machine-readable evidence.
- [x] Supplied Report/main.tex retained; author names, affiliation and CVPR style preserved.
- [x] Complete research manuscript, method equations, two algorithms, local vector PDF figures and verified-reference bibliography compiled locally.
- [x] All 19 final PDF pages visually inspected and numerical claims audited.
- [x] Copied Report/ compiled independently with all project-specific assets inside it.
- [x] README, PROGRESS, execution_state.json and CONTINUE reflect final observed state.
- [x] All 114 original-artifact hashes verified after research completion.
- [x] Final 20-test suite, Python compilation and real CUDA/environment recheck passed.
- [x] Source-and-evidence ZIP prepared with a per-file checksum manifest and verified archive contents; dataset/weights/environment excluded.

## Recommended delivery content

Include source, configs, scripts, tests, dependency lock, research protocol/log, compact experiment/result metadata, generated final figures/tables, and the self-contained Report directory. Keep .venv, local compilers/Python, dataset archives/images and large checkpoints outside Git. Preserve checkpoint locations and hashes in the experiment records; supply weights separately only if required by the course.

## Student review

- [ ] Students review the complete manuscript and confirm the supplied equal-contribution authorship; the repository does not establish member-specific activities.
- [ ] Confirm course submission requirements and package the documented deliverables, supplying weights separately only if required.

The registered study has no unfinished experiments. Further annotation-subset replication, more training seeds, and compute-matched comparisons are future research, not missing measurements to fill into this submission. Three training seeds describe variability conditional on one label subset; single-seed ablations do not establish statistical reliability.
