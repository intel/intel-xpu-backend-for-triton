# Controlled B580 unified-attention microbenchmark

Compare upstream attention, PR1 without profiles, and PR1 with the new full-group profiles. All variants use tensor descriptors and the existing CI benchmark workloads, seeds, correctness checks and cache-flushed profiler timing. Run BF16 and FP8 three times, rotating the variant order. Report files and coverage are separated by round, variant and dtype. Only the Triton provider runs.

The CI installation retains its working vLLM pin, `a01451befcf4a0f7cc7247235a486fc42d9f3006`. Before any measurement, an upstream-only patch synchronizes the attention file to `9b2d6eb3461a28fe0309df343b612149db523a05`; its helper file is identical between those revisions. PR1 then applies only its two runtime files from `53be3212d65538cb5ce02b1792baf2d0a856a105`. SHA-256 checks prove the executed attention source matches each revision. Other vLLM files remain at the CI installation pin; these are kernel microbenchmarks, not a full-checkout or serving evaluation.

No Intel Q pre-scaling, V-mask removal, alternate accumulation, fallback tile changes or heads-per-program changes are included. Profiles are copied byte for byte from full-group CI run 48161115787 (14 files, 58 entries). They were generated using the Intel kernel, so this experiment validates their performance on the clean PR1 kernel; it does not assume their winners remain optimal. Unmatched execution regimes retain upstream fallback.

The wrapper's actual keys and selected settings are recorded during existing numerical correctness checks. The original resolver is restored before every timing call. Coverage files distinguish selected and fallback cases; no key is fabricated or rewritten. The unconfigured PR1 uses an empty profile directory and has no bundled profiles.

`provenance.json`, environment details, package versions, exact branch SHA, coverage, per-run CSVs and variance reports are uploaded with the normal CI artifact. Results should be attributed to the recorded attention revisions and this CI software stack, and not to any later revision or to serving performance.
