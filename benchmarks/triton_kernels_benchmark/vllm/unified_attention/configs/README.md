This directory contains offline-tuned configurations for the unified attention kernel.
Each JSON file covers one device name and static attention key.

Runtime loading and tuning overrides apply only to XPU. The attention wrapper
keeps its 2D/3D decision and passes that result to the config key builder.
The offline tuner captures that key through an untimed runtime call before
benchmarking candidates. Capturing a key without forcing a config preserves
normal saved-config lookup and heuristic fallback.

XPU tiles mask rows beyond the last complete query/head group, allowing offline
tuning of non-power-of-two groups such as seven query heads per KV head.
These groups keep pointer-based Q/output operations; KV loads may still use TD.

On BMG, offline tuning compares `default` and `256` for 2D workloads and uses
fixed `grf_mode="256"` for 3D decode. Other XPU families continue to compare
both modes; saved `default` configs remain supported.

Static keys contain a `dtypes` signature in Q, K, V, output order, head size,
query heads per KV head, KV block size, tensor-descriptor usage, sliding window
size, and softcap usage. JSON stores `dtypes` as a four-element array; runtime
normalizes it to a tuple. Offline profiles apply only to `KVQuantMode.NONE`;
other KV quantization modes retain heuristic selection.

Example filename:
```text
H=128,G=16,B=16,dev=Intel(R)_Arc(TM)_B580_Graphics,dt=401736f1,td=1,sc=0,w=0.json
```

`H` is head size, `G` is query heads per KV head, `B` is KV block size, and
`dev` is the device name with spaces replaced by underscores.
`dt` is the first eight hexadecimal characters of SHA-256 over the full Q, K, V,
and output dtype names. Full dtype names and static keys remain in the JSON and
are checked when loading.

`td` and `sc` (softcap) are flags encoded as 0 or 1, and `w` is the sliding-window
size (0 disables it). Regenerate older profiles with separate dtype fields and
`kq` filenames before using them with this schema.

Within each file, entries match the 2D/3D path and maximum
Q/KV-length buckets. Runtime selects the nearest recorded sequence count, then the
nearest query-work point (total query tokens × query heads) at that sequence count.
Both selections use absolute distance and choose the smaller value on a tie.
Each entry selects `block_m`, `tile_size`, `num_warps`, `num_stages`, and
`grf_mode`. A `null` config selects the heuristic fallback; missing
profiles or unmatched dynamic regimes also use the fallback.

One file-loading cache remembers parsed profiles and missing files. A directory
set with `VLLM_TUNED_CONFIG_FOLDER` takes precedence over bundled profiles;
uncovered regimes fall through to the bundled file. Call `clear_profile_cache()`
after replacing files in a running process.
