"""Fail unless the installed Triton is the out-of-tree extension and the installed benchmarks tag its results so."""
import transform_results
from triton.backends.intel import native

assert not native.in_libtriton and native.intel is not None, (
    f"Expected out-of-tree Intel extension, got in_libtriton={native.in_libtriton}, intel={native.intel}")
assert transform_results.resolve_compiler("triton") == "triton-ext", (
    "Installed benchmark wheel does not tag out-of-tree results as triton-ext")
comment = transform_results.extension_comment()
assert comment.startswith("upstream="), f"Missing upstream commit metadata in comment: {comment!r}"
print("Verified OOT reporting:", transform_results.resolve_compiler("triton"), comment)
