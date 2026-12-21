// RUN: triton-opt %s --split-input-file -triton-annotate-module='min-sg-size=16 default-grf-count=192' | FileCheck %s --check-prefix=CHECK-SET
// RUN: triton-opt %s --split-input-file -triton-annotate-module='min-sg-size=16' | FileCheck %s --check-prefix=CHECK-UNSET

// COM: 'default-grf-count' is stamped as 'ttig.default_grf_count'; unset, nothing is stamped.

module {
  // CHECK-SET: module attributes {{.*}}ttig.default_grf_count = 192 : i32{{.*}}
  // CHECK-UNSET-NOT: ttig.default_grf_count

  tt.func @kernel() {
    tt.return
  }
}
