// RUN: triton-opt %s -split-input-file -triton-sparse-group-permute | FileCheck %s

// The scores are cut into groups of four keys and fed to tt.dot_sparse: the
// rhs load reads its columns in permuted order and the result is put back in
// key order before anything else sees it.

// CHECK-LABEL: @dfss_scores
tt.func @dfss_scores(%q: tensor<64x64xf16>, %kptr: tensor<64x32x!tt.ptr<f16>>,
                     %v: tensor<32x64xf16>, %meta: tensor<64x2xi16>) -> tensor<64x64xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32>
  %acc = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  // CHECK: %[[P0:.*]] = tt.reshape %{{.*}} : tensor<64x32x!tt.ptr<f16>> -> tensor<64x2x4x2x2x!tt.ptr<f16>>
  // CHECK: %[[P1:.*]] = tt.trans %[[P0]] {order = array<i32: 0, 1, 3, 2, 4>} : tensor<64x2x4x2x2x!tt.ptr<f16>> -> tensor<64x2x2x4x2x!tt.ptr<f16>>
  // CHECK: %[[P2:.*]] = tt.reshape %[[P1]] : tensor<64x2x2x4x2x!tt.ptr<f16>> -> tensor<64x32x!tt.ptr<f16>>
  // CHECK: %[[K:.*]] = tt.load %[[P2]]
  // CHECK-NOT: tt.load
  %k = tt.load %kptr : tensor<64x32x!tt.ptr<f16>>
  // CHECK: %[[S:.*]] = tt.dot %{{.*}}, %[[K]], %{{.*}}
  %s = tt.dot %q, %k, %zero : tensor<64x64xf16> * tensor<64x32xf16> -> tensor<64x32xf32>
  // CHECK: %[[R0:.*]] = tt.reshape %[[S]] : tensor<64x32xf32> -> tensor<64x2x2x4x2xf32>
  // CHECK: %[[R1:.*]] = tt.trans %[[R0]] {order = array<i32: 0, 1, 3, 2, 4>} : tensor<64x2x2x4x2xf32> -> tensor<64x2x4x2x2xf32>
  // CHECK: %[[R2:.*]] = tt.reshape %[[R1]] : tensor<64x2x4x2x2xf32> -> tensor<64x32xf32>
  // CHECK: arith.mulf %[[R2]]
  %c = arith.constant dense<2.000000e+00> : tensor<64x32xf32>
  %scaled = arith.mulf %s, %c : tensor<64x32xf32>
  %g = tt.reshape %scaled : tensor<64x32xf32> -> tensor<64x8x2x2xf32>
  %lo, %hi = tt.split %g : tensor<64x8x2x2xf32> -> tensor<64x8x2xf32>
  %kept = tt.reshape %lo : tensor<64x8x2xf32> -> tensor<64x16xf32>
  %p = arith.truncf %kept : tensor<64x16xf32> to tensor<64x16xf16>
  %o = tt.dot_sparse %p, %v, %acc, %meta : tensor<64x16xf16> meta tensor<64x2xi16> * tensor<32x64xf16> -> tensor<64x64xf32>
  tt.return %o : tensor<64x64xf32>
}

// -----

// Through a transposed rhs, the permutation lands on dim 0 of the loaded tile.

// CHECK-LABEL: @dfss_scores_trans_k
tt.func @dfss_scores_trans_k(%q: tensor<64x64xf16>, %kptr: tensor<32x64x!tt.ptr<f16>>,
                             %v: tensor<32x64xf16>, %meta: tensor<64x2xi16>) -> tensor<64x64xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32>
  %acc = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  // CHECK: tt.reshape %{{.*}} : tensor<32x64x!tt.ptr<f16>> -> tensor<2x4x2x2x64x!tt.ptr<f16>>
  // CHECK: tt.trans %{{.*}} {order = array<i32: 0, 2, 1, 3, 4>}
  // CHECK: %[[K:.*]] = tt.load
  // CHECK: %[[KT:.*]] = tt.trans %[[K]] {order = array<i32: 1, 0>}
  // CHECK: tt.dot %{{.*}}, %[[KT]], %{{.*}}
  %k = tt.load %kptr : tensor<32x64x!tt.ptr<f16>>
  %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<32x64xf16> -> tensor<64x32xf16>
  %s = tt.dot %q, %kt, %zero : tensor<64x64xf16> * tensor<64x32xf16> -> tensor<64x32xf32>
  %g = tt.reshape %s : tensor<64x32xf32> -> tensor<64x8x2x2xf32>
  %lo, %hi = tt.split %g : tensor<64x8x2x2xf32> -> tensor<64x8x2xf32>
  %kept = tt.reshape %lo : tensor<64x8x2xf32> -> tensor<64x16xf32>
  %p = arith.truncf %kept : tensor<64x16xf32> to tensor<64x16xf16>
  %o = tt.dot_sparse %p, %v, %acc, %meta : tensor<64x16xf16> meta tensor<64x2xi16> * tensor<32x64xf16> -> tensor<64x64xf32>
  tt.return %o : tensor<64x64xf32>
}

// -----

// Without a tt.dot_sparse downstream, the dot is left alone.

// CHECK-LABEL: @groups_without_sparse_dot
tt.func @groups_without_sparse_dot(%q: tensor<64x64xf16>, %k: tensor<64x32xf16>) -> tensor<64x8x2x2xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32>
  // CHECK-NOT: tt.trans
  %s = tt.dot %q, %k, %zero : tensor<64x64xf16> * tensor<64x32xf16> -> tensor<64x32xf32>
  %g = tt.reshape %s : tensor<64x32xf32> -> tensor<64x8x2x2xf32>
  tt.return %g : tensor<64x8x2x2xf32>
}

// -----

// The metadata of four neighbouring groups is OR'ed out of a split chain; once
// the scores are permuted those groups sit in four lanes, so the packing is
// rewritten as a reduction over a [..., 4] view with shifts 4 * j.

// CHECK-LABEL: @dfss_meta_packing
tt.func @dfss_meta_packing(%q: tensor<64x64xf16>, %k: tensor<64x32xf16>,
                           %v: tensor<32x64xf16>, %nib: tensor<64x8xi32>) -> tensor<64x64xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32>
  %acc = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c4 = arith.constant dense<4> : tensor<64x2xi32>
  %c8 = arith.constant dense<8> : tensor<64x2xi32>
  %c12 = arith.constant dense<12> : tensor<64x2xi32>
  %s = tt.dot %q, %k, %zero : tensor<64x64xf16> * tensor<64x32xf16> -> tensor<64x32xf32>
  %g = tt.reshape %s : tensor<64x32xf32> -> tensor<64x8x2x2xf32>
  %lo, %hi = tt.split %g : tensor<64x8x2x2xf32> -> tensor<64x8x2xf32>
  %kept = tt.reshape %lo : tensor<64x8x2xf32> -> tensor<64x16xf32>
  %p = arith.truncf %kept : tensor<64x16xf32> to tensor<64x16xf16>
  // CHECK: %[[N:.*]] = tt.reshape %{{.*}} : tensor<64x8xi32> -> tensor<64x2x2x2xi32>
  // CHECK: %[[X:.*]] = tt.reshape %[[N]] : tensor<64x2x2x2xi32> -> tensor<64x2x4xi32>
  // CHECK: %[[J:.*]] = tt.make_range {end = 4 : i32, start = 0 : i32}
  // CHECK: %[[SH:.*]] = arith.muli %[[J]], %{{.*}} : tensor<4xi32>
  // CHECK: %[[SH0:.*]] = tt.expand_dims
  // CHECK: %[[SH1:.*]] = tt.expand_dims %[[SH0]]
  // CHECK: %[[SHB:.*]] = tt.broadcast %[[SH1]] : tensor<1x1x4xi32> -> tensor<64x2x4xi32>
  // CHECK: %[[XS:.*]] = arith.shli %[[X]], %[[SHB]]
  // CHECK: %[[M:.*]] = "tt.reduce"(%[[XS]]) <{axis = 2 : i32}>
  // CHECK: arith.ori
  // CHECK-NOT: tt.split %{{.*}} : tensor<64x2x2xi32>
  // CHECK: arith.trunci %[[M]]
  %n = tt.reshape %nib : tensor<64x8xi32> -> tensor<64x2x2x2xi32>
  %ne, %no = tt.split %n : tensor<64x2x2x2xi32> -> tensor<64x2x2xi32>
  %n0, %n2 = tt.split %ne : tensor<64x2x2xi32> -> tensor<64x2xi32>
  %n1, %n3 = tt.split %no : tensor<64x2x2xi32> -> tensor<64x2xi32>
  %s1 = arith.shli %n1, %c4 : tensor<64x2xi32>
  %s2 = arith.shli %n2, %c8 : tensor<64x2xi32>
  %s3 = arith.shli %n3, %c12 : tensor<64x2xi32>
  %m01 = arith.ori %n0, %s1 : tensor<64x2xi32>
  %m012 = arith.ori %m01, %s2 : tensor<64x2xi32>
  %m = arith.ori %m012, %s3 : tensor<64x2xi32>
  %meta = arith.trunci %m : tensor<64x2xi32> to tensor<64x2xi16>
  %o = tt.dot_sparse %p, %v, %acc, %meta : tensor<64x16xf16> meta tensor<64x2xi16> * tensor<32x64xf16> -> tensor<64x64xf32>
  tt.return %o : tensor<64x64xf32>
}

// -----

// Nibbles that provably fit in 4 bits (here selects of constants and i1
// extensions, as tl.sparsify_2_4 builds them) leave the top 16 bits of each i32
// free, so word pairs share an i32 before the reduction: one shift by
// 4 * j + 16 * h, an in-thread reduction over h, then the cross-lane one over j.

// CHECK-LABEL: @dfss_meta_packing_paired
tt.func @dfss_meta_packing_paired(%q: tensor<64x64xf16>, %k: tensor<64x32xf16>,
                                  %v: tensor<32x64xf16>, %both: tensor<64x8xi1>,
                                  %h01: tensor<64x8xi1>) -> tensor<64x64xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32>
  %acc = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c4 = arith.constant dense<4> : tensor<64x2xi32>
  %c8 = arith.constant dense<8> : tensor<64x2xi32>
  %c12 = arith.constant dense<12> : tensor<64x2xi32>
  %n4 = arith.constant dense<4> : tensor<64x8xi32>
  %n8 = arith.constant dense<8> : tensor<64x8xi32>
  %s = tt.dot %q, %k, %zero : tensor<64x64xf16> * tensor<64x32xf16> -> tensor<64x32xf32>
  %g = tt.reshape %s : tensor<64x32xf32> -> tensor<64x8x2x2xf32>
  %lo, %hi = tt.split %g : tensor<64x8x2x2xf32> -> tensor<64x8x2xf32>
  %kept = tt.reshape %lo : tensor<64x8x2xf32> -> tensor<64x16xf32>
  %p = arith.truncf %kept : tensor<64x16xf32> to tensor<64x16xf16>
  %h = arith.extui %h01 : tensor<64x8xi1> to tensor<64x8xi32>
  %n8h = arith.addi %n8, %h : tensor<64x8xi32>
  %nib = arith.select %both, %n4, %n8h : tensor<64x8xi1>, tensor<64x8xi32>
  // CHECK: %[[N:.*]] = tt.reshape %{{.*}} : tensor<64x8xi32> -> tensor<64x2x2x2xi32>
  // CHECK: %[[X:.*]] = tt.reshape %[[N]] : tensor<64x2x2x2xi32> -> tensor<64x1x2x4xi32>
  // CHECK: %[[XS:.*]] = arith.shli %[[X]], %{{.*}} : tensor<64x1x2x4xi32>
  // CHECK-NOT: arith.andi
  // CHECK: %[[R0:.*]] = "tt.reduce"(%[[XS]]) <{axis = 2 : i32}>
  // CHECK: arith.ori
  // CHECK: %[[R1:.*]] = "tt.reduce"(%[[R0]]) <{axis = 2 : i32}>
  // CHECK: arith.ori
  // CHECK: %[[HI:.*]] = arith.shrui %[[R1]], %{{.*}} : tensor<64x1xi32>
  // CHECK: %[[W:.*]] = tt.join %[[R1]], %[[HI]] : tensor<64x1xi32> -> tensor<64x1x2xi32>
  // CHECK: %[[M:.*]] = tt.reshape %[[W]] : tensor<64x1x2xi32> -> tensor<64x2xi32>
  // CHECK: arith.trunci %[[M]]
  %n = tt.reshape %nib : tensor<64x8xi32> -> tensor<64x2x2x2xi32>
  %ne, %no = tt.split %n : tensor<64x2x2x2xi32> -> tensor<64x2x2xi32>
  %n0, %n2 = tt.split %ne : tensor<64x2x2xi32> -> tensor<64x2xi32>
  %n1, %n3 = tt.split %no : tensor<64x2x2xi32> -> tensor<64x2xi32>
  %s1 = arith.shli %n1, %c4 : tensor<64x2xi32>
  %s2 = arith.shli %n2, %c8 : tensor<64x2xi32>
  %s3 = arith.shli %n3, %c12 : tensor<64x2xi32>
  %m01 = arith.ori %n0, %s1 : tensor<64x2xi32>
  %m012 = arith.ori %m01, %s2 : tensor<64x2xi32>
  %m = arith.ori %m012, %s3 : tensor<64x2xi32>
  %meta = arith.trunci %m : tensor<64x2xi32> to tensor<64x2xi16>
  %o = tt.dot_sparse %p, %v, %acc, %meta : tensor<64x16xf16> meta tensor<64x2xi16> * tensor<32x64xf16> -> tensor<64x64xf32>
  tt.return %o : tensor<64x64xf32>
}

// -----

// Shifts that are not c0 + j * step have no single-reduction form.

// CHECK-LABEL: @dfss_meta_packing_irregular
tt.func @dfss_meta_packing_irregular(%q: tensor<64x64xf16>, %k: tensor<64x32xf16>,
                                     %v: tensor<32x64xf16>, %nib: tensor<64x8xi32>) -> tensor<64x64xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x32xf32>
  %acc = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c4 = arith.constant dense<4> : tensor<64x2xi32>
  %c8 = arith.constant dense<8> : tensor<64x2xi32>
  %c12 = arith.constant dense<12> : tensor<64x2xi32>
  %s = tt.dot %q, %k, %zero : tensor<64x64xf16> * tensor<64x32xf16> -> tensor<64x32xf32>
  %g = tt.reshape %s : tensor<64x32xf32> -> tensor<64x8x2x2xf32>
  %lo, %hi = tt.split %g : tensor<64x8x2x2xf32> -> tensor<64x8x2xf32>
  %kept = tt.reshape %lo : tensor<64x8x2xf32> -> tensor<64x16xf32>
  %p = arith.truncf %kept : tensor<64x16xf32> to tensor<64x16xf16>
  // CHECK-NOT: tt.reduce
  %n = tt.reshape %nib : tensor<64x8xi32> -> tensor<64x2x2x2xi32>
  %ne, %no = tt.split %n : tensor<64x2x2x2xi32> -> tensor<64x2x2xi32>
  %n0, %n2 = tt.split %ne : tensor<64x2x2xi32> -> tensor<64x2xi32>
  %n1, %n3 = tt.split %no : tensor<64x2x2xi32> -> tensor<64x2xi32>
  %s1 = arith.shli %n1, %c8 : tensor<64x2xi32>
  %s2 = arith.shli %n2, %c4 : tensor<64x2xi32>
  %s3 = arith.shli %n3, %c12 : tensor<64x2xi32>
  %m01 = arith.ori %n0, %s1 : tensor<64x2xi32>
  %m012 = arith.ori %m01, %s2 : tensor<64x2xi32>
  %m = arith.ori %m012, %s3 : tensor<64x2xi32>
  %meta = arith.trunci %m : tensor<64x2xi32> to tensor<64x2xi16>
  %o = tt.dot_sparse %p, %v, %acc, %meta : tensor<64x16xf16> meta tensor<64x2xi16> * tensor<32x64xf16> -> tensor<64x64xf32>
  tt.return %o : tensor<64x64xf32>
}
