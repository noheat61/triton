// RUN: triton-opt %s -split-input-file -tritongpu-coalesce-async-copy | FileCheck %s

// CHECK: #[[NEW_BLOCKED:.*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: %{{.*}} = ttg.convert_layout %{{.*}} : {{.*}} -> tensor<64x16x!tt.ptr<i8>, #[[NEW_BLOCKED]]>
// CHECK: %{{.*}} = ttg.convert_layout %{{.*}} : {{.*}} -> tensor<64x16xi1, #[[NEW_BLOCKED]]>
// CHECK: %{{.*}} = ttg.convert_layout %{{.*}} : {{.*}} -> tensor<64x16xi8, #[[NEW_BLOCKED]]>
// CHECK: %{{.*}} = ttg.async_copy_global_to_local %{{.*}}: tensor<64x16x!tt.ptr<i8>, #[[NEW_BLOCKED]]>
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
tt.func @async_copy_i8(%input: tensor<64x16x!tt.ptr<i8>, #blocked>,
    %view: !ttg.memdesc<64x16xi8, #shared, #smem, mutable>,
    %mask: tensor<64x16xi1, #blocked>,
    %other: tensor<64x16xi8, #blocked>) {
  %token = ttg.async_copy_global_to_local %input, %view mask %mask other %other: tensor<64x16x!tt.ptr<i8>, #blocked> -> <64x16xi8, #shared, #smem, mutable>
  tt.return
}
}

// -----

// CHECK: #[[NEW_BLOCKED:.*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: %{{.*}} = ttg.convert_layout %{{.*}} : {{.*}} -> tensor<64x16x!tt.ptr<i8>, #[[NEW_BLOCKED]]>
// CHECK: %{{.*}} = ttg.async_copy_global_to_local %{{.*}}: tensor<64x16x!tt.ptr<i8>, #[[NEW_BLOCKED]]>
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
tt.func @async_copy_i8_no_mask_or_other(%input: tensor<64x16x!tt.ptr<i8>, #blocked>,
    %view: !ttg.memdesc<64x16xi8, #shared, #smem, mutable>) {
  %token = ttg.async_copy_global_to_local %input, %view : tensor<64x16x!tt.ptr<i8>, #blocked> -> <64x16xi8, #shared, #smem, mutable>
  tt.return
}
}

// -----

// CHECK: #[[NEW_BLOCKED:.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// CHECK: %{{.*}} = ttg.convert_layout %{{.*}} : {{.*}} -> tensor<64x!tt.ptr<i32>, #[[NEW_BLOCKED]]>
// CHECK: %{{.*}} = ttg.convert_layout %{{.*}} : {{.*}} -> tensor<64xi1, #[[NEW_BLOCKED]]>
// CHECK: %{{.*}} = ttg.convert_layout %{{.*}} : {{.*}} -> tensor<64xi32, #[[NEW_BLOCKED]]>
// CHECK: %{{.*}} = ttg.async_copy_global_to_local %{{.*}}: tensor<64x!tt.ptr<i32>, #[[NEW_BLOCKED]]>
#blocked_small = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared_large_vec = #ttg.swizzled_shared<{vec = 64, perPhase = 1, maxPhase = 8, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
tt.func @async_copy_i32_small(%input: tensor<64x!tt.ptr<i32>, #blocked_small>,
    %view: !ttg.memdesc<64xi32, #shared_large_vec, #smem, mutable>,
    %mask: tensor<64xi1, #blocked_small>,
    %other: tensor<64xi32, #blocked_small>) {
  %token = ttg.async_copy_global_to_local %input, %view mask %mask other %other
      : tensor<64x!tt.ptr<i32>, #blocked_small> -> <64xi32, #shared_large_vec, #smem, mutable>
  tt.return
}
}

// -----

// A load in a linear layout chosen for its register users (here the dot operand
// layout of a tile pruned to 2:4 in the kernel, 4 contiguous f16 per thread)
// is copied in a coalesced layout with 16-byte vectors instead.

// CHECK: #[[COALESCED:.*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: @async_copy_linear_load
// CHECK: %[[PTR:.*]] = ttg.convert_layout %{{.*}} : tensor<128x32x!tt.ptr<f16>, #linear> -> tensor<128x32x!tt.ptr<f16>, #[[COALESCED]]>
// CHECK: ttg.async_copy_global_to_local %[[PTR]], %{{.*}} {contiguity = 8 : i32} : tensor<128x32x!tt.ptr<f16>, #[[COALESCED]]>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [8, 0], [0, 16], [32, 0], [64, 0]], lane = [[0, 4], [0, 8], [1, 0], [2, 0], [4, 0]], warp = [[0, 0], [16, 0]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
tt.func @async_copy_linear_load(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32},
    %view: !ttg.memdesc<128x32xf16, #shared, #smem, mutable>) {
  %c32 = arith.constant dense<32> : tensor<128x1xi32, #linear>
  %rm = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #linear}>>
  %rk = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear}>>
  %m = tt.expand_dims %rm {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #linear}>> -> tensor<128x1xi32, #linear>
  %ms = arith.muli %m, %c32 : tensor<128x1xi32, #linear>
  %k = tt.expand_dims %rk {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear}>> -> tensor<1x32xi32, #linear>
  %mb = tt.broadcast %ms : tensor<128x1xi32, #linear> -> tensor<128x32xi32, #linear>
  %kb = tt.broadcast %k : tensor<1x32xi32, #linear> -> tensor<128x32xi32, #linear>
  %off = arith.addi %mb, %kb : tensor<128x32xi32, #linear>
  %base = tt.splat %a : !tt.ptr<f16> -> tensor<128x32x!tt.ptr<f16>, #linear>
  %ptr = tt.addptr %base, %off : tensor<128x32x!tt.ptr<f16>, #linear>, tensor<128x32xi32, #linear>
  %token = ttg.async_copy_global_to_local %ptr, %view {contiguity = 4 : i32} : tensor<128x32x!tt.ptr<f16>, #linear> -> <128x32xf16, #shared, #smem, mutable>
  tt.return
}
}
