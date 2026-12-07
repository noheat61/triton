#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/Support/Debug.h"

namespace mlir::triton {

#define GEN_PASS_DEF_TRITONSPARSEGROUPPERMUTE
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

#define DEBUG_TYPE "triton-sparse-group-permute"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "]: " << X << "\n")

namespace {

// Within each run of 16 columns, a column index splits into (t, a, b) as
// key = 4t + 2a + b, and the m16n8 accumulator holds it at physical column
// 8a + 2t + b. permuteDim reorders one dimension of a tensor between these two
// orders with a reshape/trans/reshape, which only renames elements.
constexpr int64_t kChunk = 16;

// Returns x with dimension `dim` reordered from key order to physical order
// (toPhysical) or back.
Value permuteDim(OpBuilder &b, Location loc, Value x, int dim,
                 bool toPhysical) {
  auto ty = cast<RankedTensorType>(x.getType());
  ArrayRef<int64_t> shape = ty.getShape();
  int64_t n = shape[dim];
  // Split `dim` into [n/16, hi, lo, 2]: (t, a) in key order is (4, 2), in
  // physical order (2, 4). Swapping the two middle factors converts.
  SmallVector<int64_t> split = toPhysical ? SmallVector<int64_t>{4, 2}
                                          : SmallVector<int64_t>{2, 4};
  SmallVector<int64_t> expanded;
  for (int i = 0; i < (int)shape.size(); ++i) {
    if (i == dim) {
      expanded.append({n / kChunk, split[0], split[1], 2});
    } else {
      expanded.push_back(shape[i]);
    }
  }
  SmallVector<int32_t> order;
  for (int i = 0; i < (int)expanded.size(); ++i)
    order.push_back(i);
  std::swap(order[dim + 1], order[dim + 2]);

  Value r = ReshapeOp::create(b, loc, expanded, x);
  Value t = TransOp::create(b, loc, r, order);
  return ReshapeOp::create(b, loc, shape, t);
}

// Returns rhs with its N dimension in physical order, pushing the reorder into
// the pointers of the load that produces it so the loaded tile is already in
// that order.
Value permuteRhs(OpBuilder &b, Value rhs, int dim) {
  Operation *def = rhs.getDefiningOp();
  if (auto trans = dyn_cast_or_null<TransOp>(def)) {
    ArrayRef<int32_t> order = trans.getOrder();
    if (order.size() == 2 && order[0] == 1) {
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPoint(trans);
      Value src = permuteRhs(b, trans.getSrc(), order[dim]);
      return TransOp::create(b, trans.getLoc(), src, order);
    }
  }
  if (auto load = dyn_cast_or_null<LoadOp>(def)) {
    if (isa<RankedTensorType>(load.getPtr().getType())) {
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPoint(load);
      IRMapping mapping;
      for (Value operand : load->getOperands())
        mapping.map(operand, permuteDim(b, load.getLoc(), operand, dim,
                                        /*toPhysical=*/true));
      return b.clone(*load, mapping)->getResult(0);
    }
  }
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointAfterValue(rhs);
  return permuteDim(b, rhs.getLoc(), rhs, dim, /*toPhysical=*/true);
}

// The dot result is regrouped into fours along N: some reshape on the
// elementwise path from it has shape [M, N/4, ...] with the trailing
// dimensions holding the four elements of a group.
bool feedsGroupsOfFour(DotOp dot) {
  auto ty = cast<RankedTensorType>(dot.getType());
  int64_t m = ty.getShape()[0], n = ty.getShape()[1];
  SmallVector<Value> worklist = {dot.getResult()};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (Operation *user : v.getUsers()) {
      if (auto reshape = dyn_cast<ReshapeOp>(user)) {
        ArrayRef<int64_t> shape = reshape.getType().getShape();
        if (!reshape.getAllowReorder() && shape.size() >= 3 &&
            shape[0] == m && shape[1] == n / 4 &&
            ShapedType::getNumElements(shape.drop_front(2)) == 4)
          return true;
        continue;
      }
      if (user->hasTrait<OpTrait::Elementwise>() && user->getNumResults() == 1)
        worklist.push_back(user->getResult(0));
    }
  }
  return false;
}

bool feedsDotSparse(DotOp dot) {
  SetVector<Operation *> slice;
  getForwardSlice(dot.getResult(), &slice);
  return llvm::any_of(slice, [](Operation *op) { return isa<DotSparseOp>(op); });
}

bool isZeroLike(Value v) {
  return matchPattern(v, m_Zero()) || matchPattern(v, m_AnyZeroFloat());
}

// Packing 2:4 metadata usually reads four neighbours of a tensor x with
//   reshape(x) : [..., 2, 2] -> split -> split, split
// and combines them as n0 | n1 << 4 | n2 << 8 | n3 << 12. After the permutation
// above, those four neighbours sit in four lanes, and a split along a lane
// dimension becomes a layout conversion, which often goes through shared
// memory. The same value as a reduction over a [..., 4] view of x lowers to
// warp shuffles instead.
struct PackedLeaf {
  int index = -1; // position in the flattened trailing [2, 2]
  int64_t shift = 0;
};

// Collects the leaves of a tree of `kind` ops rooted at v.
void collectLeaves(Value v, OperationName kind, bool isRoot,
                   SmallVectorImpl<Value> &leaves) {
  Operation *def = v.getDefiningOp();
  if (def && def->getName() == kind && (isRoot || def->hasOneUse())) {
    collectLeaves(def->getOperand(0), kind, false, leaves);
    collectLeaves(def->getOperand(1), kind, false, leaves);
    return;
  }
  leaves.push_back(v);
}

// Matches leaf = shli(split(split(reshape)) result, splat c) or the bare split
// result, and records its position and shift. `reshape` is set on the first
// leaf and must agree on the others.
std::optional<PackedLeaf> matchLeaf(Value leaf, ReshapeOp &reshape) {
  PackedLeaf result;
  if (auto shl = leaf.getDefiningOp<arith::ShLIOp>()) {
    APInt c;
    if (!matchPattern(shl.getRhs(), m_ConstantInt(&c)))
      return std::nullopt;
    result.shift = c.getSExtValue();
    leaf = shl.getLhs();
  }
  auto inner = leaf.getDefiningOp<SplitOp>();
  if (!inner)
    return std::nullopt;
  auto outer = inner.getSrc().getDefiningOp<SplitOp>();
  if (!outer)
    return std::nullopt;
  auto r = outer.getSrc().getDefiningOp<ReshapeOp>();
  if (!r || (reshape && r != reshape))
    return std::nullopt;
  ArrayRef<int64_t> shape = r.getType().getShape();
  if (shape.size() < 3 || shape.take_back(2) != ArrayRef<int64_t>{2, 2})
    return std::nullopt;
  reshape = r;
  // The outer split takes the last dimension (b), the inner one the next (a);
  // the element sits at 2a + b of the trailing [2, 2].
  int b = cast<OpResult>(inner.getSrc()).getResultNumber();
  int a = cast<OpResult>(leaf).getResultNumber();
  result.index = 2 * a + b;
  return result;
}

void eraseIfDead(Operation *op) {
  if (!op || !op->use_empty() || !isPure(op))
    return;
  SmallVector<Operation *> operands;
  for (Value v : op->getOperands())
    operands.push_back(v.getDefiningOp());
  op->erase();
  for (Operation *def : operands)
    eraseIfDead(def);
}

// An upper bound on the (unsigned) values of an integer tensor built from
// constants, i1 extensions, selects and a few arithmetic ops, looking through
// the view ops the packing applies; nullopt if unknown.
std::optional<uint64_t> upperBound(Value v, int depth = 0) {
  if (depth > 16)
    return std::nullopt;
  APInt c;
  if (matchPattern(v, m_ConstantInt(&c)))
    return c.isNegative() ? std::nullopt
                          : std::optional<uint64_t>(c.getZExtValue());
  Operation *op = v.getDefiningOp();
  if (!op)
    return std::nullopt;
  auto get = [&](Value u) { return upperBound(u, depth + 1); };
  if (auto ext = dyn_cast<arith::ExtUIOp>(op)) {
    if (getElementTypeOrSelf(ext.getIn().getType()).isInteger(1))
      return 1;
    return get(ext.getIn());
  }
  if (isa<ReshapeOp, SplitOp, ExpandDimsOp, BroadcastOp, TransOp>(op))
    return get(op->getOperand(0));
  if (isa<arith::SelectOp>(op) || isa<JoinOp>(op)) {
    auto a = get(op->getOperand(op->getNumOperands() - 2));
    auto b = get(op->getOperand(op->getNumOperands() - 1));
    if (!a || !b)
      return std::nullopt;
    return std::max(*a, *b);
  }
  auto a = op->getNumOperands() == 2 ? get(op->getOperand(0)) : std::nullopt;
  auto b = op->getNumOperands() == 2 ? get(op->getOperand(1)) : std::nullopt;
  if (!a || !b || *a >= (1u << 16) || *b >= (1u << 16))
    return std::nullopt;
  if (isa<arith::AddIOp, arith::OrIOp>(op))
    return *a + *b;
  if (isa<arith::MulIOp>(op))
    return *a * *b;
  if (isa<arith::ShLIOp>(op) && *b < 16)
    return *a << *b;
  return std::nullopt;
}

// Rewrites the packing that produces `meta` (an or/add tree of four split
// leaves with shifts c0 + j * step) as a reduction. Returns true on a rewrite.
bool packWithReduction(OpBuilder &b, Value meta) {
  // tl.dot_sparse wants i16; the packing is usually done wider and truncated.
  unsigned usedBits =
      getElementTypeOrSelf(meta.getType()).getIntOrFloatBitWidth();
  while (auto trunc = meta.getDefiningOp<arith::TruncIOp>()) {
    usedBits =
        std::min(usedBits,
                 getElementTypeOrSelf(trunc.getType()).getIntOrFloatBitWidth());
    meta = trunc.getIn();
  }
  Operation *root = meta.getDefiningOp();
  if (!root || !isa<arith::OrIOp, arith::AddIOp>(root))
    return false;

  SmallVector<Value> leaves;
  collectLeaves(meta, root->getName(), /*isRoot=*/true, leaves);
  if (leaves.size() != 4)
    return false;
  ReshapeOp reshape;
  SmallVector<int64_t> shifts(4, -1);
  for (Value leaf : leaves) {
    std::optional<PackedLeaf> m = matchLeaf(leaf, reshape);
    if (!m || shifts[m->index] != -1)
      return false;
    shifts[m->index] = m->shift;
  }
  int64_t step = shifts[1] - shifts[0];
  for (int j = 2; j < 4; ++j)
    if (shifts[j] - shifts[j - 1] != step)
      return false;

  Location loc = root->getLoc();
  auto srcTy = reshape.getType();
  auto elemTy = srcTy.getElementType();
  SmallVector<int64_t> shape(srcTy.getShape().drop_back(2));
  shape.push_back(4);
  int rank = shape.size();

  OpBuilder::InsertionGuard g(b);
  b.setInsertionPoint(root);
  auto splat = [&](ArrayRef<int64_t> s, int64_t v) -> Value {
    auto ty = RankedTensorType::get(s, elemTy);
    return arith::ConstantOp::create(
        b, loc, DenseElementsAttr::get(ty, b.getIntegerAttr(elemTy, v)));
  };
  // scale * i along dimension `dim` of a tensor of shape `full`.
  auto rangeAlong = [&](ArrayRef<int64_t> full, int dim,
                        int64_t scale) -> Value {
    int64_t n = full[dim];
    Value r = MakeRangeOp::create(
        b, loc, RankedTensorType::get({n}, b.getI32Type()), 0, n);
    if (!elemTy.isInteger(32))
      r = arith::ExtSIOp::create(b, loc, RankedTensorType::get({n}, elemTy), r);
    auto rangeTy = cast<RankedTensorType>(r.getType());
    r = arith::MulIOp::create(
        b, loc, r,
        arith::ConstantOp::create(
            b, loc,
            DenseElementsAttr::get(rangeTy, b.getIntegerAttr(elemTy, scale))));
    for (int d = dim + 1; d < (int)full.size(); ++d)
      r = ExpandDimsOp::create(b, loc, r, d - dim);
    for (int d = 0; d < dim; ++d)
      r = ExpandDimsOp::create(b, loc, r, 0);
    return BroadcastOp::create(b, loc, RankedTensorType::get(full, elemTy), r);
  };
  auto reduceAxis = [&](Value v, int axis) -> Value {
    auto reduce = ReduceOp::create(b, loc, ValueRange{v}, axis);
    Block &block = reduce.getCombineOp().emplaceBlock();
    block.addArguments({elemTy, elemTy}, {loc, loc});
    OpBuilder::InsertionGuard bodyGuard(b);
    b.setInsertionPointToStart(&block);
    Value lhs = block.getArgument(0), rhs = block.getArgument(1);
    Value combined =
        isa<arith::OrIOp>(root)
            ? arith::OrIOp::create(b, loc, lhs, rhs).getResult()
            : arith::AddIOp::create(b, loc, lhs, rhs).getResult();
    ReduceReturnOp::create(b, loc, ValueRange{combined});
    return reduce.getResult()[0];
  };

  // The four leaves of one metadata word sit in four lanes, so the reduction
  // crosses lanes. When only 16 bits are used and the shifted leaves provably
  // stay within them (as tl.sparsify_2_4's 4-bit nibbles do), two neighbouring
  // words share an i32 first, in-thread, which halves the values that cross
  // lanes at no extra cost: one shift by 4j + 16h places leaf j of word
  // 2w + h. Only for metadata selected from loaded data (an operand pruned in
  // the kernel), where each thread packs many words: for the scores of a dot
  // (attention) a thread packs a few, and the pairing measured from 5% slower
  // to 4% faster depending on the head dimension.
  int64_t numWords = shape[rank - 2];
  bool fromDot = false;
  {
    BackwardSliceOptions opts;
    opts.omitBlockArguments = true;
    SetVector<Operation *> slice;
    (void)getBackwardSlice(reshape.getSrc(), &slice, opts);
    fromDot = llvm::any_of(
        slice, [](Operation *op) { return isa<DotOp, DotScaledOp>(op); });
  }
  int64_t maxShift = *llvm::max_element(shifts);
  std::optional<uint64_t> bound = upperBound(reshape.getSrc());
  if (isa<arith::OrIOp>(root) && elemTy.isInteger(32) && usedBits <= 16 &&
      numWords % 2 == 0 && !fromDot && *llvm::min_element(shifts) >= 0 &&
      bound && maxShift < 16 && (*bound << maxShift) < (1u << 16) &&
      !triton::tools::getBoolEnv("TRITON_ABLATE_SPARSE_META_PAIR")) {
    SmallVector<int64_t> paired(shape.begin(), shape.end() - 2);
    paired.append({numWords / 2, 2, 4});
    Value x = ReshapeOp::create(b, loc, paired, reshape.getResult());
    Value shift = arith::AddIOp::create(b, loc, rangeAlong(paired, rank, step),
                                        rangeAlong(paired, rank - 1, 16));
    if (shifts[0] != 0)
      shift = arith::AddIOp::create(b, loc, shift, splat(paired, shifts[0]));
    auto shl = arith::ShLIOp::create(b, loc, x, shift);
    // Marks nibble packing into word pairs: bits 4j + 16h, for a later
    // lowering that computes the shifted pairs directly.
    if (step == 4 && shifts[0] == 0)
      shl->setAttr("tt.sparse_meta_pairs", b.getUnitAttr());
    x = shl;
    // The pair dimension first: it is in-thread for any layout that keeps the
    // dot's K contiguous per thread, so only the second reduction shuffles.
    Value r = reduceAxis(reduceAxis(x, rank - 1), rank - 1);
    SmallVector<int64_t> half(shape.begin(), shape.end() - 2);
    half.push_back(numWords / 2);
    // Only the low 16 bits of each word are used, so lo needs no mask.
    Value hi = arith::ShRUIOp::create(b, loc, r, splat(half, 16));
    Value words = JoinOp::create(b, loc, r, hi);
    SmallVector<int64_t> out(shape.begin(), shape.end() - 1);
    words = ReshapeOp::create(b, loc, out, words);
    root->getResult(0).replaceAllUsesWith(words);
    eraseIfDead(root);
    return true;
  }

  Value x = ReshapeOp::create(b, loc, shape, reshape.getResult());
  if (step != 0 || shifts[0] != 0) {
    // shift[j] = shifts[0] + j * step, broadcast along the leading dims.
    Value shift = rangeAlong(shape, rank - 1, step);
    if (shifts[0] != 0)
      shift = arith::AddIOp::create(b, loc, shift, splat(shape, shifts[0]));
    x = arith::ShLIOp::create(b, loc, x, shift);
  }
  root->getResult(0).replaceAllUsesWith(reduceAxis(x, rank - 1));
  eraseIfDead(root);
  return true;
}

} // namespace

class SparseGroupPermutePass
    : public impl::TritonSparseGroupPermuteBase<SparseGroupPermutePass> {
public:
  void runOnOperation() override {
    SmallVector<DotOp> candidates;
    getOperation()->walk([&](DotOp dot) {
      auto ty = cast<RankedTensorType>(dot.getType());
      if (ty.getRank() != 2 || ty.getShape()[1] % kChunk != 0)
        return;
      if (feedsGroupsOfFour(dot) && feedsDotSparse(dot))
        candidates.push_back(dot);
    });

    for (DotOp dot : candidates) {
      LDBG("permuting N of " << dot);
      OpBuilder b(dot);
      Value rhs = permuteRhs(b, dot.getB(), /*dim=*/1);
      Value acc = dot.getC();
      if (!isZeroLike(acc)) {
        b.setInsertionPoint(dot);
        acc = permuteDim(b, dot.getLoc(), acc, /*dim=*/1, /*toPhysical=*/true);
      }
      b.setInsertionPoint(dot);
      auto newDot = cast<DotOp>(b.clone(*dot));
      newDot.getBMutable().assign(rhs);
      newDot.getCMutable().assign(acc);
      Value restored = permuteDim(b, dot.getLoc(), newDot.getResult(),
                                  /*dim=*/1, /*toPhysical=*/false);
      Operation *oldRhs = dot.getB().getDefiningOp();
      dot.getResult().replaceAllUsesWith(restored);
      dot.erase();
      // Drop the original rhs (trans and/or load) if nothing else reads it.
      while (oldRhs && isa<TransOp, LoadOp>(oldRhs) && oldRhs->use_empty()) {
        Operation *next = oldRhs->getOperand(0).getDefiningOp();
        oldRhs->erase();
        oldRhs = next;
      }
    }

    // The sparse A operand of mma.sp gives each lane the kept pair of one
    // group, so the four groups that share a metadata int16 always sit in
    // four lanes: in a permuted dot's scores, and equally when a loaded tile
    // is pruned in the kernel.
    if (triton::tools::getBoolEnv("TRITON_ABLATE_SPARSE_META_REDUCE"))
      return;
    getOperation()->walk([&](DotSparseOp dot) {
      OpBuilder b(dot);
      if (packWithReduction(b, dot.getAMeta()))
        LDBG("packed metadata with a reduction for " << dot);
    });
  }
};

} // namespace mlir::triton
