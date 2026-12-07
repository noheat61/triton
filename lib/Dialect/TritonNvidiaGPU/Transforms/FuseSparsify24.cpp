// Group-level selection for 2:4 pruning computed in the kernel.
//
// tl.sparsify_2_4 (or an equivalent hand-written selection) is written per
// element: the four elements x0..x3 of every group are split out of the tile,
// compared, and the two kept values and the index nibble are picked with
// selects. Lowered element by element, every f16 select becomes a SEL on one
// half plus PRMTs to unpack and repack the half2 registers, and that, not the
// sparse MMA, bounds a GEMM that prunes its operand in the kernel.
//
// Once layouts are fixed, a group whose four elements are four consecutive
// registers of a thread can instead be selected with half2 SIMD and bitwise
// selects: two groups are transposed into x0..x3 half2 pairs (PRMT), compared
// with HSET2/HMNMX2 into lane masks, selected with LOP3, and the kept pair of
// each group is packed back with one PRMT. This pass recognizes the selection
// by evaluating it on every ordering pattern of four values (so any
// formulation of the same function qualifies) and replaces it with that code.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "triton-nvidia-fuse-sparsify-2-4"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "]: " << X << "\n")

namespace ttg = mlir::triton::gpu;

namespace mlir {
namespace triton {
namespace nvidia_gpu {

#define GEN_PASS_DEF_TRITONNVIDIAGPUFUSESPARSIFY24PASS
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h.inc"

namespace {

// How the metadata leaves the asm.
enum class MetaOut {
  None,    // not needed
  Nibble,  // i8 slots: the nibble of each group in its slot 0
  Shifted, // i32 slots: slot 0 of the h = 0 group of each pair holds
           // (nib_h0 | nib_h1 << 16) << 4j, j = laneid % 4
};

// One asm over `pack` consecutive registers, i.e. pack / 4 groups, selected
// two at a time: `pairs` lists the group indices that share half2 registers
// (for MetaOut::Shifted, the h = 0 group first). Operands: the f16 outputs
// (pack / 2 registers; group g's kept pair in register 2g, register 2g + 1
// unused), the metadata outputs, then the f16 inputs (pack / 2 registers;
// group g's (x0, x1) in register 2g and (x2, x3) in 2g + 1). Ties go to the
// lower index, as in tl.sparsify_2_4.
//
// bf16: sm_8x has bf16x2 min/max but no bf16x2 compare, so a > b is the sign
// of b - a (fma.rn.bf16x2, exact in sign: subnormals are kept, and a != b
// never rounds to zero), replicated over its half by prmt. The keys are
// canonicalized first (-0 -> +0) so that equal keys give +0, not -0.
std::string selectionAsm(bool byMagnitude, bool bf16, int pack,
                         ArrayRef<std::pair<int, int>> pairs, MetaOut meta) {
  int numF = pack / 2;
  int numM = meta == MetaOut::None     ? 0
             : meta == MetaOut::Nibble ? pack / 4
                                       : pack;
  int in0 = numF + numM;
  auto reg = [](int i) { return "$" + std::to_string(i); };
  std::string code = "{\n.reg .b32 X0, X1, X2, X3, K0, K1, K2, K3, H01, H23, "
                     "MX01, MN01, MX23, MN23, B01, B23, W01, W23, V0, V1, N, "
                     "L, T, ONE, NEG1, ZERO;\n";
  if (bf16)
    code += "mov.b32 ONE, 0x3F803F80;\nmov.b32 NEG1, 0xBF80BF80;\n"
            "mov.b32 ZERO, 0;\n";
  if (meta == MetaOut::Shifted)
    code += "mov.u32 L, %laneid;\nand.b32 L, L, 3;\nshl.b32 L, L, 2;\n";
  for (auto [ga, gb] : pairs) {
    std::string a0 = reg(in0 + 2 * ga), a1 = reg(in0 + 2 * ga + 1);
    std::string b0 = reg(in0 + 2 * gb), b1 = reg(in0 + 2 * gb + 1);
    // x_i of both groups in one half2 register.
    code += "prmt.b32 X0, " + a0 + ", " + b0 + ", 0x5410;\n";
    code += "prmt.b32 X1, " + a0 + ", " + b0 + ", 0x7632;\n";
    code += "prmt.b32 X2, " + a1 + ", " + b1 + ", 0x5410;\n";
    code += "prmt.b32 X3, " + a1 + ", " + b1 + ", 0x7632;\n";
    for (int k = 0; k < 4; ++k) {
      std::string K = "K" + std::to_string(k), X = "X" + std::to_string(k);
      // abs.f16x2 rather than an and, so that ptxas can fold it into the
      // |x| operand modifiers of the compares and min/max below.
      if (bf16)
        code += byMagnitude
                    ? "and.b32 " + K + ", " + X + ", 0x7FFF7FFF;\n"
                    : "fma.rn.bf16x2 " + K + ", " + X + ", ONE, ZERO;\n";
      else
        code += byMagnitude ? "abs.f16x2 " + K + ", " + X + ";\n"
                            : "mov.b32 " + K + ", " + X + ";\n";
    }
    // gt(M, a, b): M = a > b ? 0xffff : 0 per half.
    auto gt = [&](const char *m, const char *a, const char *b) {
      if (!bf16)
        return std::string("set.gt.u32.f16x2 ") + m + ", " + a + ", " + b +
               ";\n";
      return std::string("fma.rn.bf16x2 T, ") + a + ", NEG1, " + b +
             ";\nprmt.b32 " + m + ", T, 0, 0xBB99;\n";
    };
    std::string F = bf16 ? "bf16x2" : "f16x2";
    // Lane masks: the pair winners, and whether one pair holds both of the
    // top two. m ? a : b is lop3(m, a, b, 0xCA).
    // B01 = MN01 >= MX23. For bf16 it is computed inverted (MX23 > MN01),
    // and its uses swap their select operands.
    code += gt("H01", "K1", "K0") + gt("H23", "K3", "K2") + "max." + F +
            " MX01, K0, K1;\nmin." + F + " MN01, K0, K1;\nmax." + F +
            " MX23, K2, K3;\nmin." + F + " MN23, K2, K3;\n" +
            (bf16 ? gt("B01", "MX23", "MN01")
                  : std::string("set.ge.u32.f16x2 B01, MN01, MX23;\n")) +
            gt("B23", "MN23", "MX01");
    auto selB01 = [&](const char *d, const char *t, const char *f) {
      return bf16 ? std::string("lop3.b32 ") + d + ", B01, " + f + ", " + t +
                        ", 0xCA;\n"
                  : std::string("lop3.b32 ") + d + ", B01, " + t + ", " + f +
                        ", 0xCA;\n";
    };
    code += "lop3.b32 W01, H01, X1, X0, 0xCA;\n"
            "lop3.b32 W23, H23, X3, X2, 0xCA;\n"
            "lop3.b32 V0, B23, X2, W01, 0xCA;\n" +
            selB01("V0", "X0", "V0") + "lop3.b32 V1, B23, X3, W23, 0xCA;\n" +
            selB01("V1", "X1", "V1");
    code += "prmt.b32 " + reg(2 * ga) + ", V0, V1, 0x5410;\n";
    code += "mov.b32 " + reg(2 * ga + 1) + ", " + reg(2 * ga) + ";\n";
    code += "prmt.b32 " + reg(2 * gb) + ", V0, V1, 0x7632;\n";
    code += "mov.b32 " + reg(2 * gb + 1) + ", " + reg(2 * gb) + ";\n";
    if (meta == MetaOut::None)
      continue;
    // Nibble i0 | i1 << 2: {0,1} -> 4, {2,3} -> 14, else 8 + h01 + 4 h23,
    // for both groups (one per half).
    code += "lop3.b32 N, H01, 0x00010001, 0x00080008, 0xEA;\n"
            "lop3.b32 N, H23, 0x00040004, N, 0xEA;\n"
            "lop3.b32 N, B23, 0x000E000E, N, 0xCA;\n" +
            selB01("N", "0x00040004", "N");
    if (meta == MetaOut::Nibble) {
      code += "mov.b32 " + reg(numF + ga) + ", N;\n";
      code += "shr.b32 " + reg(numF + gb) + ", N, 16;\n";
    } else {
      code += "shl.b32 " + reg(numF + 4 * ga) + ", N, L;\n";
      for (int s = 1; s < 4; ++s)
        code += "mov.b32 " + reg(numF + 4 * ga + s) + ", 0;\n";
      for (int s = 0; s < 4; ++s)
        code += "mov.b32 " + reg(numF + 4 * gb + s) + ", 0;\n";
    }
  }
  return code + "}";
}

std::string selectionConstraints(int pack, MetaOut meta) {
  int numOut = pack / 2 + (meta == MetaOut::None     ? 0
                           : meta == MetaOut::Nibble ? pack / 4
                                                     : pack);
  std::string c;
  for (int i = 0; i < numOut; ++i)
    c += "=r,";
  for (int i = 0; i < pack / 2; ++i)
    c += i ? ",r" : "r";
  return c;
}

// Scalar evaluation of the selection on test values. Integers and booleans
// are held exactly as doubles.
struct Interpreter {
  DenseMap<Value, double> env;

  std::optional<double> constant(Value v) {
    Attribute attr;
    if (!matchPattern(v, m_Constant(&attr)))
      return std::nullopt;
    if (auto splat = dyn_cast<SplatElementsAttr>(attr)) {
      Attribute e = splat.getSplatValue<Attribute>();
      if (auto f = dyn_cast<FloatAttr>(e))
        return f.getValueAsDouble();
      if (auto i = dyn_cast<IntegerAttr>(e))
        return i.getType().isInteger(1) ? (double)(i.getValue().getBoolValue())
                                        : (double)i.getValue().getSExtValue();
    }
    return std::nullopt;
  }

  std::optional<double> get(Value v) {
    auto it = env.find(v);
    if (it != env.end())
      return it->second;
    return constant(v);
  }

  static bool supported(Operation *op) {
    return isa<math::AbsFOp, arith::CmpFOp, arith::CmpIOp, arith::SelectOp,
               arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp,
               arith::MinNumFOp, arith::ExtUIOp, arith::ExtSIOp,
               arith::TruncIOp, arith::ExtFOp, arith::TruncFOp, arith::AddIOp,
               arith::SubIOp, arith::MulIOp, arith::OrIOp, arith::AndIOp,
               arith::XOrIOp, arith::ShLIOp>(op);
  }

  // Returns false on an op it cannot evaluate.
  bool eval(Operation *op) {
    SmallVector<double> a;
    for (Value v : op->getOperands()) {
      auto x = get(v);
      if (!x)
        return false;
      a.push_back(*x);
    }
    auto i = [&](int k) { return (int64_t)a[k]; };
    double r;
    if (isa<math::AbsFOp>(op))
      r = std::fabs(a[0]);
    else if (auto c = dyn_cast<arith::CmpFOp>(op)) {
      using P = arith::CmpFPredicate;
      switch (c.getPredicate()) {
      case P::OGT:
      case P::UGT:
        r = a[0] > a[1];
        break;
      case P::OGE:
      case P::UGE:
        r = a[0] >= a[1];
        break;
      case P::OLT:
      case P::ULT:
        r = a[0] < a[1];
        break;
      case P::OLE:
      case P::ULE:
        r = a[0] <= a[1];
        break;
      case P::OEQ:
      case P::UEQ:
        r = a[0] == a[1];
        break;
      case P::ONE:
      case P::UNE:
        r = a[0] != a[1];
        break;
      default:
        return false;
      }
    } else if (auto c = dyn_cast<arith::CmpIOp>(op)) {
      using P = arith::CmpIPredicate;
      switch (c.getPredicate()) {
      case P::eq:
        r = i(0) == i(1);
        break;
      case P::ne:
        r = i(0) != i(1);
        break;
      case P::sgt:
        r = i(0) > i(1);
        break;
      case P::sge:
        r = i(0) >= i(1);
        break;
      case P::slt:
        r = i(0) < i(1);
        break;
      case P::sle:
        r = i(0) <= i(1);
        break;
      default:
        return false;
      }
    } else if (isa<arith::SelectOp>(op))
      r = a[0] != 0 ? a[1] : a[2];
    else if (isa<arith::MaximumFOp, arith::MaxNumFOp>(op))
      r = std::max(a[0], a[1]);
    else if (isa<arith::MinimumFOp, arith::MinNumFOp>(op))
      r = std::min(a[0], a[1]);
    else if (auto e = dyn_cast<arith::ExtSIOp>(op))
      r = getElementTypeOrSelf(e.getIn().getType()).isInteger(1) && a[0] != 0
              ? -1
              : a[0];
    else if (isa<arith::ExtUIOp, arith::ExtFOp, arith::TruncFOp>(op))
      r = a[0];
    else if (auto t = dyn_cast<arith::TruncIOp>(op)) {
      unsigned w = getElementTypeOrSelf(t.getType()).getIntOrFloatBitWidth();
      if (w >= 63)
        return false;
      int64_t m = i(0) & ((int64_t(1) << w) - 1);
      r = w == 1 ? (double)(m != 0) : (double)m;
    } else if (isa<arith::AddIOp>(op))
      r = i(0) + i(1);
    else if (isa<arith::SubIOp>(op))
      r = i(0) - i(1);
    else if (isa<arith::MulIOp>(op))
      r = i(0) * i(1);
    else if (isa<arith::OrIOp>(op))
      r = i(0) | i(1);
    else if (isa<arith::AndIOp>(op))
      r = i(0) & i(1);
    else if (isa<arith::XOrIOp>(op))
      r = i(0) ^ i(1);
    else if (isa<arith::ShLIOp>(op)) {
      if (i(1) < 0 || i(1) > 31)
        return false;
      r = i(0) << i(1);
    } else
      return false;
    env[op->getResult(0)] = r;
    return true;
  }
};

struct Candidate {
  ReshapeOp reshape;
  SplitOp outer, even, odd;
  Value x[4];
  SmallVector<Operation *> ops; // the selection, in block order
  JoinOp join;                  // join(v0, v1)
  Value nib;                    // may be null
};

// Matches x -> reshape [..., K/4, 2, 2] -> split -> split / split, and the
// elementwise selection from x0..x3 to join(v0, v1) and an integer nib.
std::optional<Candidate> match(ReshapeOp reshape) {
  Candidate c;
  c.reshape = reshape;
  auto ty = reshape.getType();
  ArrayRef<int64_t> shape = ty.getShape();
  if (shape.size() < 3 || shape.take_back(2) != ArrayRef<int64_t>{2, 2} ||
      !(ty.getElementType().isF16() || ty.getElementType().isBF16()) ||
      !reshape->hasOneUse())
    return std::nullopt;
  c.outer = dyn_cast<SplitOp>(*reshape->user_begin());
  if (!c.outer || !c.outer.getOutLHS().hasOneUse() ||
      !c.outer.getOutRHS().hasOneUse())
    return std::nullopt;
  c.even = dyn_cast<SplitOp>(*c.outer.getOutLHS().user_begin());
  c.odd = dyn_cast<SplitOp>(*c.outer.getOutRHS().user_begin());
  if (!c.even || !c.odd)
    return std::nullopt;
  // Element 2a + b of a group is split out by the outer split (b) then the
  // inner one (a).
  c.x[0] = c.even.getOutLHS();
  c.x[2] = c.even.getOutRHS();
  c.x[1] = c.odd.getOutLHS();
  c.x[3] = c.odd.getOutRHS();

  Block *block = reshape->getBlock();
  llvm::SetVector<Value> values(std::begin(c.x), std::end(c.x));
  llvm::SetVector<Operation *> ops;
  SmallVector<Value> boundary;
  for (unsigned k = 0; k < values.size(); ++k) {
    Value v = values[k];
    bool external = false;
    for (Operation *user : v.getUsers()) {
      if (ops.contains(user))
        continue;
      if (user->getBlock() == block && Interpreter::supported(user) &&
          user->getNumResults() == 1) {
        ops.insert(user);
        values.insert(user->getResult(0));
      } else {
        external = true;
      }
    }
    if (external)
      boundary.push_back(v);
  }
  // Every operand of the selection is a group element, a value computed
  // from them, or a splat constant.
  Interpreter probe;
  for (Operation *op : ops)
    for (Value v : op->getOperands())
      if (!values.contains(v) && !probe.constant(v))
        return std::nullopt;

  for (Value v : boundary) {
    for (Operation *user : v.getUsers()) {
      if (ops.contains(user))
        continue;
      if (auto j = dyn_cast<JoinOp>(user)) {
        if (c.join && c.join != j)
          return std::nullopt;
        c.join = j;
      } else if (getElementTypeOrSelf(v.getType()).isInteger() &&
                 getElementTypeOrSelf(v.getType()).getIntOrFloatBitWidth() >=
                     8 &&
                 (!c.nib || c.nib == v)) {
        c.nib = v;
      } else {
        return std::nullopt;
      }
    }
  }
  if (!c.join)
    return std::nullopt;
  for (Value v : {c.join.getLhs(), c.join.getRhs()})
    if (!v.hasOneUse() || !values.contains(v) || llvm::is_contained(c.x, v))
      return std::nullopt;
  if (c.nib && llvm::is_contained(c.x, c.nib))
    return std::nullopt;

  c.ops = ops.takeVector();
  llvm::sort(c.ops,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  return c;
}

// Whether the selection keeps the top two of every four (by value or by
// magnitude, ties to the lower index) with v0, v1 the kept values in order
// and nib = i0 | i1 << 2. Checked on every tuple of {-4..4}^4, which covers
// every ordering pattern of four keys, ties and signs included.
bool selects2Of4(Candidate &c, bool byMagnitude) {
  for (int t = 0; t < 9 * 9 * 9 * 9; ++t) {
    double x[4];
    for (int k = 0, r = t; k < 4; ++k, r /= 9)
      x[k] = r % 9 - 4;
    Interpreter in;
    for (int k = 0; k < 4; ++k)
      in.env[c.x[k]] = x[k];
    for (Operation *op : c.ops)
      if (!in.eval(op))
        return false;
    int kept[2], n = 0;
    for (int k = 0; k < 4; ++k) {
      double kk = byMagnitude ? std::fabs(x[k]) : x[k];
      int beaten = 0;
      for (int o = 0; o < 4; ++o) {
        double ko = byMagnitude ? std::fabs(x[o]) : x[o];
        beaten += ko > kk || (ko == kk && o < k);
      }
      if (beaten < 2)
        kept[n++] = k;
    }
    auto v0 = in.get(c.join.getLhs()), v1 = in.get(c.join.getRhs());
    if (!v0 || !v1 || *v0 != x[kept[0]] || *v1 != x[kept[1]])
      return false;
    if (c.nib) {
      auto nib = in.get(c.nib);
      if (!nib || (int64_t)*nib != (kept[0] | (kept[1] << 2)))
        return false;
    }
  }
  return true;
}

// How the asm covers the tile: `pack` consecutive registers, selected in
// half2 pairs of groups.
struct Plan {
  int pack = 8;
  SmallVector<std::pair<int, int>> pairs = {{0, 1}};
};

// The four elements of a group must be registers 4i..4i+3 of a thread, in
// order, for the asm's packing to line up with them.
bool groupsAreConsecutiveRegisters(const LinearLayout &ll, int rank,
                                   MLIRContext *ctx) {
  auto kReg = StringAttr::get(ctx, "register");
  if (ll.getInDimSizeLog2(kReg) < 3)
    return false;
  for (int b = 0; b < 2; ++b) {
    ArrayRef<int32_t> basis = ll.getBasis(kReg, b);
    for (int d = 0; d < rank; ++d)
      if (basis[d] != (d == rank - 1 ? (1 << b) : 0))
        return false;
  }
  return true;
}

bool isUnitAlongLast(ArrayRef<int32_t> basis, int value) {
  for (int d = 0, rank = basis.size(); d < rank; ++d)
    if (basis[d] != (d == rank - 1 ? value : 0))
      return false;
  return true;
}

// For metadata computed in the asm: the four groups of a metadata word
// (j = 0..3, elements 4j..4j+3 of 16) must be lanes 4l..4l+3, so that
// j = laneid % 4, and the two words of a pair (h, element bit 4) must be in
// registers the asm sees together.
std::optional<Plan> shiftedMetaPlan(const LinearLayout &ll, MLIRContext *ctx) {
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  if (ll.getInDimSizeLog2(kLane) < 2 ||
      !isUnitAlongLast(ll.getBasis(kLane, 0), 4) ||
      !isUnitAlongLast(ll.getBasis(kLane, 1), 8))
    return std::nullopt;
  for (int i : {2, 3}) {
    if (ll.getInDimSizeLog2(kReg) <= i ||
        !isUnitAlongLast(ll.getBasis(kReg, i), 16))
      continue;
    Plan p;
    p.pack = 1 << (i + 1);
    p.pairs.clear();
    int bit = 1 << (i - 2);
    for (int g = 0; g < p.pack / 4; ++g)
      if (!(g & bit))
        p.pairs.push_back({g, g | bit});
    return p;
  }
  return std::nullopt;
}

bool isOrReduce(ReduceOp r) {
  if (r.getNumOperands() != 1)
    return false;
  Block &body = r.getCombineOp().front();
  return body.getOperations().size() == 2 && isa<arith::OrIOp>(body.front());
}

// The packing triton-sparse-group-permute builds from `nib` for word pairs:
// reshape to [..., K/32, 2 (h), 4 (j)], shift by 4j + 16h, or-reduce h,
// or-reduce j, giving word 2w | word 2w + 1 << 16.
struct PairedMeta {
  ReshapeOp reshape;
  arith::ShLIOp shl;
  ReduceOp overH, overJ;
};

std::optional<PairedMeta> matchPairedMeta(Value nib, RankedTensorType xTy) {
  PairedMeta m;
  if (!nib || !nib.hasOneUse())
    return std::nullopt;
  m.reshape = dyn_cast<ReshapeOp>(*nib.user_begin());
  if (!m.reshape || !m.reshape->hasOneUse())
    return std::nullopt;
  ArrayRef<int64_t> shape = m.reshape.getType().getShape();
  ArrayRef<int64_t> xShape = xTy.getShape();
  int rank = shape.size();
  if (rank != (int)xShape.size() + 2 ||
      shape.drop_back(3) != xShape.drop_back() ||
      shape.take_back(2) != ArrayRef<int64_t>{2, 4} ||
      shape[rank - 3] * 32 != xShape.back())
    return std::nullopt;
  m.shl = dyn_cast<arith::ShLIOp>(*m.reshape->user_begin());
  if (!m.shl || m.shl.getLhs() != m.reshape.getResult() ||
      !m.shl->hasAttr("tt.sparse_meta_pairs") || !m.shl->hasOneUse())
    return std::nullopt;
  m.overH = dyn_cast<ReduceOp>(*m.shl->user_begin());
  if (!m.overH || m.overH.getAxis() != (unsigned)rank - 2 ||
      !isOrReduce(m.overH) || !m.overH->hasOneUse())
    return std::nullopt;
  m.overJ = dyn_cast<ReduceOp>(*m.overH->user_begin());
  if (!m.overJ || m.overJ.getAxis() != (unsigned)rank - 2 ||
      !isOrReduce(m.overJ))
    return std::nullopt;
  return m;
}

void rewrite(Candidate &c, bool byMagnitude, const Plan &plan, MetaOut meta,
             std::optional<PairedMeta> paired) {
  OpBuilder b(c.odd);
  b.setInsertionPointAfter(c.odd->isBeforeInBlock(c.even) ? c.even : c.odd);
  Location loc = c.reshape.getLoc();
  Value x = c.reshape.getSrc();
  auto xTy = cast<RankedTensorType>(x.getType());
  SmallVector<Type> resultTypes = {xTy};
  if (meta == MetaOut::Nibble)
    resultTypes.push_back(xTy.clone(b.getIntegerType(8)));
  if (meta == MetaOut::Shifted)
    resultTypes.push_back(xTy.clone(b.getI32Type()));
  auto asmOp = ElementwiseInlineAsmOp::create(
      b, loc, resultTypes,
      selectionAsm(byMagnitude, xTy.getElementType().isBF16(), plan.pack,
                   plan.pairs, meta),
      selectionConstraints(plan.pack, meta), /*isPure=*/true, plan.pack,
      ValueRange{x});
  // Slot 2a + b of each group, split out the way x was.
  auto slot = [&](Value v, int a, int bb) -> Value {
    auto ety = getElementTypeOrSelf(v.getType());
    auto r = ReshapeOp::create(b, loc, c.reshape.getType().clone(ety), v,
                               c.reshape.getAllowReorder(),
                               c.reshape.getEfficientLayout());
    auto outer = SplitOp::create(b, loc, r.getResult());
    auto inner =
        SplitOp::create(b, loc, bb ? outer.getOutRHS() : outer.getOutLHS());
    return a ? inner.getOutRHS() : inner.getOutLHS();
  };
  Value v0 = slot(asmOp.getResult()[0], 0, 0);
  Value v1 = slot(asmOp.getResult()[0], 0, 1);
  c.join.getLhsMutable().assign(v0);
  c.join.getRhsMutable().assign(v1);
  if (meta == MetaOut::Nibble) {
    Value n = slot(asmOp.getResult()[1], 0, 0);
    if (n.getType() != c.nib.getType())
      n = arith::ExtUIOp::create(b, loc, c.nib.getType(), n);
    c.nib.replaceAllUsesWith(n);
  }
  if (meta == MetaOut::Shifted) {
    // Slot 0 of each h = 0 group: [..., K/32, 2 (h), 4 (j), 4 (slot)].
    Value m = asmOp.getResult()[1];
    auto mTy = cast<RankedTensorType>(m.getType());
    int rank = mTy.getRank();
    SmallVector<int64_t> shape(mTy.getShape().drop_back());
    shape.append({mTy.getShape().back() / 32, 2, 4, 2, 2});
    Value v = ReshapeOp::create(b, loc, shape, m, /*allowReorder=*/false);
    v = SplitOp::create(b, loc, v).getOutLHS();
    v = SplitOp::create(b, loc, v).getOutLHS();
    // [..., K/32, h, j] -> [..., K/32, j, h], keep h = 0.
    SmallVector<int32_t> order;
    for (int d = 0; d < rank; ++d)
      order.push_back(d);
    order.append({rank + 1, rank});
    v = TransOp::create(b, loc, v, order);
    v = SplitOp::create(b, loc, v).getOutLHS();
    auto reduce = ReduceOp::create(b, loc, ValueRange{v}, rank);
    {
      Block &block = reduce.getCombineOp().emplaceBlock();
      Type i32 = b.getI32Type();
      block.addArguments({i32, i32}, {loc, loc});
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToStart(&block);
      Value o = arith::OrIOp::create(b, loc, block.getArgument(0),
                                     block.getArgument(1));
      ReduceReturnOp::create(b, loc, ValueRange{o});
    }
    Value words = reduce.getResult()[0];
    Value old = paired->overJ.getResult()[0];
    if (words.getType() != old.getType())
      words = ttg::ConvertLayoutOp::create(b, loc, old.getType(), words);
    old.replaceAllUsesWith(words);
    paired->overJ->erase();
    paired->overH->erase();
    paired->shl->erase();
    paired->reshape->erase();
  }
  for (Operation *op : llvm::reverse(c.ops))
    if (op->use_empty())
      op->erase();
  for (Operation *op : {c.even.getOperation(), c.odd.getOperation()})
    if (op->use_empty())
      op->erase();
  if (c.outer->use_empty())
    c.outer->erase();
  if (c.reshape->use_empty())
    c.reshape->erase();
}

} // namespace

struct TritonNvidiaGPUFuseSparsify24Pass
    : public impl::TritonNvidiaGPUFuseSparsify24PassBase<
          TritonNvidiaGPUFuseSparsify24Pass> {
  using impl::TritonNvidiaGPUFuseSparsify24PassBase<
      TritonNvidiaGPUFuseSparsify24Pass>::TritonNvidiaGPUFuseSparsify24PassBase;

  void runOnOperation() override {
    if (triton::tools::getBoolEnv("TRITON_ABLATE_SPARSIFY_ASM"))
      return;
    // A rewrite erases other reshapes (the metadata packing), so take one
    // candidate at a time; tried reshapes are not revisited.
    DenseSet<Operation *> tried;
    while (true) {
      ReshapeOp r;
      getOperation().walk([&](ReshapeOp op) {
        if (!r && tried.insert(op).second)
          r = op;
      });
      if (!r)
        break;
      auto xTy = cast<RankedTensorType>(r.getSrc().getType());
      if (!xTy.getEncoding())
        continue;
      LinearLayout ll = ttg::toLinearLayout(xTy);
      if (!groupsAreConsecutiveRegisters(ll, xTy.getRank(), &getContext()))
        continue;
      std::optional<Candidate> c = match(r);
      if (!c)
        continue;
      std::optional<bool> byMagnitude;
      for (bool m : {false, true})
        if (selects2Of4(*c, m)) {
          byMagnitude = m;
          break;
        }
      if (!byMagnitude)
        continue;
      Plan plan;
      MetaOut meta = c->nib ? MetaOut::Nibble : MetaOut::None;
      std::optional<PairedMeta> paired = matchPairedMeta(c->nib, xTy);
      std::optional<Plan> shifted =
          paired &&
                  !triton::tools::getBoolEnv("TRITON_ABLATE_SPARSIFY_ASM_META")
              ? shiftedMetaPlan(ll, &getContext())
              : std::nullopt;
      if (shifted) {
        plan = *shifted;
        meta = MetaOut::Shifted;
      }
      LDBG("group-level 2:4 selection for " << r << " pack " << plan.pack
                                            << " meta " << (int)meta);
      rewrite(*c, *byMagnitude, plan, meta, paired);
    }
  }
};

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir
