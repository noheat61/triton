#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/MLIRTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/DecomposeScaledBlocked.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/StrUtil.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

namespace mlir {
namespace triton {
namespace gpu {

namespace {

static bool isUnsupportedMMAv5Int8Dot(int computeCapability, DotOp op) {
  if (nvidia_gpu::TargetFeatures(computeCapability).supportsI8Tcgen05MMA())
    return false;
  auto aElemTy = op.getA().getType().getElementType();
  auto bElemTy = op.getB().getType().getElementType();
  return aElemTy.isInteger(8) && bElemTy.isInteger(8);
}

// Get the highest version supported for the hardware and the dot.
static int getMMAVersionSafe(int computeCapability, DotOp op) {
  // List supported mma version in order of preference.
  SmallVector<int> versionsSupported;
  if (computeCapability < 75) {
    versionsSupported = {1};
  } else if (computeCapability < 90) {
    versionsSupported = {2};
  } else if (computeCapability < 100) {
    versionsSupported = {3, 2};
  } else if (computeCapability < 120) {
    // Exclude consumer Blackwell (sm120)
    if (isUnsupportedMMAv5Int8Dot(computeCapability, op)) {
      versionsSupported = {2};
    } else {
      versionsSupported = {5, 2};
    }
  } else if (computeCapability < 130) {
    versionsSupported = {2};
  } else {
    assert(false && "computeCapability not supported");
  }
  for (int baseVersion : versionsSupported) {
    if (supportMMA(op, baseVersion))
      return baseVersion;
    if (baseVersion == 3) {
      auto remark = op.emitRemark()
                    << "MMA version 3 acceleration not applied due to "
                       "unsupported shapes or data types.";
      remark.attachNote() << "Target compute capability (" << computeCapability
                          << ") supports MMA v3.";
    }

    if (baseVersion == 5) {
      auto remark = op.emitRemark()
                    << "MMA version 5 acceleration not applied due to "
                       "unsupported shapes or data types.";
      remark.attachNote() << "Target compute capability (" << computeCapability
                          << ") supports MMA v5.";
    }
  }
  return 0;
}

SmallVector<unsigned> warpsPerTileV2(DotOpInterface dotOp,
                                     const ArrayRef<int64_t> shape,
                                     int numWarps) {
  auto rank = shape.size();
  // Early exit for batched matmul
  if (rank == 3)
    return getMmaV2WarpsPerCTA(shape, numWarps);

  // A transpose breaks the chain, unless it keeps dim 0 in place: then it only
  // regroups the elements of each row (e.g. the scores of a key block for 2:4
  // selection), and rows still map to the next dot's M.
  bool keepTrans = !triton::tools::getBoolEnv("TRITON_ABLATE_CHAINED_DOT_TRANS");
  auto filter = [&dotOp, keepTrans](Operation *op) {
    if (op->getParentRegion() != dotOp->getParentRegion())
      return false;
    auto trans = dyn_cast<TransOp>(op);
    return !trans || (keepTrans && trans.getOrder().front() == 0);
  };
  auto slices = mlir::getSlice(dotOp, {filter}, {filter});
  bool hasChainedDot = false;
  for (Operation *op : slices) {
    if (isa<DotOp, DotScaledOp, DotSparseOp>(op) && (op != dotOp)) {
      auto resTy = cast<RankedTensorType>(op->getResult(0).getType());
      if (resTy.getRank() != rank) {
        continue;
      }
      if (auto mmaEncoding =
              dyn_cast<NvidiaMmaEncodingAttr>(resTy.getEncoding())) {
        return to_vector(mmaEncoding.getWarpsPerCTA());
      }
      hasChainedDot = true;
    }
  }
  // A sparse operand selected in the kernel from loaded data (dynamic 2:4 on
  // a loaded tile): every warp along N would repeat the selection for the
  // same rows, and the selection, not the MMA, bounds such a loop. Put the
  // warps along M when each still gets a 16-row tile.
  if (auto sparse = dyn_cast<DotSparseOp>(dotOp.getOperation());
      sparse && shape[0] >= 16 * numWarps &&
      !triton::tools::getBoolEnv("TRITON_ABLATE_PRUNED_A_WARPS_M")) {
    BackwardSliceOptions opts;
    opts.omitBlockArguments = true;
    opts.filter = [&](Operation *op) {
      return op->getParentRegion() == sparse->getParentRegion();
    };
    SetVector<Operation *> aSlice;
    (void)getBackwardSlice(sparse.getA(), &aSlice, opts);
    bool fromLoad = llvm::any_of(aSlice, [](Operation *op) {
      return isa<LoadOp, DescriptorLoadOp>(op);
    });
    bool selected = llvm::any_of(aSlice, [](Operation *op) {
      return isa<arith::SelectOp, arith::CmpFOp>(op);
    });
    bool fromDot = llvm::any_of(aSlice, [](Operation *op) {
      return isa<DotOp, DotScaledOp, DotSparseOp>(op);
    });
    if (fromLoad && selected && !fromDot)
      return {(unsigned)numWarps, 1};
  }

  if (hasChainedDot) {
    // Put the warps along M whenever every warp still gets a 16-row MMA tile:
    // the chain's row reductions (softmax) then stay inside a warp. Comparing M
    // with N instead sent a 64 x 128 P @ V (BLOCK_M = 64, head dim 128) to
    // [1, numWarps], and the scores dot with it through the chain.
    bool wide = !triton::tools::getBoolEnv("TRITON_ABLATE_CHAINED_DOT_WIDE");
    if ((wide && shape[0] >= 16 * numWarps) || shape[0] >= shape[1]) {
      return {(unsigned)numWarps, 1};
    } else {
      return {1, (unsigned)numWarps};
    }
  }

  return getMmaV2WarpsPerCTA(shape, numWarps);
}
SmallVector<unsigned, 2>
warpsPerTileV3(DotOpInterface dotOp, const ArrayRef<int64_t> shape,
               int numWarps, const SmallVector<unsigned, 3> &instrShape) {
  SetVector<Operation *> slices;
  mlir::getForwardSlice(dotOp.getD(), &slices);
  // Contains a chained dot. We prefer to assign warps to one axis
  // to facilitate use cases like flash attention, allowing reductions within
  // the same warp.
  if (llvm::find_if(slices, [](Operation *op) {
        return isa<mlir::triton::DotOpInterface>(op);
      }) != slices.end())
    return {(unsigned)numWarps, 1};

  // For MMAv3, the smallest indivisible unit of warp shape is (4, 1).
  SmallVector<unsigned, 2> ret = {4, 1};
  SmallVector<int64_t, 2> shapePerWarp = {16, instrShape[1]};
  do {
    if (ret[0] * ret[1] >= numWarps)
      break;
    if (shape[0] > shapePerWarp[0] * ret[0]) {
      ret[0] *= 2;
    } else {
      ret[1] *= 2;
    }
  } while (true);
  return ret;
}

// Returns a shared memory allocation that can be used by a dotMMA op for the
// given value.
static Value
getSharedMemoryMMAOperand(Value v, mlir::PatternRewriter &rewriter, int opIdx,
                          bool allowTranspose, bool isMMAv5Fp4Padded = false,
                          bool forceTranspose = false,
                          Operation *op = nullptr /*only for diagnostic*/) {
  OpBuilder::InsertionGuard g(rewriter);
  Value arg = v;
  while (auto cvtOp = arg.getDefiningOp<ConvertLayoutOp>())
    arg = cvtOp.getSrc();
  auto argType = cast<RankedTensorType>(arg.getType());
  assert(argType.getEncoding() && "unexpected tensor type");
  auto order = getOrderForMemory(argType);

  // If the MMA op doesn't support transpose pick the layout expected by the MMA
  // op.
  llvm::SmallVector<unsigned> newOrder = order;
  if (!allowTranspose) {
    if (opIdx == 1) {
      newOrder = {0, 1};
    } else {
      newOrder = {1, 0};
    }
    if (forceTranspose)
      std::swap(newOrder[0], newOrder[1]);
  }

  if (newOrder != order && op) {
    op->emitWarning("Warning: Forcing a different order [")
        << newOrder[0] << ", " << newOrder[1]
        << "] on SMEM than the register order for the operand " << opIdx
        << ". Registers will be transposed before SMEM store and the pipelined "
           "load for this operand will be disabled, so poor performance is "
           "expected. Recommendation: consider transposing the operand in "
           "global "
           "memory to remove the need to transpose the tensor in registers.";
  }

  Attribute SharedMemorySpace =
      SharedMemorySpaceAttr::get(argType.getContext());
  auto CGALayout = getCGALayout(argType.getEncoding());
  auto newLayout = NVMMASharedEncodingAttr::get(
      argType.getContext(), argType.getShape(), newOrder, CGALayout,
      argType.getElementType(), isMMAv5Fp4Padded);
  auto newType = MemDescType::get(argType.getShape(), argType.getElementType(),
                                  newLayout, SharedMemorySpace);
  rewriter.setInsertionPointAfterValue(arg);
  return LocalAllocOp::create(rewriter, arg.getLoc(), newType, arg);
}

static bool isTmemCopyCompatibleScale(RankedTensorType argType,
                                      bool usesTMAload) {
  assert(argType.getEncoding() && "unexpected tensor type");
  {
    auto shmemLayout = NVMMASharedEncodingAttr::get(
        argType.getContext(), /*swizzlingByteWidth=*/0,
        /*transposed=*/false,
        /*elementBitWidth=*/8,
        /*fp4Padded=*/false, getCGALayout(argType.getEncoding()));
    auto type = MemDescType::get(
        argType.getShape(), argType.getElementType(), shmemLayout,
        SharedMemorySpaceAttr::get(argType.getContext()));
    if (!isInnermostContiguous(type, 512)) {
      // TMEM copy expects metadata "chunks" in SMEM to be stored contiguously
      // in the innermost axes.
      return false;
    }
  }

  if (usesTMAload)
    return true;

  if (argType.getRank() != 2) {
    // TODO: Add support for higher rank when 5D coalesced load is fixed.
    return false;
  }

  auto innermostBits = argType.getDimSize(argType.getRank() - 1) * 8;
  return innermostBits % (32 * 128) == 0;
}

template <typename OpTy>
static OpTy getDefiningOpSkippingConvertLayout(Value value) {
  while (auto cvtOp = value.getDefiningOp<ConvertLayoutOp>())
    value = cvtOp.getSrc();
  return value.getDefiningOp<OpTy>();
}

static Value stripConvertLayout(Value value) {
  while (auto cvtOp = value.getDefiningOp<ConvertLayoutOp>())
    value = cvtOp.getSrc();
  return value;
}

static Value
tryCreateTmemCopyCompatibleScaleOperand(Value scale,
                                        mlir::PatternRewriter &rewriter) {
  OpBuilder::InsertionGuard g(rewriter);
  // The final reshape to conform to the logical shape requirement of
  // dot_scaled.
  auto reshape2D = getDefiningOpSkippingConvertLayout<ReshapeOp>(scale);
  if (!reshape2D)
    return Value();

  auto scaleType = dyn_cast<RankedTensorType>(reshape2D.getResult().getType());
  if (!scaleType || scaleType.getShape().size() != 2)
    return Value();

  auto scale2DShape = scaleType.getShape();
  auto blockMN = scale2DShape[0];
  auto numScales = scale2DShape[1];
  if (blockMN % 128 != 0 || numScales % 4 != 0)
    return Value();

  // Permute to expose the 32x4x4 interleaving used by scale blocks in TMEM.
  auto transOp =
      getDefiningOpSkippingConvertLayout<TransOp>(reshape2D.getSrc());
  if (!transOp || transOp.getOrder() != ArrayRef<int32_t>({0, 3, 2, 1, 4}))
    return Value();

  // A logical scale tensor has shape [block_mn, num_scales]. The tensor view
  // chain in a user kernel signals TMEMCopy compatibility by exposing the
  // underlying 128x4 scale block as
  //     --reshape
  //   [mn_copy_tiles, k_copy_tiles, 32, 4, 4]
  //     --trans {0, 3, 2, 1, 4}-->
  //   [mn_copy_tiles, 4, 32, k_copy_tiles, 4]
  //     --flatten-->
  //   [block_mn, num_scales]
  //
  // The block shape with which the scale tensor is loaded is flexible:
  // For example, [.., 2, 256], [.., 512], and [.., 32, 4, 4] are all acceptable
  // as long as a reshape exposes the same 32x4x4 blocks before the transpose.
  auto mnCopyTiles = blockMN / 128;
  auto kCopyTiles = numScales / 4;
  SmallVector<int64_t> tiledScaleShape = {mnCopyTiles, kCopyTiles, 32, 4, 4};

  Value tiledScale = stripConvertLayout(transOp.getSrc());
  auto reshapeTiled = tiledScale.getDefiningOp<ReshapeOp>();
  if (!reshapeTiled ||
      reshapeTiled.getType().getShape() != ArrayRef<int64_t>(tiledScaleShape))
    return Value();

  Value packedScale = stripConvertLayout(reshapeTiled.getSrc());
  auto packedScaleType = dyn_cast<RankedTensorType>(packedScale.getType());
  if (!packedScaleType)
    return Value();

  auto *loadOp = packedScale.getDefiningOp();
  if (!isa_and_nonnull<LoadOp, DescriptorLoadLikeOpInterface>(loadOp))
    return Value();

  bool usesTMAload = isa<DescriptorLoadLikeOpInterface>(loadOp);
  if (!isTmemCopyCompatibleScale(packedScaleType, usesTMAload))
    return Value();

  auto sharedMemory = SharedMemorySpaceAttr::get(scaleType.getContext());
  auto sinkLayout = getScaleSmemLayoutForTMEMCopy(
      scaleType.getContext(), scaleType.getShape(),
      getCGALayout(scaleType.getEncoding()));
  auto layout = SharedLinearEncodingAttr::get(scaleType.getContext(),
                                              std::move(sinkLayout),
                                              /*alignment=*/128);
  auto sinkType =
      MemDescType::get(scaleType.getShape(), scaleType.getElementType(), layout,
                       sharedMemory, /*mutableMemory=*/false);
  rewriter.setInsertionPointAfterValue(reshape2D.getResult());
  return LocalAllocOp::create(rewriter, reshape2D.getLoc(), sinkType,
                              reshape2D.getResult());
}

static Value createTmemScaleOperand(Value tensor, Attribute tmemEncoding,
                                    Attribute tensorMemorySpace, int numWarps,
                                    Location loc, PatternRewriter &rewriter) {
  auto tensorType = cast<RankedTensorType>(tensor.getType());
  auto tmemType =
      MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                       tmemEncoding, tensorMemorySpace,
                       /*mutableMemory=*/false);
  auto tmemLayout = nvidia_gpu::getDefaultLayoutForTmemLdSt(tmemType, numWarps);
  auto stagedType = tensorType.cloneWithEncoding(tmemLayout);
  Value converted = ConvertLayoutOp::create(rewriter, loc, stagedType, tensor);
  return triton::nvidia_gpu::TMEMAllocOp::create(rewriter, loc, tmemType,
                                                 /*token=*/Type(), converted);
}

SmallVector<unsigned, 3>
getWarpsPerTile(DotOpInterface dotOp, const ArrayRef<int64_t> shape,
                int version, int numWarps,
                const SmallVector<unsigned, 3> &instrShape) {
  switch (version) {
  case 2:
    return warpsPerTileV2(dotOp, shape, numWarps);
  case 3:
    return warpsPerTileV3(dotOp, shape, numWarps, instrShape);
  default:
    assert(false && "not supported version");
    return {0, 0};
  }
}

static bool bwdFilter(Operation *op) {
  return (op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)) ||
         isView(op) ||
         isa<Fp4ToFpOp, LoadOp, DescriptorLoadLikeOpInterface, BroadcastOp,
             ConvertLayoutOp>(op);
}

static bool joinPacksLastDim(JoinOp join) {
  auto type = cast<RankedTensorType>(join.getResult().getType());
  unsigned rank = type.getRank();
  if (rank < 2)
    return false;

  auto order = getOrder(type);
  // Check that the appended join axis and the previous last axis are the two
  // fastest-changing axes, so the join packs the last dimension contiguously.
  return order[0] == rank - 1 && order[1] == rank - 2;
}

static bool canWidenKWidthForJoin(int loadBitWidth,
                                  const SetVector<Operation *> &slice) {
  return llvm::any_of(slice, [loadBitWidth](Operation *op) {
    auto join = dyn_cast<JoinOp>(op);
    if (!join)
      return false;
    auto type = cast<RankedTensorType>(join.getResult().getType());
    return type.getElementTypeBitWidth() == loadBitWidth * 2 &&
           joinPacksLastDim(join);
  });
}

// Finds the bitwidth with which the value x is loaded
static int computeOrigBitWidth(Value x) {
  SetVector<Operation *> slice;
  mlir::BackwardSliceOptions opt;
  opt.omitBlockArguments = true;
  opt.filter = bwdFilter;
  (void)getBackwardSlice(x, &slice, opt);

  // TODO: This heuristic may be a bit too coarse and may need improving
  // If the chain contains a fp4 to fp16/bf16 conversion, then the original
  // bitwidth is 4.
  if (llvm::any_of(slice, [](Operation *op) { return isa<Fp4ToFpOp>(op); }))
    return 4;

  int origBitWidth = getElementTypeOrSelf(x).getIntOrFloatBitWidth();
  for (auto op : slice) {
    if (isa<LoadOp, DescriptorLoadLikeOpInterface>(op)) {
      if (auto tensorTy =
              dyn_cast<RankedTensorType>(op->getResultTypes().front())) {
        origBitWidth =
            std::min<int>(origBitWidth, tensorTy.getElementTypeBitWidth());
      }
    }
  }

  // If JoinOp occurred at least once, in backward layout propagation,
  // the kWidth will be split in half as we pass through the JoinOp.
  // Hence we divide origBitWidth by 2 here to compensate for that and
  // improve our load width.
  // This won't be optimal if there is a tree of multiple JoinOps, which
  // would require counting the max number of JoinOp's along any path.
  //
  // In the future we might want to do something like trying a large kWidth,
  // run layout backpropagation and see what's the contiguity that you
  // get at the loads that feed into it.
  //
  // This heuristic is intended for packed-K values of shape [..., K / 2]
  // joined into [..., K / 2, 2]. We also check that the bitwidth of the joined
  // value is twice the original bitwidth, meaning "one loaded storage element
  // contributes two logical K values after unpack/join".
  if (canWidenKWidthForJoin(origBitWidth, slice))
    origBitWidth /= 2;

  return origBitWidth;
}

namespace {

// Common MMA encoding creation
struct MMAEncodingResult {
  NvidiaMmaEncodingAttr mmaEnc;
  RankedTensorType newRetType;
  Value newAcc;
  int versionMajor;
  int versionMinor;
};

// Unified implementation for DotOpInterface
// `aElemTypeOverride`, when set, is the element type the instruction will
// actually take rather than the one still on the operands -- the sparse pattern
// widens fp8 to f16 for MMAv2 and has to pick the instruction shape for the
// widened type.
static MMAEncodingResult createMMAEncodingForDot(DotOpInterface dotOp,
                                                 PatternRewriter &rewriter,
                                                 int computeCapability,
                                                 int versionMajor,
                                                 bool isSparse = false,
                                                 Type aElemTypeOverride = {}) {
  auto oldRetType = cast<RankedTensorType>(dotOp.getD().getType());
  auto oldAType = cast<RankedTensorType>(dotOp.getA().getType());

  int numWarps = lookupNumWarps(dotOp);

  int versionMinor = computeCapability == 75 ? 1 : 0;
  // Only MMAv2 and MMAv3 rely on computing instrShape/warpsPerTile here.
  if (!(versionMajor == 2 || versionMajor == 3)) {
    return {nullptr, RankedTensorType(), Value(), versionMajor, versionMinor};
  }

  auto CGALayout = getCGALayout(oldRetType.getEncoding());
  auto retShapePerCTA = getShapePerCTA(oldRetType);
  Type aElemType =
      aElemTypeOverride ? aElemTypeOverride : oldAType.getElementType();
  auto instrShape = mmaVersionToInstrShape(versionMajor, retShapePerCTA,
                                           aElemType, numWarps, isSparse);
  auto warpsPerTile = getWarpsPerTile(dotOp, retShapePerCTA, versionMajor,
                                      numWarps, instrShape);

  auto mmaEnc = NvidiaMmaEncodingAttr::get(oldRetType.getContext(),
                                           versionMajor, versionMinor,
                                           warpsPerTile, CGALayout, instrShape);
  auto newRetType = oldRetType.cloneWithEncoding(mmaEnc);

  auto oldAcc = dotOp->getOperand(2);
  auto newAcc =
      ConvertLayoutOp::create(rewriter, oldAcc.getLoc(), newRetType, oldAcc);

  return {mmaEnc, newRetType, newAcc, versionMajor, versionMinor};
}

// Common operand conversion
static Value convertDotOperandForMMA(Value v, int opIdx, int bitwidth,
                                     RankedTensorType newRetType,
                                     PatternRewriter &rewriter) {
  auto minType = bitwidth > 0 ? rewriter.getIntegerType(bitwidth) : v.getType();
  auto vType = cast<RankedTensorType>(v.getType());
  auto newVEncoding = DotOperandEncodingAttr::get(
      v.getContext(), opIdx, newRetType.getEncoding(), minType);
  auto newVType = vType.cloneWithEncoding(newVEncoding);
  return ConvertLayoutOp::create(rewriter, v.getLoc(), newVType, v);
}

} // namespace

class BlockedToMMA : public mlir::OpRewritePattern<DotOp> {
  int computeCapability;
  mutable llvm::DenseMap<Operation *, unsigned> dotOpInstNs;

public:
  BlockedToMMA(mlir::MLIRContext *context, int computeCapability, int benefit)
      : OpRewritePattern<DotOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    if (computeCapability < 70)
      return failure();
    if (computeCapability < 80) {
      dotOp.emitRemark()
          << "Dot op using MMA for compute capability " << computeCapability
          << " has been deprecated. It falls back to the FMA path.";
      return failure();
    }
    // TODO: Check data-types and SM compatibility
    auto retType = dotOp.getType();
    if (!retType.getEncoding() ||
        mlir::isa<NvidiaMmaEncodingAttr>(retType.getEncoding()))
      return failure();

    Value a = dotOp.getA();
    Value b = dotOp.getB();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());
    auto oldRetType = cast<RankedTensorType>(dotOp.getType());

    // Enable F64 MMA only on targets with high performance F64 tensor cores.
    // Otherwise, fallback to F64 FMA for better performance.
    if ((oldAType.getElementType().isF64() ||
         oldBType.getElementType().isF64() ||
         oldRetType.getElementType().isF64()) &&
        !(computeCapability == 80 || computeCapability == 90 ||
          (computeCapability >= 100 && computeCapability < 120))) {
      return failure();
    }

    auto mmaVersion = getMMAVersionSafe(computeCapability, dotOp);
    auto mmaResult =
        createMMAEncodingForDot(dotOp, rewriter, computeCapability, mmaVersion);
    if (!(mmaResult.versionMajor >= 1 && mmaResult.versionMajor <= 3))
      return failure();

    Operation *newDot = nullptr;
    bool aFromLoad = comesFromLoadOrBlockArg(a);

    if (mmaResult.versionMajor == 3) {
      auto eltType = cast<RankedTensorType>(a.getType()).getElementType();
      bool allowTranspose = eltType.isF16() || eltType.isBF16();
      if (!aFromLoad) {
        int bitwidth = getElementTypeOrSelf(a).getIntOrFloatBitWidth();
        a = convertDotOperandForMMA(a, 0, bitwidth, mmaResult.newRetType,
                                    rewriter);
      } else {
        a = getSharedMemoryMMAOperand(a, rewriter, 0, allowTranspose,
                                      /*isMMAv5Fp4Padded=*/false,
                                      /*forceTranspose=*/false, dotOp);
      }
      b = getSharedMemoryMMAOperand(b, rewriter, 1, allowTranspose,
                                    /*isMMAv5Fp4Padded=*/false,
                                    /*forceTranspose=*/false, dotOp);

      newDot = triton::nvidia_gpu::WarpGroupDotOp::create(
          rewriter, dotOp.getLoc(), mmaResult.newRetType, a, b,
          mmaResult.newAcc, /*useC=*/nullptr, /*aMeta=*/nullptr,
          dotOp.getInputPrecision(), dotOp.getMaxNumImpreciseAcc(), false);
    } else {
      int minBitwidth =
          std::min(computeOrigBitWidth(a), computeOrigBitWidth(b));
      a = convertDotOperandForMMA(a, 0, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      b = convertDotOperandForMMA(b, 1, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      newDot = DotOp::create(rewriter, dotOp.getLoc(), mmaResult.newRetType, a,
                             b, mmaResult.newAcc, dotOp.getInputPrecision(),
                             dotOp.getMaxNumImpreciseAcc());
    }

    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot->getResult(0));
    return success();
  }
};

static Value promoteOperand(OpBuilder &builder, Location loc, Value operand,
                            Type promotedType) {
  Type tensorPromotedType = cast<RankedTensorType>(operand.getType())
                                .cloneWith(std::nullopt, promotedType);
  Type operandElType =
      cast<RankedTensorType>(operand.getType()).getElementType();
  if (type::isFloat8(operandElType)) {
    return FpToFpOp::create(builder, loc, tensorPromotedType, operand);
  }
  return arith::ExtFOp::create(builder, loc, tensorPromotedType, operand);
}

static bool mmav2SupportsFp8Operands(int computeCapability) {
  // promote operands for sm < 89 since fp8 mma is not natively supported
  // although PTX instructions for mma v2 w/ fp8 operands exist for sm90 and
  // sm100, they are emulated as fp16 upcasts + fp16 HMMA in SASS. sm120 has
  // hardware support for fp8 operands w/ mmav2.
  return computeCapability == 89 || computeCapability / 10 == 12;
}

// Layout of the groups of four of a dense [..., K] tensor in `enc`, i.e. of
// x_i in reshape(x) : [..., K/4, 2, 2] -> split -> split, or failure.
static FailureOr<LinearLayout> groupLayout(ArrayRef<int64_t> shape,
                                           Attribute enc) {
  auto *iface = cast<DialectInferLayoutInterface>(&enc.getDialect());
  SmallVector<int64_t> s4(shape.drop_back());
  s4.append({shape.back() / 4, 2, 2});
  SmallVector<int64_t> s3(s4.begin(), s4.end() - 1);
  SmallVector<int64_t> s2(s3.begin(), s3.end() - 1);
  Attribute e4, e3, e2;
  if (failed(iface->inferReshapeOpEncoding(shape, enc, s4, e4,
                                           /*allowReorder=*/false,
                                           std::nullopt)) ||
      failed(iface->inferSplitOpEncoding(e4, e3, s4, std::nullopt)) ||
      failed(iface->inferSplitOpEncoding(e3, e2, s3, std::nullopt)))
    return failure();
  return toLinearLayout(s2, e2);
}

// Dynamic 2:4 on a loaded operand: the sparse operand of a dot_sparse is
// selected in the kernel from one dense [..., K] load (e.g. tl.sparsify_2_4 of
// a loaded tile). The kept pair of group g sits in the lane that holds group g
// of the operand's mma layout, so the selection, and the metadata that
// records it, are best computed in a layout where that lane already holds all
// four elements of group g: the dot-operand layout with twice the operand's
// kWidth. Converting the load to that layout makes it the anchor the rest of
// the selection is laid out from; otherwise the selection is computed once in
// the load's coalesced layout for the metadata and again, rematerialized, in
// the operand's layout for the kept values, and the tile is read from shared
// memory twice, unswizzled. `aMma` is the operand already converted to its
// dot-operand layout.
static void anchorPrunedLoad(DotSparseOp dotOp, Value aMma,
                             PatternRewriter &b) {
  if (triton::tools::getBoolEnv("TRITON_ABLATE_SPARSE_LOAD_ANCHOR"))
    return;
  auto aTy = cast<RankedTensorType>(aMma.getType());
  auto aEnc = dyn_cast<DotOperandEncodingAttr>(aTy.getEncoding());
  if (!aEnc)
    return;
  SmallVector<int64_t> denseShape(aTy.getShape());
  denseShape.back() *= 2;

  // The one dense load the operand and its metadata are computed from.
  BackwardSliceOptions opts;
  opts.omitBlockArguments = true;
  opts.filter = [&](Operation *op) {
    return op->getParentRegion() == dotOp->getParentRegion();
  };
  SetVector<Operation *> slice;
  (void)getBackwardSlice(dotOp.getA(), &slice, opts);
  (void)getBackwardSlice(dotOp.getAMeta(), &slice, opts);
  LoadOp load;
  for (Operation *op : slice) {
    auto l = dyn_cast<LoadOp>(op);
    if (!l || !isa<RankedTensorType>(l.getType()))
      continue;
    if (load)
      return;
    load = l;
  }
  if (!load)
    return;
  auto xTy = cast<RankedTensorType>(load.getType());
  if (xTy.getShape() != ArrayRef<int64_t>(denseShape) ||
      xTy.getElementType() != aTy.getElementType())
    return;

  // The selection keeps group g's pair where the operand layout puts
  // elements 2g and 2g + 1; check that the wider dot-operand layout holds
  // group g in that same place.
  auto wideEnc =
      DotOperandEncodingAttr::get(dotOp.getContext(), aEnc.getOpIdx(),
                                  aEnc.getParent(), 2 * aEnc.getKWidth());
  auto *iface = cast<DialectInferLayoutInterface>(&aEnc.getDialect());
  SmallVector<int64_t> pairs(aTy.getShape().drop_back());
  pairs.append({aTy.getShape().back() / 2, 2});
  Attribute pairEnc, keptEnc;
  if (failed(iface->inferReshapeOpEncoding(aTy.getShape(), aEnc, pairs, pairEnc,
                                           /*allowReorder=*/false,
                                           std::nullopt)) ||
      failed(
          iface->inferSplitOpEncoding(pairEnc, keptEnc, pairs, std::nullopt)))
    return;
  SmallVector<int64_t> groups(pairs.begin(), pairs.end() - 1);
  FailureOr<LinearLayout> wideGroups = groupLayout(denseShape, wideEnc);
  if (failed(wideGroups) || *wideGroups != toLinearLayout(groups, keptEnc))
    return;
  // As a linear layout: the load's pointers and mask take it too, and a
  // dot-operand encoding is only meant for the values a dot reads.
  Attribute wideLin = LinearEncodingAttr::get(
      dotOp.getContext(), toLinearLayout(denseShape, wideEnc));

  // Re-derive the layouts of the selection from the converted load: clone
  // every op between the load and the operand or metadata with operands in
  // the new layouts and the result layouts that follow from them. Operands
  // from outside (constants, shift amounts) are converted in; values used
  // outside are converted back. All or nothing.
  Value x = load.getResult();
  DenseSet<Value> chain = {x};
  SmallVector<Operation *> ops;
  for (Operation *op : slice) {
    if (op == load.getOperation() ||
        llvm::none_of(op->getOperands(),
                      [&](Value v) { return chain.contains(v); }))
      continue;
    if (!isa<ReshapeOp, SplitOp, JoinOp, ReduceOp>(op) &&
        !(op->hasTrait<OpTrait::Elementwise>() && op->getNumResults() == 1))
      return;
    if (auto reshape = dyn_cast<ReshapeOp>(op);
        reshape && reshape.getAllowReorder())
      return;
    if (auto reduce = dyn_cast<ReduceOp>(op);
        reduce && reduce.getNumOperands() != 1)
      return;
    ops.push_back(op);
    for (Value r : op->getResults())
      chain.insert(r);
  }

  // The load itself takes the wide layout: a load is a layout anchor, so
  // RemoveLayoutConversions then lays the selection out from it rather than
  // pushing the load's coalesced layout back through a conversion.
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(load);
  SmallVector<Operation *> created;
  IRMapping loadMap;
  for (Value v : load->getOperands()) {
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!ty)
      continue;
    auto cvt = ConvertLayoutOp::create(b, v.getLoc(),
                                       ty.cloneWithEncoding(wideLin), v);
    created.push_back(cvt);
    loadMap.map(v, cvt);
  }
  Operation *wideLoad = b.clone(*load, loadMap);
  created.push_back(wideLoad);
  b.modifyOpInPlace(wideLoad, [&] {
    wideLoad->getResult(0).setType(xTy.cloneWithEncoding(wideLin));
  });
  IRMapping map;
  map.map(x, wideLoad->getResult(0));
  auto undo = [&]() {
    for (Operation *op : llvm::reverse(created))
      b.eraseOp(op);
  };
  auto convertTo = [&](Value v, Attribute enc) -> Value {
    auto ty = cast<RankedTensorType>(v.getType());
    if (ty.getEncoding() == enc)
      return v;
    auto cvt =
        ConvertLayoutOp::create(b, v.getLoc(), ty.cloneWithEncoding(enc), v);
    created.push_back(cvt);
    return cvt;
  };
  for (Operation *op : ops) {
    b.setInsertionPoint(op);
    // The layout of the first operand from the chain drives the op.
    Attribute enc;
    for (Value v : op->getOperands())
      if (chain.contains(v)) {
        enc = cast<RankedTensorType>(map.lookup(v).getType()).getEncoding();
        break;
      }
    IRMapping opMap;
    for (Value v : op->getOperands()) {
      if (!isa<RankedTensorType>(v.getType()))
        continue;
      opMap.map(v, chain.contains(v) ? convertTo(map.lookup(v), enc)
                                     : convertTo(v, enc));
    }
    auto srcTy = cast<RankedTensorType>(op->getOperand(0).getType());
    SmallVector<Attribute> resEnc;
    auto *iface = cast<DialectInferLayoutInterface>(&enc.getDialect());
    Attribute r;
    if (auto reshape = dyn_cast<ReshapeOp>(op)) {
      if (failed(iface->inferReshapeOpEncoding(
              srcTy.getShape(), enc, reshape.getType().getShape(), r,
              /*allowReorder=*/false, std::nullopt)))
        return undo();
      resEnc.push_back(r);
    } else if (isa<SplitOp>(op)) {
      if (failed(iface->inferSplitOpEncoding(enc, r, srcTy.getShape(),
                                             std::nullopt)))
        return undo();
      resEnc.append({r, r});
    } else if (isa<JoinOp>(op)) {
      if (failed(iface->inferDefaultJoinOpEncoding(enc, r, srcTy.getShape(),
                                                   std::nullopt)))
        return undo();
      resEnc.push_back(r);
    } else if (auto reduce = dyn_cast<ReduceOp>(op)) {
      resEnc.push_back(
          SliceEncodingAttr::get(op->getContext(), reduce.getAxis(),
                                 cast<DistributedEncodingTrait>(enc)));
    } else {
      resEnc.push_back(enc);
    }
    Operation *clone = b.clone(*op, opMap);
    created.push_back(clone);
    b.modifyOpInPlace(clone, [&] {
      for (auto [res, e] : llvm::zip(clone->getResults(), resEnc))
        res.setType(cast<RankedTensorType>(res.getType()).cloneWithEncoding(e));
    });
    for (auto [o, n] : llvm::zip(op->getResults(), clone->getResults()))
      map.map(o, n);
  }

  // Commit: uses outside the chain read the new values, converted back.
  for (Operation *op : ops) {
    for (Value res : op->getResults()) {
      Value repl = map.lookup(res);
      for (OpOperand &use : llvm::make_early_inc_range(res.getUses())) {
        if (llvm::is_contained(ops, use.getOwner()))
          continue;
        b.setInsertionPoint(use.getOwner());
        Value back =
            ConvertLayoutOp::create(b, res.getLoc(), res.getType(), repl);
        b.modifyOpInPlace(use.getOwner(), [&] { use.set(back); });
      }
    }
  }
  for (Operation *op : llvm::reverse(ops))
    if (op->use_empty())
      b.eraseOp(op);
  if (x.use_empty())
    b.eraseOp(load);
  else
    b.replaceAllUsesWith(x, ConvertLayoutOp::create(b, load.getLoc(), xTy,
                                                    wideLoad->getResult(0)));
}

// Whether SparseBlockedToMMAv5 will take this dot: whether the target has a
// tcgen05.mma.sp for these operands and whether this shape is one the metadata
// layout that pattern builds actually covers.
//
// Both sparse patterns key off this, and nothing else may ask the question
// independently. A dot that neither pattern claims is left as an unlowered
// tt.dot_sparse and fails to compile, so the "is it v5's?" test and the "does
// it need the MMAv2 fallback?" test have to be the same test.
static bool supportSparseTcgen05MMA(int computeCapability, DotSparseOp dotOp) {
  // tcgen05 exists on datacenter Blackwell only; consumer Blackwell has no
  // TMEM and takes the MMAv2 path in SparseBlockedToMMA.
  if (computeCapability < 100 || computeCapability >= 120)
    return false;
  if (lookupNumCTAs(dotOp) != 1)
    return false;
  auto aType = cast<RankedTensorType>(dotOp.getA().getType());
  // The 8-bit kinds (.kind::f8f6f4, .kind::i8) and the 16-bit one
  // (.kind::f16, which covers bf16 too). .kind::tf32 is 1:2 sparse rather than
  // 2:4 and is not something tt.dot_sparse expresses.
  unsigned aBitwidth = aType.getElementTypeBitWidth();
  if (aBitwidth != 8 && aBitwidth != 16)
    return false;
  // The int8 tcgen05 MMA exists on sm_100 only -- sm_103 and Thor's sm_110 do
  // not have it, which is why getMMAVersionSafe sends the dense int8 dot back
  // to MMAv2 there. Do the same rather than emitting an instruction the chip
  // cannot run.
  if (aType.getElementType().isInteger(8) &&
      !nvidia_gpu::TargetFeatures(computeCapability).supportsI8Tcgen05MMA())
    return false;
  auto retShapePerCTA = getShapePerCTA(cast<RankedTensorType>(dotOp.getType()));
  if (retShapePerCTA.size() != 2)
    return false;
  // Mirror the dense shape rules in supportMMA: tcgen05 takes M % 64 == 0 on 4
  // or 8 warps. M = 64 is Layout F, which uses only half the tensor-memory
  // datapath lanes, and blockM = 64 on the metadata encoding describes exactly
  // that -- the row 16 basis goes unused, which is the alignment-0 placement
  // the accumulator picks too, as the spec's alignment restriction requires.
  int numWarps = lookupNumWarps(dotOp);
  if (numWarps != 4 && numWarps != 8)
    return false;
  return retShapePerCTA[0] >= 64 && retShapePerCTA[0] % 64 == 0;
}

class SparseBlockedToMMA : public mlir::OpRewritePattern<DotSparseOp> {
  int computeCapability;

public:
  SparseBlockedToMMA(mlir::MLIRContext *context, int computeCapability,
                     int benefit)
      : OpRewritePattern<DotSparseOp>(context, benefit),
        computeCapability(computeCapability) {}

  // Highest sparse MMA version usable for this target and dot, or 0 to leave
  // the op alone. MMAv2 (mma.sp.sync) is what sm_80-sm_89 and consumer
  // Blackwell (sm_120+) have: neither has TMEM, so neither has tcgen05.mma.sp,
  // which is the same reason getMMAVersionSafe picks MMAv2 there for the dense
  // dot. Hopper prefers MMAv3 (wgmma.mma_async.sp) and falls back to MMAv2 for
  // shapes wgmma cannot express, mirroring getMMAVersionSafe's {3, 2} for the
  // dense dot -- there is no dense path to fall back to here, so a slower
  // instruction beats failing to lower. Datacenter Blackwell prefers
  // tcgen05.mma.sp and hands whatever that cannot express back to MMAv2, on the
  // same reasoning.
  static int getSparseMMAVersion(int computeCapability, DotSparseOp dotOp) {
    if (computeCapability >= 80 && computeCapability < 90)
      return 2;
    if (computeCapability >= 120 && computeCapability < 130)
      return 2;
    if (computeCapability >= 90 && computeCapability < 100) {
      if (supportSparseWGMMA(dotOp))
        return 3;
      auto remark = dotOp.emitRemark()
                    << "sparse MMA version 3 acceleration not applied due to "
                       "unsupported shapes or data types.";
      remark.attachNote() << "Target compute capability (" << computeCapability
                          << ") supports sparse MMA v3.";
      return 2;
    }
    // Datacenter Blackwell normally goes through SparseBlockedToMMAv5. An
    // 8-bit dot that pattern declines -- int8 on the parts without an int8
    // tcgen05 MMA (sm_103, Thor's sm_110), or any M below the 128 its metadata
    // layout assumes -- still has mma.sp::ordered_metadata, so take it rather
    // than leaving the op unlowered.
    //
    // For most of those shapes the dense dot is on MMAv2 as well, since
    // supportMMA(v5) wants M % 64 == 0 on 4 or 8 warps, so the fallback gives
    // up nothing. The exception is M = 64 on 4 or 8 warps, where the dense dot
    // does reach tcgen05 and this may lose to it; running slower still beats
    // failing to compile.
    //
    // An fp8 dot that gets widened to f16 for the MMAv2 instruction is asked
    // about *before* the widening, so it reaches this as 8-bit and is routed on
    // its own kind.
    if (computeCapability >= 100 && computeCapability < 120) {
      if (!supportSparseTcgen05MMA(computeCapability, dotOp))
        return 2;
    }
    return 0;
  }

  // Shape and warp constraints of wgmma.mma_async.sp, checked before committing
  // to MMAv3 so that an unsupported shape keeps the op intact rather than
  // producing an invalid WarpGroupDotOp.
  static bool supportSparseWGMMA(DotSparseOp dotOp) {
    auto retType = cast<RankedTensorType>(dotOp.getType());
    auto retShapePerCTA = getShapePerCTA(retType);
    if (retShapePerCTA.size() != 2)
      return false;
    // A warpgroup computes m64, and each of its four warps supplies the
    // metadata for 16 of those rows.
    if (retShapePerCTA[0] % 64 != 0 || retShapePerCTA[1] % 8 != 0)
      return false;
    if (lookupNumWarps(dotOp) % 4 != 0)
      return false;
    auto aTy = cast<RankedTensorType>(dotOp.getA().getType());
    unsigned bitwidth = aTy.getElementTypeBitWidth();
    if (bitwidth != 16 && bitwidth != 8)
      return false;
    // One instruction consumes instrK dense K values, i.e. instrK / 2 columns
    // of the packed lhs, so the packed K must cover a whole number of them.
    unsigned instrKDense = 512 / bitwidth;
    return aTy.getShape()[1] % (instrKDense / 2) == 0;
  }

  mlir::LogicalResult
  matchAndRewrite(triton::DotSparseOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    // Bail on an already-converted op before picking a version, so the "v3 not
    // applied" remark is emitted once rather than again on the op this pattern
    // just produced.
    auto retType = cast<RankedTensorType>(dotOp.getType());
    if (!retType.getEncoding() ||
        mlir::isa<NvidiaMmaEncodingAttr>(retType.getEncoding()))
      return failure();

    int versionMajor = getSparseMMAVersion(computeCapability, dotOp);
    if (versionMajor == 0)
      return failure();

    Value a = dotOp.getA();
    Value b = dotOp.getB();
    Value aMeta = dotOp.getAMeta();

    // Outside sm_89 and sm_12x, ptxas emulates MMAv2's fp8 instructions as an
    // fp16 upcast plus an fp16 HMMA in SASS (see mmav2SupportsFp8Operands): on
    // sm_110 that measures 4.7 TF/s where the f16 spelling of the same dot runs
    // at 41.9. decomposeMixedModeDotOp widens the dense dot for this reason but
    // runs after this pass, which is too late here -- everything below derives
    // from the operand bitwidth, and an 8-bit dot gets the m16n8k64 metadata
    // mapping, which a widened m16n8k32 instruction would misread. So widen
    // first and let the rest of the pattern see f16. f16 represents every e4m3
    // and e5m2 value exactly, so nothing is lost.
    //
    // MMAv2 only: wgmma.mma_async.sp and tcgen05.mma.sp take fp8 natively, and
    // widening for them would halve the instruction's K for nothing.
    Type aElemType = cast<RankedTensorType>(a.getType()).getElementType();
    if (versionMajor == 2 && !mmav2SupportsFp8Operands(computeCapability) &&
        llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElemType)) {
      aElemType = rewriter.getF16Type();
      a = promoteOperand(rewriter, dotOp.getLoc(), a, aElemType);
      b = promoteOperand(rewriter, dotOp.getLoc(), b, aElemType);
    }

    auto mmaResult =
        createMMAEncodingForDot(dotOp, rewriter, computeCapability,
                                versionMajor, /*isSparse=*/true, aElemType);
    if (!mmaResult.mmaEnc)
      return failure();

    // For sparse ops, use element type bitwidth directly.
    // computeOrigBitWidth halves bitwidth when JoinOp is in the backward
    // slice (to compensate for fp8-pair-packed-as-fp16 loads). But for
    // dot_sparse, users may use tl.join purely for interleaving sparse
    // values (e.g., in fused sparsify_24 + dot_sparse kernels), where
    // the halving is incorrect and produces wrong kWidth in the encoding.
    auto aEltBits =
        cast<RankedTensorType>(a.getType()).getElementTypeBitWidth();
    auto bEltBits =
        cast<RankedTensorType>(b.getType()).getElementTypeBitWidth();
    int minBitwidth = std::min<int>(aEltBits, bEltBits);

    if (versionMajor == 2) {
      a = convertDotOperandForMMA(a, 0, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      anchorPrunedLoad(dotOp, a, rewriter);
      aMeta = dotOp.getAMeta();
    }

    // Convert aMeta to the mma.sp / wgmma.mma_async.sp metadata layout. It
    // duplicates across the parent MMA's N-warps, which LinearEncodingAttr
    // expresses as broadcast bases, so no dedicated encoding attribute is
    // needed.
    {
      auto metaTy = cast<RankedTensorType>(aMeta.getType());
      MLIRContext *ctx = rewriter.getContext();
      auto ll = triton::gpu::getSparseMetadataLayout(
          ctx, metaTy.getShape(), mmaResult.mmaEnc.getWarpsPerCTA(),
          mmaResult.mmaEnc.getCGALayout(), static_cast<unsigned>(minBitwidth),
          /*rowMajorWarpOrder=*/!mmaResult.mmaEnc.isHopper());
      auto metaEncoding =
          triton::gpu::LinearEncodingAttr::get(ctx, std::move(ll));
      auto newMetaTy = metaTy.cloneWithEncoding(metaEncoding);
      aMeta = ConvertLayoutOp::create(rewriter, aMeta.getLoc(), newMetaTy,
                                      aMeta);
    }

    Operation *newDot = nullptr;
    if (versionMajor == 3) {
      // wgmma reads both multiplicands from shared memory. The sparse lhs stays
      // in shared memory even when it comes from registers: the register-lhs
      // form of wgmma.mma_async.sp exists, but the in-register pipelining that
      // motivates it (splitRSDot) would have to split the metadata operand
      // along K as well.
      auto eltType = cast<RankedTensorType>(a.getType()).getElementType();
      bool allowTranspose = eltType.isF16() || eltType.isBF16();
      a = getSharedMemoryMMAOperand(a, rewriter, 0, allowTranspose,
                                    /*isMMAv5Fp4Padded=*/false,
                                    /*forceTranspose=*/false, dotOp);
      b = getSharedMemoryMMAOperand(b, rewriter, 1, allowTranspose,
                                    /*isMMAv5Fp4Padded=*/false,
                                    /*forceTranspose=*/false, dotOp);
      // tt.dot_sparse carries no max_num_imprecise_acc (the op is shared with
      // the AMD backend, which has no such knob), so use what this backend
      // defaults to for a dense fp8 dot on sm_90: accumulate natively, i.e. a
      // bound no K can reach. Anything below 32 is rejected outright for an
      // fp8 operand with an f32 accumulator.
      newDot = triton::nvidia_gpu::WarpGroupDotOp::create(
          rewriter, dotOp.getLoc(), mmaResult.newRetType, a, b,
          mmaResult.newAcc, /*useC=*/nullptr, aMeta, InputPrecision::IEEE,
          /*maxNumImpreciseAcc=*/1 << 30, /*isAsync=*/false);
    } else {
      b = convertDotOperandForMMA(b, 1, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      newDot = DotSparseOp::create(rewriter, dotOp.getLoc(),
                                   mmaResult.newRetType, a, b,
                                   mmaResult.newAcc, aMeta);
    }
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot->getResult(0));
    return success();
  }
};

static bool canUseTwoCTAs(triton::DotOp dotOp) {
  RankedTensorType retType = dotOp.getType();
  auto retShapePerCTA = getShapePerCTA(retType);
  // TODO: we could support 2 CTAs matmul with numCTAs > 2.
  SmallVector<unsigned> splitNum = getCTASplitNum(retType.getEncoding());
  if (splitNum.size() != 2 || splitNum[0] != 2 || splitNum[1] != 1)
    return false;
  int m = retShapePerCTA[0];
  int n = retShapePerCTA[1];
  // minimum size supported by 2CTAs mmav5.
  if (m < 64 || n < 32)
    return false;
  Value b = dotOp.getB();
  // Skip convert layouts.
  while (auto cvtOp = b.getDefiningOp<ConvertLayoutOp>())
    b = cvtOp.getSrc();
  return llvm::isa_and_nonnull<triton::LoadOp, triton::DescriptorLoadOp,
                               triton::DescriptorGatherOp>(b.getDefiningOp());
}

static DistributedEncodingTrait
replaceCGALayout(DistributedEncodingTrait layout,
                 const triton::gpu::CGAEncodingAttr &newCGALayout) {
  if (auto blockedLayout = mlir::dyn_cast<BlockedEncodingAttr>(layout)) {
    return BlockedEncodingAttr::get(
        layout.getContext(), blockedLayout.getSizePerThread(),
        blockedLayout.getThreadsPerWarp(), blockedLayout.getWarpsPerCTA(),
        blockedLayout.getOrder(), newCGALayout);
  } else if (auto sliceLayout = mlir::dyn_cast<SliceEncodingAttr>(layout)) {
    return SliceEncodingAttr::get(
        layout.getContext(), sliceLayout.getDim(),
        replaceCGALayout(sliceLayout.getParent(), newCGALayout));
  } else {
    llvm::report_fatal_error("not implemented");
    return layout;
  }
}

static Value splitBOperand(Value b, mlir::PatternRewriter &rewriter) {
  OpBuilder::InsertionGuard g(rewriter);
  MLIRContext *ctx = b.getContext();
  while (auto cvtOp = b.getDefiningOp<ConvertLayoutOp>())
    b = cvtOp.getSrc();
  auto loadOp = b.getDefiningOp();
  assert((isa<triton::LoadOp, triton::DescriptorLoadLikeOpInterface>(loadOp)) &&
         "expected LoadOp");
  RankedTensorType bType = cast<RankedTensorType>(b.getType());
  auto currentLayout = cast<DistributedEncodingTrait>(bType.getEncoding());
  auto kBlock = StringAttr::get(ctx, "block");
  auto dims = standardOutDimNames(ctx, 2);
  auto newCGALayout =
      CGAEncodingAttr::get(ctx, LinearLayout({{kBlock, {{0, 1}}}}, dims));
  Attribute newLayout = replaceCGALayout(currentLayout, newCGALayout);
  rewriter.setInsertionPoint(loadOp);
  for (OpOperand &operand : loadOp->getOpOperands()) {
    auto tensorType = dyn_cast<RankedTensorType>(operand.get().getType());
    if (!tensorType)
      continue;
    Value newOperand = ConvertLayoutOp::create(
        rewriter, operand.get().getLoc(),
        tensorType.cloneWithEncoding(newLayout), operand.get());
    loadOp->setOperand(operand.getOperandNumber(), newOperand);
  }
  loadOp->getResult(0).setType(bType.cloneWithEncoding(newLayout));
  Value newB = loadOp->getResult(0);
  rewriter.setInsertionPointAfter(loadOp);
  auto cvt = ConvertLayoutOp::create(rewriter, b.getLoc(), bType, newB);
  rewriter.replaceAllUsesExcept(newB, cvt.getResult(), cvt);
  return newB;
}

class BlockedToMMAv5 : public mlir::OpRewritePattern<DotOp> {
  int computeCapability;

public:
  BlockedToMMAv5(mlir::MLIRContext *context, int computeCapability, int benefit)
      : OpRewritePattern<DotOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    RankedTensorType oldRetType = dotOp.getType();
    if (!oldRetType.getEncoding() ||
        mlir::isa<NvidiaMmaEncodingAttr>(oldRetType.getEncoding()))
      return failure();

    // get MMA encoding for the given number of warps
    auto retShapePerCTA = getShapePerCTA(oldRetType);
    int numWarps = lookupNumWarps(dotOp);
    auto CGALayout = getCGALayout(oldRetType.getEncoding());

    int versionMajor = getMMAVersionSafe(computeCapability, dotOp);
    if (versionMajor != 5)
      return failure();
    Location loc = dotOp.getLoc();
    // operands
    Value a = dotOp.getA();
    Value b = dotOp.getB();
    if (std::min(computeOrigBitWidth(a), computeOrigBitWidth(b)) >= 32 &&
        dotOp.getInputPrecision() != InputPrecision::TF32)
      return failure();
    auto oldAType = dotOp.getA().getType();
    // NYI: PTX 13+ requires all tcgen instructions in a kernel to have a
    // consistent CTA mode, disabling 2CTA mode for now. To re-enable,
    // change the line below to: bool useTwoCTAs = canUseTwoCTAs(dotOp);
    bool useTwoCTAs = false;
    if (useTwoCTAs) {
      b = splitBOperand(b, rewriter);
    }
    // TF32 transpose is only supported with 128 swizzle mode with 32B
    // atomicity. As we currently don't support this layout we disallow
    // transpose for TF32 inputs.
    bool allowTranspose = !dotOp.getA().getType().getElementType().isF32();
    a = getSharedMemoryMMAOperand(a, rewriter, 0, allowTranspose);
    b = getSharedMemoryMMAOperand(b, rewriter, 1, allowTranspose);
    MLIRContext *context = dotOp->getContext();
    auto instrShape = mmaVersionToInstrShape(
        versionMajor, retShapePerCTA, oldAType.getElementType(), numWarps);
    auto bitwidth = oldRetType.getElementType().getIntOrFloatBitWidth();
    unsigned colStride = 32 / bitwidth;
    Attribute accEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
        context, instrShape[0], instrShape[1], colStride, CGALayout,
        useTwoCTAs);
    Attribute tensorMemorySpace =
        triton::nvidia_gpu::TensorMemorySpaceAttr::get(context);
    MemDescType accMemDescType =
        MemDescType::get(oldRetType.getShape(), oldRetType.getElementType(),
                         accEncoding, tensorMemorySpace,
                         /*mutableMemory=*/true);
    auto newDistributedEncoding =
        nvidia_gpu::getDefaultLayoutForTmemLdSt(accMemDescType, numWarps);
    auto newAccType = oldRetType.cloneWithEncoding(newDistributedEncoding);
    Value cvtAcc =
        ConvertLayoutOp::create(rewriter, loc, newAccType, dotOp.getOperand(2));
    auto tokType = rewriter.getType<AsyncTokenType>();
    auto acc = triton::nvidia_gpu::TMEMAllocOp::create(
        rewriter, loc, accMemDescType, tokType, cvtAcc);
    auto vTrue = arith::ConstantIntOp::create(rewriter, dotOp.getLoc(), 1, 1);
    auto mma = triton::nvidia_gpu::TCGen5MMAOp::create(
        rewriter, loc, tokType, a, b, acc, acc.getToken(), /*useD=*/vTrue,
        /*pred=*/vTrue);
    mma.setTwoCtas(useTwoCTAs);

    auto ld = triton::nvidia_gpu::TMEMLoadOp::create(
        rewriter, loc, newAccType, tokType, acc, /*dep=*/mma.getToken());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, oldRetType, ld);
    return success();
  }
};

// Datacenter Blackwell lowers tt.dot_sparse to tcgen05.mma.sp, whose sparsity
// metadata lives in tensor memory rather than in registers.
//
// The metadata matrix layout is documented per MMA-kind. For the 8-bit kinds
// (.kind::f8f6f4 and .kind::i8) it is the identity: tensor-memory lane l holds
// the metadata of row l of A, and each 32-bit cell holds two adjacent i16
// metadata columns, i.e. 32 dense K values. That is exactly a packed
// TensorMemoryEncodingAttr (colStride 1) over the [M, K_dense/16] i16 metadata
// tensor.
//
// The 16-bit kind (.kind::f16, which covers bf16) puts rows m and m + 8 in one
// 32-bit cell instead, and lets row bit 3 pick the metadata column. That is the
// 8-bit layout with row bit 3 and column bit 0 exchanged, which the
// sparseMetaRowPaired flag on the same encoding selects -- so neither kind
// needs a new encoding attribute or a new store path. It also only fills half
// of the 64-bit granule the instruction addresses, so consecutive instructions
// share a granule and the descriptor's sparsity selector picks the half; that
// part is in MMAv5.cpp.
//
// M = 64 is Layout F, which drives only half the tensor-memory datapath lanes.
// blockM = 64 on the encoding already describes that, but the spec then
// requires A, D and the metadata to sit in the same half -- enforced in
// TensorMemoryAllocation.cpp by joining the metadata allocation to the
// accumulator's row group.
class SparseBlockedToMMAv5 : public mlir::OpRewritePattern<DotSparseOp> {
  int computeCapability;

public:
  SparseBlockedToMMAv5(mlir::MLIRContext *context, int computeCapability,
                       int benefit)
      : OpRewritePattern<DotSparseOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotSparseOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    RankedTensorType oldRetType = dotOp.getType();
    if (!oldRetType.getEncoding() ||
        mlir::isa<NvidiaMmaEncodingAttr>(oldRetType.getEncoding()))
      return failure();

    // Target and shape constraints both live here, so that whatever this
    // declines SparseBlockedToMMA is guaranteed to pick up on MMAv2.
    if (!supportSparseTcgen05MMA(computeCapability, dotOp))
      return failure();

    auto aType = cast<RankedTensorType>(dotOp.getA().getType());
    auto retShapePerCTA = getShapePerCTA(oldRetType);

    int numWarps = lookupNumWarps(dotOp);
    Location loc = dotOp.getLoc();
    MLIRContext *context = dotOp->getContext();
    auto CGALayout = getCGALayout(oldRetType.getEncoding());

    // Both multiplicands go to shared memory, as for the dense MMAv5 dot.
    Value a = getSharedMemoryMMAOperand(dotOp.getA(), rewriter, 0,
                                        /*allowTranspose=*/true);
    Value b = getSharedMemoryMMAOperand(dotOp.getB(), rewriter, 1,
                                        /*allowTranspose=*/true);

    auto instrShape =
        mmaVersionToInstrShape(/*version=*/5, retShapePerCTA,
                               aType.getElementType(), numWarps);
    auto accBitwidth = oldRetType.getElementType().getIntOrFloatBitWidth();
    Attribute tensorMemorySpace =
        triton::nvidia_gpu::TensorMemorySpaceAttr::get(context);

    // Accumulator in tensor memory, as for the dense dot.
    Attribute accEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
        context, instrShape[0], instrShape[1], 32 / accBitwidth, CGALayout);
    MemDescType accMemDescType =
        MemDescType::get(oldRetType.getShape(), oldRetType.getElementType(),
                         accEncoding, tensorMemorySpace,
                         /*mutableMemory=*/true);
    auto accDistEncoding =
        nvidia_gpu::getDefaultLayoutForTmemLdSt(accMemDescType, numWarps);
    auto newAccType = oldRetType.cloneWithEncoding(accDistEncoding);
    Value cvtAcc =
        ConvertLayoutOp::create(rewriter, loc, newAccType, dotOp.getC());
    auto tokType = rewriter.getType<AsyncTokenType>();
    auto acc = triton::nvidia_gpu::TMEMAllocOp::create(
        rewriter, loc, accMemDescType, tokType, cvtAcc);

    // Metadata in tensor memory, two i16 per 32-bit cell. Which two depends on
    // the kind: the 8-bit kinds take adjacent columns of one row, and
    // .kind::f16 takes rows m and m + 8 of one column, which is what
    // sparseMetaRowPaired selects.
    auto metaType = cast<RankedTensorType>(dotOp.getAMeta().getType());
    bool rowPairedMeta = aType.getElementTypeBitWidth() == 16;
    // blockM follows the instruction, so M = 64 gets the half-datapath
    // placement (Layout F) that the accumulator above is already using.
    Attribute metaEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
        context, /*blockM=*/instrShape[0], /*blockN=*/metaType.getShape()[1],
        /*colStride=*/1, CGALayout, /*twoCTAs=*/false, /*fp4Padded=*/false,
        /*sparseMetaRowPaired=*/rowPairedMeta);
    MemDescType metaMemDescType = MemDescType::get(
        metaType.getShape(), metaType.getElementType(), metaEncoding,
        tensorMemorySpace, /*mutableMemory=*/false);
    auto metaDistEncoding =
        nvidia_gpu::getDefaultLayoutForTmemLdSt(metaMemDescType, numWarps);
    Value cvtMeta = ConvertLayoutOp::create(
        rewriter, loc, metaType.cloneWithEncoding(metaDistEncoding),
        dotOp.getAMeta());
    auto meta = triton::nvidia_gpu::TMEMAllocOp::create(
        rewriter, loc, metaMemDescType, /*token=*/Type(), cvtMeta);

    auto vTrue = arith::ConstantIntOp::create(rewriter, loc, 1, 1);
    auto mma = triton::nvidia_gpu::TCGen5MMAOp::create(
        rewriter, loc, tokType, a, b, acc, acc.getToken(), /*useD=*/vTrue,
        /*pred=*/vTrue, /*twoCtas=*/false, /*multicast=*/false,
        /*barriers=*/ValueRange{}, /*barrierPreds=*/ValueRange{},
        /*isAsync=*/false, /*isUnsigned=*/false, meta.getResult());

    auto ld = triton::nvidia_gpu::TMEMLoadOp::create(
        rewriter, loc, newAccType, tokType, acc, /*dep=*/mma.getToken());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, oldRetType, ld);
    return success();
  }
};

class ScaledBlockedToMMA : public mlir::OpRewritePattern<triton::DotScaledOp> {
  int computeCapability;

public:
  ScaledBlockedToMMA(mlir::MLIRContext *context, int computeCapability,
                     int benefit)
      : mlir::OpRewritePattern<triton::DotScaledOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotScaledOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    if (computeCapability / 10 != 12)
      return failure();

    auto numCTAs = lookupNumCTAs(rewriter);
    if (numCTAs != 1) {
      return failure();
    }
    // Skip if any scale is missing. This pattern requires both scales.
    if (!dotOp.getAScale() || !dotOp.getBScale())
      return failure();

    auto aScaleType = dotOp.getAScale().getType();
    auto bScaleType = dotOp.getBScale().getType();

    if (mlir::isa<LinearEncodingAttr>(aScaleType.getEncoding()) ||
        mlir::isa<LinearEncodingAttr>(bScaleType.getEncoding())) {
      return failure();
    }
    auto aElemType = dotOp.getAElemType();
    auto bElemType = dotOp.getBElemType();
    auto isFP8 = [&](ScaleDotElemType elemType) -> bool {
      return elemType == ScaleDotElemType::E4M3 ||
             elemType == ScaleDotElemType::E5M2;
    };
    auto isFP4 = [&](ScaleDotElemType elemType) -> bool {
      return elemType == ScaleDotElemType::E2M1;
    };

    // TODO: Enable mixed-precision mxfp for sm120
    if (!((isFP8(aElemType) && isFP8(bElemType)) ||
          (isFP4(aElemType) && isFP4(bElemType)))) {
      return rewriter.notifyMatchFailure(
          dotOp, "only FP8xFP8 and FP4xFP4 are supported on sm120");
    }

    auto scaleElemType = dotOp.getAScale().getType().getElementType();
    if (scaleElemType != dotOp.getBScale().getType().getElementType()) {
      return failure();
    }

    // Common MMA encoding creation
    auto mmaResult =
        createMMAEncodingForDot(dotOp, rewriter, computeCapability, 2);

    // Operand processing
    Value a = dotOp.getA();
    Value b = dotOp.getB();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());

    Operation *newDot = nullptr;

    // ScaledBlockedToMMA logic
    int bitwidthA = oldAType.getElementType().getIntOrFloatBitWidth();
    int bitwidthB = oldBType.getElementType().getIntOrFloatBitWidth();
    int minBitwidth = std::min(bitwidthA, bitwidthB);

    Value newA = convertDotOperandForMMA(a, 0, minBitwidth,
                                         mmaResult.newRetType, rewriter);
    Value newB = convertDotOperandForMMA(b, 1, minBitwidth,
                                         mmaResult.newRetType, rewriter);
    const auto mmaWarps = mmaResult.mmaEnc.getWarpsPerCTA(); // [wM, wN]
    // Convert scales to Linear layout
    auto convertScale = [&](Value scale, int opIdx) -> Value {
      auto ty = cast<RankedTensorType>(scale.getType());
      SmallVector<int64_t> shape = llvm::to_vector(ty.getShape());
      MLIRContext *ctx = ty.getContext();
      auto blocked = cast<triton::gpu::BlockedEncodingAttr>(ty.getEncoding());

      auto ll = triton::gpu::getSM120DotScaledScaleLayout(
          ctx, shape, opIdx, mmaWarps, blocked.getCGALayout());
      auto newEnc = triton::gpu::LinearEncodingAttr::get(ctx, std::move(ll));
      auto newTy = RankedTensorType::get(shape, ty.getElementType(), newEnc);
      return ConvertLayoutOp::create(rewriter, scale.getLoc(), newTy, scale);
    };
    Value aScale = convertScale(dotOp.getAScale(), /*opIdx=*/0);
    Value bScale = convertScale(dotOp.getBScale(), /*opIdx=*/1);

    newDot = triton::DotScaledOp::create(
        rewriter, dotOp.getLoc(), mmaResult.newRetType, newA, newB,
        mmaResult.newAcc, aScale, bScale, dotOp.getAElemType(),
        dotOp.getBElemType(), dotOp.getFastMath(), dotOp.getLhsKPack(),
        dotOp.getRhsKPack());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot->getResult(0));
    return success();
  }
};

class ScaledBlockedToMMAv5
    : public mlir::OpRewritePattern<triton::DotScaledOp> {
  int computeCapability;

public:
  ScaledBlockedToMMAv5(mlir::MLIRContext *context, int computeCapability,
                       int benefit)
      : mlir::OpRewritePattern<triton::DotScaledOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotScaledOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    RankedTensorType oldRetType = dotOp.getType();
    if (!oldRetType.getEncoding() ||
        mlir::isa<NvidiaMmaEncodingAttr>(oldRetType.getEncoding()))
      return failure();

    if (dotOp.getAScale() == nullptr || dotOp.getBScale() == nullptr) {
      return failure();
    }

    // get MMA encoding for the given number of warps
    auto retShapePerCTA = getShapePerCTA(oldRetType);
    int numWarps = lookupNumWarps(dotOp);
    auto CGALayout = getCGALayout(oldRetType.getEncoding());
    if (computeCapability < 100 || computeCapability >= 120)
      return failure();
    if (numWarps != 4 && numWarps != 8)
      return failure();
    if (retShapePerCTA[0] < 128 || retShapePerCTA[1] < 16)
      return failure();
    Location loc = dotOp.getLoc();
    // operands
    Value a = dotOp.getA();
    Value b = dotOp.getB();

    bool IsAMixedPrecFp4 = false;
    bool IsBMixedPrecFp4 = false;
    bool isAFP4 = dotOp.getAElemType() == ScaleDotElemType::E2M1;
    bool isBFP4 = dotOp.getBElemType() == ScaleDotElemType::E2M1;

    if (dotOp.getAElemType() != dotOp.getBElemType()) {
      if (isAFP4)
        IsAMixedPrecFp4 = true;
      else if (isBFP4)
        IsBMixedPrecFp4 = true;
    }

    bool isFp4MMA = isAFP4 && isBFP4;
    bool requiresFp4Padding =
        nvidia_gpu::TargetFeatures(computeCapability).requiresFp4Padding();

    // On Blackwell, if we use mixed-precision MMA we need to pad the fp4
    // operand
    // https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-packing-formats-mxf8f6f4-smem
    // On Rubin, the fp4 operand must be packed in SMEM if MMA_K = 64 is used.
    // However, MMA_K = 64 with MN-major fp4 is not supported. In this case,
    // the fp4 operand must be padded and MMA_K = 32 must be used.
    // MMA_K = 64 is also not supported when BLOCK_M = 64.
    auto blockK = dotOp.getA().getType().getShape().back() * (isAFP4 ? 2 : 1);
    auto blockM = dotOp.getA().getType().getShape()[0];
    bool isMMAv5Fp4PaddedLhs =
        (isFp4MMA && !dotOp.getLhsKPack()) || // fp4  x fp4 with M-major A
        (IsAMixedPrecFp4 && (requiresFp4Padding || blockM == 64 ||
                             blockK == 32 || !dotOp.getLhsKPack()));
    bool isMMAv5Fp4PaddedRhs =
        (isFp4MMA && !dotOp.getRhsKPack()) || // fp4  x fp4 with N-major B
        (IsBMixedPrecFp4 &&
         (requiresFp4Padding || blockK == 32 || !dotOp.getRhsKPack()));

    // For mixed-precision fp4 operands, set allowTranspose = false, to force
    // the packed axis, K, to be contiguous in SMEM
    a = getSharedMemoryMMAOperand(a, rewriter, 0,
                                  /*allowTranspose=*/!isAFP4,
                                  /*isMMAv5Fp4Padded=*/isMMAv5Fp4PaddedLhs,
                                  /*forceTranspose=*/!dotOp.getLhsKPack(),
                                  dotOp);
    b = getSharedMemoryMMAOperand(b, rewriter, 1,
                                  /*allowTranspose=*/!isBFP4,
                                  /*isMMAv5Fp4Padded=*/isMMAv5Fp4PaddedRhs,
                                  /*forceTranspose=*/!dotOp.getRhsKPack(),
                                  dotOp);

    MLIRContext *context = dotOp->getContext();
    unsigned m = 128;
    unsigned n = retShapePerCTA[1] >= 256 ? 256 : retShapePerCTA[1];

    auto bitwidth = oldRetType.getElementType().getIntOrFloatBitWidth();
    unsigned colStride = 32 / bitwidth;
    Attribute accEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
        context, m, n, colStride, CGALayout);
    Attribute tensorMemorySpace =
        triton::nvidia_gpu::TensorMemorySpaceAttr::get(context);
    MemDescType accMemDescType =
        MemDescType::get(oldRetType.getShape(), oldRetType.getElementType(),
                         accEncoding, tensorMemorySpace,
                         /*mutableMemory=*/true);
    auto newDistributedEncoding =
        nvidia_gpu::getDefaultLayoutForTmemLdSt(accMemDescType, numWarps);
    auto newAccType = oldRetType.cloneWithEncoding(newDistributedEncoding);
    Value cvtAcc =
        ConvertLayoutOp::create(rewriter, loc, newAccType, dotOp.getOperand(2));
    auto tokType = rewriter.getType<AsyncTokenType>();
    auto acc = triton::nvidia_gpu::TMEMAllocOp::create(
        rewriter, loc, accMemDescType, tokType, cvtAcc);

    RankedTensorType oldScaleAType = dotOp.getAScale().getType();
    RankedTensorType oldScaleBType = dotOp.getBScale().getType();

    auto aScaleBlockRepOrder =
        triton::nvidia_gpu::getTensorMemoryScalesBlockRepOrder(
            dotOp, /*isA=*/true, dotOp.getAElemType(), dotOp.getBElemType(),
            oldScaleAType.getElementType(), oldScaleBType.getElementType());
    auto bScaleBlockRepOrder =
        triton::nvidia_gpu::getTensorMemoryScalesBlockRepOrder(
            dotOp, /*isA=*/false, dotOp.getAElemType(), dotOp.getBElemType(),
            oldScaleAType.getElementType(), oldScaleBType.getElementType());
    Attribute scaleAEncoding =
        triton::nvidia_gpu::TensorMemoryScalesEncodingAttr::get(
            context, CGALayout, aScaleBlockRepOrder);
    Attribute scaleBEncoding =
        triton::nvidia_gpu::TensorMemoryScalesEncodingAttr::get(
            context, CGALayout, bScaleBlockRepOrder);
    Value scaleA =
        tryCreateTmemCopyCompatibleScaleOperand(dotOp.getAScale(), rewriter);
    if (!scaleA) {
      scaleA =
          createTmemScaleOperand(dotOp.getAScale(), scaleAEncoding,
                                 tensorMemorySpace, numWarps, loc, rewriter);
    }
    Value scaleB =
        tryCreateTmemCopyCompatibleScaleOperand(dotOp.getBScale(), rewriter);
    if (!scaleB) {
      scaleB =
          createTmemScaleOperand(dotOp.getBScale(), scaleBEncoding,
                                 tensorMemorySpace, numWarps, loc, rewriter);
    }

    auto vTrue = arith::ConstantIntOp::create(rewriter, dotOp.getLoc(), 1, 1);
    auto mmaOp = triton::nvidia_gpu::TCGen5MMAScaledOp::create(
        rewriter, loc, tokType, a, b, acc.getResult(), acc.getToken(), scaleA,
        scaleB, dotOp.getAElemType(), dotOp.getBElemType(),
        /*useD=*/vTrue, /*pred=*/vTrue);

    auto ld = triton::nvidia_gpu::TMEMLoadOp::create(
        rewriter, loc, newAccType, tokType, acc, mmaOp.getToken());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, oldRetType, ld);
    return success();
  }
};
} // namespace

// promote operands of dot op if the existing combination is not natively
// supported.
static void decomposeMixedModeDotOp(ModuleOp mod, int computeCapability) {
  mod.walk([=](DotOp dotOp) -> void {
    auto D = dotOp.getD();
    OpBuilder builder(dotOp);
    Type AElType = dotOp.getA().getType().getElementType();
    Type promoteType;
    NvidiaMmaEncodingAttr mmaLayout =
        dyn_cast<NvidiaMmaEncodingAttr>(D.getType().getEncoding());
    if (mmaLayout) {
      bool isNativeFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType>(AElType);
      // promote to f16 unless there's hardware support for fp8 operands
      if (!isNativeFP8 ||
          (isNativeFP8 && (mmav2SupportsFp8Operands(computeCapability) ||
                           mmaLayout.isHopper())))
        return;
      promoteType = builder.getF16Type();
    } else {
      // FMA case.
      Type AElType = dotOp.getA().getType().getElementType();
      Type DElType = D.getType().getElementType();
      if (AElType == DElType)
        return;
      promoteType = DElType;
    }
    Location loc = dotOp.getLoc();
    Value promotedA = promoteOperand(builder, loc, dotOp.getA(), promoteType);
    Value promotedB = promoteOperand(builder, loc, dotOp.getB(), promoteType);
    dotOp.setOperand(0, promotedA);
    dotOp.setOperand(1, promotedB);
  });
}

// Transpose scaled_dot ops that have a scale on lhs.
static void transposeDotOp(DotScaledOp dotOp) {
  OpBuilder builder(dotOp);
  Value lhs = dotOp.getA();
  std::array<int, 2> transOrder = {1, 0};
  Value lhsTransposed = TransOp::create(builder, lhs.getLoc(), lhs, transOrder);
  Value rhs = dotOp.getB();
  Value rhsTransposed = TransOp::create(builder, rhs.getLoc(), rhs, transOrder);
  Value c = dotOp.getC();
  Value cTransposed = TransOp::create(builder, c.getLoc(), c, transOrder);
  Value result = DotScaledOp::create(
      builder, dotOp.getLoc(), cTransposed.getType(), rhsTransposed,
      lhsTransposed, cTransposed, dotOp.getBScale(), dotOp.getAScale(),
      dotOp.getBElemType(), dotOp.getAElemType(), dotOp.getFastMath());
  Operation *transposedResult =
      TransOp::create(builder, result.getLoc(), result, transOrder);
  dotOp.replaceAllUsesWith(transposedResult);
  dotOp.erase();
}

static void transposeDots(ModuleOp m) {
  // TODO: extend to regular dot when it is profitable. For instance when we may
  // want to use rhs from register for mmav3.
  SmallVector<DotScaledOp> toTranspose;
  m.walk([&](DotScaledOp dotOp) -> void {
    if (dotOp.getAScale() == nullptr && dotOp.getBScale() != nullptr)
      toTranspose.push_back(dotOp);
  });
  for (DotScaledOp dotOp : toTranspose) {
    transposeDotOp(dotOp);
  }
}

#define GEN_PASS_DEF_TRITONGPUACCELERATEMATMUL
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

class TritonGPUAccelerateMatmulPass
    : public impl::TritonGPUAccelerateMatmulBase<
          TritonGPUAccelerateMatmulPass> {
public:
  using impl::TritonGPUAccelerateMatmulBase<
      TritonGPUAccelerateMatmulPass>::TritonGPUAccelerateMatmulBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    auto computeCapability = getNVIDIAComputeCapability(m);
    // We could do this generically if we manage to improve the heuristics
    // reverted in these two PRs https://github.com/triton-lang/triton/pull/5834
    // https://github.com/triton-lang/triton/pull/5837
    transposeDots(m);

    mlir::RewritePatternSet patterns(context);
    constexpr int benefitDefault = 1;
    constexpr int benefitMMAv5 = 10;
    constexpr int benefitSM120 = 10;

    patterns.add<BlockedToMMA>(context, computeCapability, benefitDefault);
    patterns.add<SparseBlockedToMMA>(context, computeCapability, benefitDefault);
    patterns.add<ScaledBlockedToMMA>(context, computeCapability, benefitSM120);
    populateDecomposeScaledBlockedPatterns(patterns, benefitDefault);
    patterns.add<BlockedToMMAv5, ScaledBlockedToMMAv5, SparseBlockedToMMAv5>(
        context, computeCapability, benefitMMAv5);

    if (applyPatternsGreedily(m, std::move(patterns)).failed())
      return signalPassFailure();
    // Now that we have picked the mma type, decompose dot that are not natively
    // supported.
    decomposeMixedModeDotOp(m, computeCapability);
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir
