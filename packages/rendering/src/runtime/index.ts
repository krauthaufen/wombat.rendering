// Public API of @aardworx/wombat.rendering-runtime.

export {
  Runtime,
  type RuntimeOptions,
} from "./runtime.js";

export {
  compileRenderTask,
  type CompileOptions,
  type RuntimeContext,
} from "./renderTask.js";

export { copy } from "./copy.js";

export {
  renderTo,
  type RenderToOptions,
  type RenderToResult,
} from "./renderTo.js";

export {
  ScenePass,
  type WalkerStats,
} from "./scenePass.js";

export {
  buildHeapScene,
  createHeapStorage,
  oct32, c4b,
  type HeapPackedAttribute,
  type HeapScene,
  type HeapStorage,
  type HeapStorageOptions,
  type HeapSceneStats,
  type HeapDrawSpec,
  type HeapGeometry,
  type HeapTextureSet,
  type BuildHeapSceneOptions,
} from "./heapScene.js";

export {
  compileHeapEffect,
  type CompiledHeapEffect,
  type FragmentOutputLayout,
} from "./heapEffect.js";

export { flattenRenderTree } from "./flattenTree.js";
export { isHeapEligible } from "./heapEligibility.js";
export { renderObjectToHeapSpec, heapValuesRaise } from "./heapAdapter.js";

// ─── Cross-face cube-gutter kernel (seamless cube-in-2D-atlas without a cube texture) ──
export { fillCubeGutters, cubeGridSize, type CubeGutterLayout } from "./textureAtlas/cubeGutter.js";

// ─── Derived uniforms (§7): a uniform binding is a value (aval/constant) OR a rule ──
export {
  derivedUniform, DerivedExpr, type DerivedScope,
  ruleFromIR, uniformRef, isDerivedRule, hashIR,
  type DerivedRule, type IRFragment,
  STANDARD_DERIVED_RULES, isStandardDerivedName,
  anchoredTrafoRules, anchoredModelTrafo, ANCHORED_NAMES, ANCHOR_LEAF, ANCHOR_INNER_LEAF, ANCHOR_SCALE_LEAF,
  type AnchoredKind,
} from "./derivedUniforms/index.js";

export {
  compileHybridScene,
  type CompileHybridSceneOptions,
  type HybridScene,
} from "./hybridScene.js";

// ─── Texture atlas (heap path Tier-S texture sharing) ───────────────
export {
  BvhTree2d,
  SPLIT_LIMIT_DEFAULT,
} from "./textureAtlas/bvhTree2d.js";

export {
  TexturePacking,
  empty as emptyTexturePacking,
  isEmpty as isEmptyTexturePacking,
  count as countTexturePacking,
  occupancy as texturePackingOccupancy,
  square as squareTexturePacking,
  tryAddMany as texturePackingTryAddMany,
  tryOfArray as texturePackingTryOfArray,
} from "./textureAtlas/packer.js";

export {
  AtlasPool,
  ATLAS_PAGE_SIZE,
  ATLAS_MAX_DIM,
  ATLAS_MAX_PAGES_PER_FORMAT,
  ATLAS_PAGE_FORMATS,
  atlasFormatIndex,
  atlasLimitsFor,
  atlasPageSizeNow,
  atlasMaxPagesNow,
  atlasGrowthLayersNow,
  type AtlasPage,
  type AtlasPageFormat,
  type AtlasAcquisition,
  type AtlasSource,
} from "./textureAtlas/atlasPool.js";

// Pipeline-state cache + bitfield encoding (Task 1 of derived-modes).
export {
  PipelineCache,
  encodeModeKey,
  decodeModeKey,
  MAX_ATTACHMENTS,
  DEFAULT_DESCRIPTOR,
  DEFAULT_ATTACHMENT_BLEND,
  descriptorEquals,
  type PipelineBuilder,
  type PipelineStateDescriptor,
  type AttachmentBlend,
  type BlendComponent,
  type DepthSlice,
  type StencilSlice,
  type StencilFace,
  type CullMode as PipelineCullMode,
  type FrontFace as PipelineFrontFace,
  type Topology as PipelineTopology,
} from "./pipelineCache/index.js";

export {
  ModeKeyTracker,
  snapshotDescriptor,
} from "./derivedModes/modeKeyCpu.js";

export {
  SlotTable,
  type SlotTableEntry,
} from "./derivedModes/slotTable.js";

export {
  partitionCPU,
  PARTITION_HISTOGRAM_WGSL,
  PARTITION_SCATTER_WGSL,
  MAX_SLOTS_PER_BUCKET,
  type PartitionInput,
  type PartitionResult,
} from "./derivedModes/partition.js";

export {
  derivedMode,
  isDerivedModeRule,
  type DerivedModeRule,
  type ModeAxis,
  type ModeValue,
} from "./derivedModes/rule.js";

export {
  PARTITION_RECORD_PREFIX_U32,
  partitionRecordU32,
  partitionRecordBytes,
} from "./derivedModes/partitionKernelLayout.js";
export { GpuPartitionScene, type PartitionSceneSpec } from "./derivedModes/partitionDispatcher.js";
export {
  emitPartitionKernel,
  substituteReadInput, substituteReadInputInStmt,
  collectUniformReadsInStmt,
  rewriteOutputsToSlotIndices,
  type RuleCodegenSpec, type KernelCodegenSpec,
} from "./derivedModes/kernelCodegen.js";

export {
  watchDeviceErrors,
  reportDeviceError,
  onDeviceError,
  deviceErrors,
  describeDevice,
  type DeviceError,
} from "./deviceErrors.js";

export {
  missingAttributes,
  missingAttributesMessage,
  checkAttributes,
} from "./missingAttributes.js";
