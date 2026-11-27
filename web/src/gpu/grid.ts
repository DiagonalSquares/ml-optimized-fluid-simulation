import source from './grid.wgsl?raw'

const TILE_SIZE = 128
const MAX_AXIS_CELLS = 4_096
const CELL_WIDTH_ROUNDING_MARGIN = 1 / 64
const SORT_UNIFORM_SIZE = 16
const POSITION_BYTES = 8

export interface GridOptions {
  size: readonly [number, number]
  periodic: readonly [boolean, boolean]
  radius: number
  particleCount: number
}

const entryPoints = ['build_keys', 'merge_pairs', 'merge_tile', 'write_ranges', 'count_candidates'] as const
type EntryPoint = typeof entryPoints[number]

type SortPass = {
  entryPoint: 'merge_pairs' | 'merge_tile'
  width: number
  stride: number
}

function positiveFloat32(value: number, name: string): number {
  const rounded = Math.fround(value)
  if (!(rounded >= 2 ** -126 && rounded <= 2 ** 126)) {
    throw new RangeError(`${name} must round to a positive normal f32 within the supported range`)
  }
  return rounded
}

function axisCells(extent: number, radius: number): number {
  return Math.min(MAX_AXIS_CELLS, Math.max(1, Math.floor(extent / (radius * (1 + CELL_WIDTH_ROUNDING_MARGIN)))))
}

function makeSortSchedule(paddedCount: number): SortPass[] {
  const passes: SortPass[] = []
  for (let width = TILE_SIZE * 2; width <= paddedCount; width *= 2) {
    for (let stride = width / 2; stride >= TILE_SIZE; stride /= 2) {
      passes.push({ entryPoint: 'merge_pairs', width, stride })
    }
    passes.push({ entryPoint: 'merge_tile', width, stride: 0 })
  }
  return passes
}

function uniformBuffer(device: GPUDevice, label: string, data: ArrayBuffer): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: data.byteLength,
    usage: GPUBufferUsage.UNIFORM,
    mappedAtCreation: true,
  })
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data))
  buffer.unmap()
  return buffer
}

export class GpuGrid {
  readonly particleCount: number
  readonly dimensions: readonly [number, number]
  readonly sortedPairs: GPUBuffer
  readonly cellRanges: GPUBuffer
  readonly candidateCounts: GPUBuffer

  private readonly device: GPUDevice
  private readonly gridLayout: GPUBindGroupLayout
  private readonly pipelines: ReadonlyMap<EntryPoint, GPUComputePipeline>
  private readonly parameters: GPUBuffer
  private readonly sortParameters: GPUBuffer
  private readonly sortGroup: GPUBindGroup
  private readonly passes: readonly SortPass[]
  private readonly passAlignment: number
  private readonly workgroups: number
  private destroyed = false

  private constructor(settings: {
    device: GPUDevice
    particleCount: number
    dimensions: readonly [number, number]
    paddedCount: number
    gridLayout: GPUBindGroupLayout
    sortLayout: GPUBindGroupLayout
    pipelines: ReadonlyMap<EntryPoint, GPUComputePipeline>
    gridUniform: ArrayBuffer
  }) {
    const { device, particleCount, dimensions, paddedCount, gridLayout, sortLayout, pipelines, gridUniform } = settings
    this.device = device
    this.particleCount = particleCount
    this.dimensions = dimensions
    this.gridLayout = gridLayout
    this.pipelines = pipelines
    this.workgroups = paddedCount / TILE_SIZE

    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    this.sortedPairs = device.createBuffer({ label: 'Grid sorted pairs', size: paddedCount * 8, usage: storage })
    this.cellRanges = device.createBuffer({
      label: 'Grid cell ranges',
      size: dimensions[0] * dimensions[1] * 8,
      usage: storage | GPUBufferUsage.COPY_DST,
    })
    this.candidateCounts = device.createBuffer({
      label: 'Grid candidate counts',
      size: Math.max(1, particleCount) * 4,
      usage: storage,
    })
    this.parameters = uniformBuffer(device, 'Grid parameters', gridUniform)
    this.passes = makeSortSchedule(paddedCount)
    this.passAlignment = Math.max(SORT_UNIFORM_SIZE, device.limits.minUniformBufferOffsetAlignment)
    const schedule = new ArrayBuffer(Math.max(1, this.passes.length) * this.passAlignment)
    for (const [index, pass] of this.passes.entries()) {
      new Uint32Array(schedule, index * this.passAlignment, 2).set([pass.width, pass.stride])
    }
    this.sortParameters = uniformBuffer(device, 'Grid sort schedule', schedule)
    this.sortGroup = device.createBindGroup({
      layout: sortLayout,
      entries: [{ binding: 0, resource: { buffer: this.sortParameters, size: SORT_UNIFORM_SIZE } }],
    })
  }

  static async create(device: GPUDevice, options: GridOptions): Promise<GpuGrid> {
    const { particleCount } = options
    if (!Number.isSafeInteger(particleCount) || particleCount < 0 || particleCount >= 0xffffffff) {
      throw new RangeError('Particle count must be a nonnegative u32 smaller than the invalid-key sentinel')
    }
    const width = positiveFloat32(options.size[0], 'Domain width')
    const height = positiveFloat32(options.size[1], 'Domain height')
    const radius = positiveFloat32(options.radius, 'Neighbor radius')
    const columns = axisCells(width, radius)
    const rows = axisCells(height, radius)
    const paddedCount = 2 ** Math.ceil(Math.log2(Math.max(TILE_SIZE, particleCount)))
    const storageLimit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)
    if (paddedCount / TILE_SIZE > device.limits.maxComputeWorkgroupsPerDimension
        || Math.max(paddedCount * 8, columns * rows * 8) > storageLimit) {
      throw new RangeError('Grid exceeds this WebGPU device’s dispatch or storage limits')
    }

    const gridUniform = new ArrayBuffer(48)
    new Float32Array(gridUniform, 0, 4).set([width, height, width / columns, height / rows])
    new Uint32Array(gridUniform, 16, 5).set([columns, rows, Number(options.periodic[0]), Number(options.periodic[1]), particleCount])

    const shader = device.createShaderModule({ label: 'Sorted particle grid', code: source })
    const info = await shader.getCompilationInfo()
    const errors = info.messages.filter(message => message.type === 'error')
    if (errors.length > 0) {
      throw new Error(errors.map(error => `WGSL line ${error.lineNum}: ${error.message}`).join('\n'))
    }
    const compute = GPUShaderStage.COMPUTE
    const gridLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: compute, buffer: { type: 'uniform', minBindingSize: 48 } },
      { binding: 1, visibility: compute, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: compute, buffer: { type: 'storage' } },
      { binding: 3, visibility: compute, buffer: { type: 'storage' } },
      { binding: 4, visibility: compute, buffer: { type: 'storage' } },
    ] })
    const sortLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: compute, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: SORT_UNIFORM_SIZE } },
    ] })
    const layout = device.createPipelineLayout({ bindGroupLayouts: [gridLayout, sortLayout] })
    const pipelines = new Map(await Promise.all(entryPoints.map(async entryPoint =>
      [entryPoint, await device.createComputePipelineAsync({
        label: entryPoint, layout, compute: { module: shader, entryPoint },
      })] as const,
    )))
    return new GpuGrid({
      device, particleCount, dimensions: Object.freeze([columns, rows]), paddedCount,
      gridLayout, sortLayout, pipelines, gridUniform,
    })
  }

  encode(encoder: GPUCommandEncoder, positions: GPUBuffer, { countCandidates = false } = {}): void {
    if (this.destroyed) {
      throw new Error('Grid buffers have been destroyed')
    }
    const positionBytes = Math.max(1, this.particleCount) * POSITION_BYTES
    if (positions.size < positionBytes || (positions.usage & GPUBufferUsage.STORAGE) === 0) {
      throw new RangeError('Positions must be a storage buffer with one vec2<f32> per particle')
    }
    if ([this.sortedPairs, this.cellRanges, this.candidateCounts].includes(positions)) {
      throw new RangeError('The position buffer must be separate from the grid outputs')
    }

    const group = this.device.createBindGroup({
      layout: this.gridLayout,
      entries: [
        { binding: 0, resource: { buffer: this.parameters } },
        { binding: 1, resource: { buffer: positions, size: positionBytes } },
        { binding: 2, resource: { buffer: this.sortedPairs } },
        { binding: 3, resource: { buffer: this.cellRanges } },
        { binding: 4, resource: { buffer: this.candidateCounts } },
      ],
    })
    encoder.clearBuffer(this.cellRanges)
    const pass = encoder.beginComputePass({ label: 'Build sorted particle grid' })
    pass.setBindGroup(0, group)
    pass.setBindGroup(1, this.sortGroup, [0])
    this.dispatch(pass, 'build_keys')
    for (const [index, stage] of this.passes.entries()) {
      pass.setBindGroup(1, this.sortGroup, [index * this.passAlignment])
      this.dispatch(pass, stage.entryPoint)
    }
    this.dispatch(pass, 'write_ranges')
    if (countCandidates) {
      this.dispatch(pass, 'count_candidates')
    }
    pass.end()
  }

  private dispatch(pass: GPUComputePassEncoder, entryPoint: EntryPoint): void {
    const pipeline = this.pipelines.get(entryPoint)
    if (!pipeline) {
      throw new Error(`Missing pipeline: ${entryPoint}`)
    }
    pass.setPipeline(pipeline)
    pass.dispatchWorkgroups(this.workgroups)
  }

  destroy(): void {
    this.destroyed = true
    for (const buffer of [this.sortedPairs, this.cellRanges, this.candidateCounts, this.parameters, this.sortParameters]) {
      buffer.destroy()
    }
  }
}
