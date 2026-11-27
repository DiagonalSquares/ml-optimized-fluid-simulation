import { GpuGrid } from './gpu/grid'
import source from './gpu/fluid.wgsl?raw'

export const DOMAIN_SIZE = Object.freeze([4, 2] as const)
export const TIME_STEP = 1 / 600
const SPACING = 0.125
const COLUMNS = DOMAIN_SIZE[0] / SPACING
const ROWS = DOMAIN_SIZE[1] / SPACING
export const PARTICLE_COUNT = COLUMNS * ROWS

const REST_DENSITY = 1_000
const SOUND_SPEED = 20
const SMOOTHING = 1.5 * SPACING
const WORKGROUPS = Math.ceil(PARTICLE_COUNT / 128)
const POSITION_BYTES = PARTICLE_COUNT * 8
const MOTION_BYTES = PARTICLE_COUNT * 16
const STAGE_ENTRIES = ['stage_one', 'stage_two', 'stage_three']

type State = { positions: GPUBuffer; motion: GPUBuffer }
type Stage = { source: number; output: number; bindGroup: GPUBindGroup }

function initialState(): { positions: Float32Array<ArrayBuffer>; motion: Float32Array<ArrayBuffer> } {
  const positions = new Float32Array(PARTICLE_COUNT * 2)
  const motion = new Float32Array(PARTICLE_COUNT * 4)
  const speed = 0.6
  for (let id = 0; id < PARTICLE_COUNT; id++) {
    const x = ((id % COLUMNS) + 0.5) * SPACING
    const y = (Math.floor(id / COLUMNS) + 0.5) * SPACING
    positions.set([x, y], id * 2)
    const angleX = Math.PI * x
    const angleY = Math.PI * y
    const pressure = REST_DENSITY * speed ** 2 / 4 * (Math.cos(2 * angleX) + Math.cos(2 * angleY))
    const density = REST_DENSITY * (1 + 7 * pressure / (REST_DENSITY * SOUND_SPEED ** 2)) ** (1 / 7)
    motion.set([speed * Math.sin(angleX) * Math.cos(angleY), -speed * Math.cos(angleX) * Math.sin(angleY), density], id * 4)
  }
  return { positions, motion }
}

export class FluidSimulation {
  private readonly device: GPUDevice
  private readonly grid: GpuGrid
  private readonly evaluate: GPUComputePipeline
  private readonly integrators: readonly GPUComputePipeline[]
  private readonly parameters: GPUBuffer
  private readonly rates: GPUBuffer
  private readonly readback: GPUBuffer
  private readonly states: readonly State[]
  private readonly neighbors: readonly GPUBindGroup[]
  private readonly stages: readonly (readonly Stage[])[]
  private front = 0
  private advancing = false
  private destroyed = false

  private constructor(device: GPUDevice, grid: GpuGrid, evaluate: GPUComputePipeline, integrators: readonly GPUComputePipeline[]) {
    this.device = device
    this.grid = grid
    this.evaluate = evaluate
    this.integrators = integrators
    const storage = GPUBufferUsage.STORAGE
    const stateUsage = storage | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    this.states = Array.from({ length: 4 }, () => ({
      positions: device.createBuffer({ size: POSITION_BYTES, usage: stateUsage }),
      motion: device.createBuffer({ size: MOTION_BYTES, usage: stateUsage }),
    }))
    this.rates = device.createBuffer({ size: MOTION_BYTES, usage: storage })
    this.readback = device.createBuffer({ size: POSITION_BYTES + MOTION_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })

    const uniform = new ArrayBuffer(48)
    new Float32Array(uniform, 0, 2).set(DOMAIN_SIZE)
    new Uint32Array(uniform, 8, 2).set(grid.dimensions)
    new Float32Array(uniform, 16, 7).set([2 * SMOOTHING, REST_DENSITY * SPACING ** 2, SMOOTHING, SOUND_SPEED, 0.02, 0.1, TIME_STEP])
    new Uint32Array(uniform, 44, 1)[0] = PARTICLE_COUNT
    this.parameters = device.createBuffer({ size: uniform.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    device.queue.writeBuffer(this.parameters, 0, uniform)

    this.neighbors = this.states.map(state => this.bind(evaluate, [
      [0, this.parameters], [1, state.positions], [2, state.motion], [3, grid.sortedPairs],
      [4, grid.cellRanges], [5, this.rates],
    ]))
    this.stages = [0, 1].map(base => {
      const sources = [base, 2, 3]
      const outputs = [2, 3, 1 - base]
      return integrators.map((pipeline, index) => {
        const source = sources[index]
        const output = outputs[index]
        return {
          source, output,
          bindGroup: this.bind(pipeline, [
            [0, this.parameters], [1, this.states[source].positions], [2, this.states[source].motion],
            [5, this.rates], [6, this.states[base].positions], [7, this.states[base].motion],
            [8, this.states[output].positions], [9, this.states[output].motion],
          ]),
        }
      })
    })
  }

  static async create(device: GPUDevice): Promise<FluidSimulation> {
    const shader = device.createShaderModule({ label: 'Periodic fluid solver', code: source })
    const info = await shader.getCompilationInfo()
    const errors = info.messages.filter(message => message.type === 'error')
    if (errors.length > 0) {
      throw new Error(errors.map(error => `WGSL line ${error.lineNum}: ${error.message}`).join('\n'))
    }
    const [evaluate, ...integrators] = await Promise.all(['evaluate', ...STAGE_ENTRIES].map(entryPoint =>
      device.createComputePipelineAsync({ label: entryPoint, layout: 'auto', compute: { module: shader, entryPoint } }),
    ))
    const grid = await GpuGrid.create(device, {
      size: DOMAIN_SIZE, periodic: [true, true], radius: 2 * SMOOTHING, particleCount: PARTICLE_COUNT,
    })
    const simulation = new FluidSimulation(device, grid, evaluate, integrators)
    simulation.reset()
    return simulation
  }

  reset(): Float32Array {
    this.requireIdle()
    const initial = initialState()
    this.front = 0
    this.device.queue.writeBuffer(this.states[0].positions, 0, initial.positions)
    this.device.queue.writeBuffer(this.states[0].motion, 0, initial.motion)
    return initial.positions
  }

  async advance(substeps: number): Promise<Float32Array> {
    this.requireIdle()
    if (!Number.isInteger(substeps) || substeps < 1 || substeps > 8) {
      throw new RangeError('Choose between one and eight substeps')
    }
    this.advancing = true
    try {
      const encoder = this.device.createCommandEncoder()
      let front = this.front
      for (let step = 0; step < substeps; step++) {
        for (const [index, stage] of this.stages[front].entries()) {
          this.grid.encode(encoder, this.states[stage.source].positions)
          const pass = encoder.beginComputePass()
          pass.setPipeline(this.evaluate)
          pass.setBindGroup(0, this.neighbors[stage.source])
          pass.dispatchWorkgroups(WORKGROUPS)
          pass.setPipeline(this.integrators[index])
          pass.setBindGroup(0, stage.bindGroup)
          pass.dispatchWorkgroups(WORKGROUPS)
          pass.end()
        }
        front = 1 - front
      }
      encoder.copyBufferToBuffer(this.states[front].positions, 0, this.readback, 0, POSITION_BYTES)
      encoder.copyBufferToBuffer(this.states[front].motion, 0, this.readback, POSITION_BYTES, MOTION_BYTES)
      this.device.queue.submit([encoder.finish()])
      await this.readback.mapAsync(GPUMapMode.READ)
      try {
        const state = this.readback.getMappedRange()
        const positions = new Float32Array(state, 0, PARTICLE_COUNT * 2)
        const motion = new Float32Array(state, POSITION_BYTES, PARTICLE_COUNT * 4)
        if (!positions.every((value, index) => value >= 0 && value <= DOMAIN_SIZE[index % 2])
          || !motion.every((value, index) => Number.isFinite(value)
            && (index % 4 !== 2 || Math.abs(value / REST_DENSITY - 1) <= 0.02))) {
          throw new Error('The fluid moved outside its numerical limits.')
        }
        this.front = front
        return positions.slice()
      } finally {
        this.readback.unmap()
      }
    } finally {
      this.advancing = false
    }
  }

  destroy(): void {
    this.destroyed = true
    this.grid.destroy()
    this.parameters.destroy()
    this.rates.destroy()
    this.readback.destroy()
    for (const state of this.states) {
      state.positions.destroy()
      state.motion.destroy()
    }
  }

  private bind(pipeline: GPUComputePipeline, buffers: readonly (readonly [number, GPUBuffer])[]): GPUBindGroup {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    })
  }

  private requireIdle(): void {
    if (this.destroyed || this.advancing) {
      throw new Error('The fluid is already advancing or has been destroyed')
    }
  }
}
