import {
  ARTIFICIAL_VISCOSITY, DIFFUSION, DOMAIN_SIZE, MASS, MAX_SUBSTEPS, PARTICLE_COUNT,
  REST_DENSITY, SMOOTHING, SOUND_SPEED, TIME_STEP, VISCOSITY, initialState, validateState, type FluidSolver,
} from './scene'

const [WIDTH, HEIGHT] = DOMAIN_SIZE
const SUPPORT = 2 * SMOOTHING
const SUPPORT_SQUARED = SUPPORT * SUPPORT
const COLUMNS = Math.max(1, Math.floor(WIDTH / SUPPORT))
const ROWS = Math.max(1, Math.floor(HEIGHT / SUPPORT))
const CELL_WIDTH = WIDTH / COLUMNS
const CELL_HEIGHT = HEIGHT / ROWS
const KERNEL_GRADIENT_SCALE = -35 / (4 * Math.PI * SMOOTHING ** 3)
const REGULARIZATION = 0.01 * SMOOTHING ** 2
const PRESSURE_SCALE = REST_DENSITY * SOUND_SPEED ** 2 / 7
const VISCOSITY_SCALE = 4 * VISCOSITY * MASS
const DIFFUSION_SCALE = 2 * DIFFUSION * SMOOTHING * SOUND_SPEED

const nearbyCells = Array.from({ length: COLUMNS * ROWS }, (_, cell) => {
  const column = cell % COLUMNS
  const row = Math.floor(cell / COLUMNS)
  const nearby: number[] = []
  for (let y = 0; y < Math.min(ROWS, 3); y++) {
    for (let x = 0; x < Math.min(COLUMNS, 3); x++) {
      const nearRow = (row + ROWS - 1 + y) % ROWS
      const nearColumn = (column + COLUMNS - 1 + x) % COLUMNS
      nearby.push(nearRow * COLUMNS + nearColumn)
    }
  }
  return nearby
})

type State = { positions: Float64Array; motion: Float64Array }

function createState(): State {
  return {
    positions: new Float64Array(PARTICLE_COUNT * 2),
    motion: new Float64Array(PARTICLE_COUNT * 4),
  }
}

function wrap(position: number, extent: number): number {
  return position - Math.floor(position / extent) * extent
}

export class CpuFluidSimulation implements FluidSolver {
  private readonly committed = createState()
  private readonly working = createState()
  private readonly first = createState()
  private readonly second = createState()
  private readonly rates = new Float64Array(PARTICLE_COUNT * 4)
  private readonly pressures = new Float64Array(PARTICLE_COUNT)
  private readonly soundSpeeds = new Float64Array(PARTICLE_COUNT)
  private readonly cellHeads = new Int32Array(COLUMNS * ROWS)
  private readonly particleLinks = new Int32Array(PARTICLE_COUNT)
  private readonly particleCells = new Uint32Array(PARTICLE_COUNT)
  private destroyed = false

  constructor() {
    this.reset()
  }

  reset(): Float32Array {
    this.requireAlive()
    const initial = initialState()
    this.committed.positions.set(initial.positions)
    this.committed.motion.set(initial.motion)
    return initial.positions
  }

  async advance(substeps: number): Promise<Float32Array> {
    this.requireAlive()
    if (!Number.isInteger(substeps) || substeps < 1 || substeps > MAX_SUBSTEPS) {
      throw new RangeError(`Choose between 1 and ${MAX_SUBSTEPS} substeps`)
    }
    const { committed, working, first, second } = this
    working.positions.set(committed.positions)
    working.motion.set(committed.motion)
    for (let step = 0; step < substeps; step++) {
      this.integrate(working, working, first, 1, false)
      this.integrate(working, first, second, 0.25, false)
      this.integrate(working, second, working, 2 / 3, true)
      validateState(working.positions, working.motion)
    }
    committed.positions.set(working.positions)
    committed.motion.set(working.motion)
    return new Float32Array(committed.positions)
  }

  destroy(): void {
    this.destroyed = true
  }

  private requireAlive(): void {
    if (this.destroyed) {
      throw new Error('The fluid has been destroyed')
    }
  }

  private evaluate({ positions, motion }: State): void {
    const { rates, pressures, soundSpeeds, cellHeads, particleLinks, particleCells } = this
    rates.fill(0)
    cellHeads.fill(-1)
    for (let particle = PARTICLE_COUNT - 1; particle >= 0; particle--) {
      const column = Math.min(COLUMNS - 1, Math.floor(wrap(positions[particle * 2], WIDTH) / CELL_WIDTH))
      const row = Math.min(ROWS - 1, Math.floor(wrap(positions[particle * 2 + 1], HEIGHT) / CELL_HEIGHT))
      const cell = row * COLUMNS + column
      particleCells[particle] = cell
      particleLinks[particle] = cellHeads[cell]
      cellHeads[cell] = particle

      const density = motion[particle * 4 + 2]
      const ratio = density / REST_DENSITY
      const ratioCubed = ratio * ratio * ratio
      pressures[particle] = PRESSURE_SCALE * (ratioCubed * ratioCubed * ratio - 1) / (density * density)
      soundSpeeds[particle] = SOUND_SPEED * ratioCubed
    }

    for (let particle = 0; particle < PARTICLE_COUNT; particle++) {
      const offset = particle * 4
      const x = positions[particle * 2]
      const y = positions[particle * 2 + 1]
      const vx = motion[offset]
      const vy = motion[offset + 1]
      const density = motion[offset + 2]
      for (const cell of nearbyCells[particleCells[particle]]) {
        let neighbor = cellHeads[cell]
        while (neighbor !== -1 && neighbor <= particle) {
          neighbor = particleLinks[neighbor]
        }
        for (; neighbor !== -1; neighbor = particleLinks[neighbor]) {
          let dx = x - positions[neighbor * 2]
          let dy = y - positions[neighbor * 2 + 1]
          dx -= Math.round(dx / WIDTH) * WIDTH
          dy -= Math.round(dy / HEIGHT) * HEIGHT
          const distanceSquared = dx * dx + dy * dy
          if (distanceSquared >= SUPPORT_SQUARED) continue
          if (distanceSquared === 0) {
            throw new Error('The fluid moved outside its numerical limits.')
          }

          const other = neighbor * 4
          const otherDensity = motion[other + 2]
          const densitySum = density + otherDensity
          const relativeX = vx - motion[other]
          const relativeY = vy - motion[other + 1]
          const approach = relativeX * dx + relativeY * dy
          const distance = Math.sqrt(distanceSquared)
          const q = distance / SMOOTHING
          const taper = 1 - q / 2
          const gradient = KERNEL_GRADIENT_SCALE * q * taper * taper * taper / distance
          const denominator = distanceSquared + REGULARIZATION
          const radialFactor = gradient * distanceSquared / denominator

          const compression = MASS * gradient * approach
          const diffusion = DIFFUSION_SCALE * (density - otherDensity) * radialFactor
          rates[offset + 2] += compression + MASS / otherDensity * diffusion
          rates[other + 2] += compression - MASS / density * diffusion

          const sound = (soundSpeeds[particle] + soundSpeeds[neighbor]) / 2
          const acousticPressure = approach < 0
            ? -ARTIFICIAL_VISCOSITY * sound * SMOOTHING * approach / (denominator * 0.5 * densitySum)
            : 0
          const pressureFactor = -MASS * (pressures[particle] + pressures[neighbor] + acousticPressure) * gradient
          const viscousFactor = VISCOSITY_SCALE / densitySum * radialFactor
          const ax = pressureFactor * dx + viscousFactor * relativeX
          const ay = pressureFactor * dy + viscousFactor * relativeY
          rates[offset] += ax
          rates[offset + 1] += ay
          rates[other] -= ax
          rates[other + 1] -= ay
        }
      }
    }
  }

  private integrate(base: State, input: State, output: State, weight: number, periodic: boolean): void {
    this.evaluate(input)
    const baseWeight = 1 - weight
    for (let particle = 0; particle < PARTICLE_COUNT; particle++) {
      const position = particle * 2
      const motion = particle * 4
      const x = baseWeight * base.positions[position] + weight * (input.positions[position] + TIME_STEP * input.motion[motion])
      const y = baseWeight * base.positions[position + 1] + weight * (input.positions[position + 1] + TIME_STEP * input.motion[motion + 1])
      output.positions[position] = periodic ? wrap(x, WIDTH) : x
      output.positions[position + 1] = periodic ? wrap(y, HEIGHT) : y
      for (let component = motion; component < motion + 3; component++) {
        output.motion[component] = baseWeight * base.motion[component]
          + weight * (input.motion[component] + TIME_STEP * this.rates[component])
      }
    }
  }
}
