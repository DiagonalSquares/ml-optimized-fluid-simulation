import { REST_DENSITY, SCENES, validateState, type FluidSolver, type Scene } from './scene'

type State = { positions: Float64Array; motion: Float64Array }
type Wall = { x: number; y: number; cells: number[] }

function createState(count: number): State {
  return {
    positions: new Float64Array(count * 2),
    motion: new Float64Array(count * 4),
  }
}

function wrap(position: number, extent: number): number {
  return position - Math.floor(position / extent) * extent
}

function minimumImage(separation: number, extent: number, periodic: boolean): number {
  return periodic ? separation - Math.round(separation / extent) * extent : separation
}

function neighborIndexes(index: number, count: number, periodic: boolean): number[] {
  const nearby: number[] = []
  for (let offset = -1; offset <= 1; offset++) {
    let candidate = index + offset
    if (periodic) candidate = (candidate + count) % count
    if (candidate >= 0 && candidate < count && !nearby.includes(candidate)) nearby.push(candidate)
  }
  return nearby
}

function sampleWallPositions(scene: Scene, support: number): [number, number][] {
  const nx = Math.round(scene.size[0] / scene.spacing)
  const ny = Math.round(scene.size[1] / scene.spacing)
  const layers = Math.ceil(support / scene.spacing)
  const xPadding = scene.periodic[0] ? 0 : layers
  const yPadding = scene.periodic[1] ? 0 : layers
  if (xPadding === 0 && yPadding === 0) return []
  const points: [number, number][] = []
  for (let x = -xPadding; x < nx + xPadding; x++) {
    for (let y = -yPadding; y < ny + yPadding; y++) {
      if (x < 0 || x >= nx || y < 0 || y >= ny) {
        points.push([(x + 0.5) * scene.spacing, (y + 0.5) * scene.spacing])
      }
    }
  }
  return points
}

export class CpuFluidSimulation implements FluidSolver {
  private readonly scene: Scene
  private readonly committed: State
  private readonly working: State
  private readonly first: State
  private readonly second: State
  private readonly rates: Float64Array
  private readonly pressures: Float64Array
  private readonly pressureTerms: Float64Array
  private readonly soundSpeeds: Float64Array
  private readonly mass: number
  private readonly smoothing: number
  private readonly supportSquared: number
  private readonly kernelScale: number
  private readonly gradientScale: number
  private readonly regularization: number
  private readonly pressureScale: number
  private readonly viscosityScale: number
  private readonly diffusionScale: number
  private readonly columns: number
  private readonly rows: number
  private readonly nearbyCells: number[][]
  private readonly cellHeads: Int32Array
  private readonly particleLinks: Int32Array
  private readonly particleCells: Uint32Array
  private readonly walls: Wall[]
  private readonly wallNeighbors: Int32Array
  private readonly wallOffsets: Float64Array
  private destroyed = false

  constructor(scene: Scene = SCENES.vortex) {
    this.scene = scene
    const count = scene.particleCount
    this.committed = createState(count)
    this.working = createState(count)
    this.first = createState(count)
    this.second = createState(count)
    this.rates = new Float64Array(count * 4)
    this.pressures = new Float64Array(count)
    this.pressureTerms = new Float64Array(count)
    this.soundSpeeds = new Float64Array(count)
    this.mass = REST_DENSITY * scene.spacing ** 2
    this.smoothing = 1.5 * scene.spacing
    const support = 2 * this.smoothing
    this.supportSquared = support ** 2
    this.kernelScale = 7 / (4 * Math.PI * this.smoothing ** 2)
    this.gradientScale = -35 / (4 * Math.PI * this.smoothing ** 3)
    this.regularization = 0.01 * this.smoothing ** 2
    this.pressureScale = REST_DENSITY * scene.soundSpeed ** 2 / 7
    this.viscosityScale = 4 * scene.viscosity * this.mass
    this.diffusionScale = 2 * scene.diffusion * this.smoothing * scene.soundSpeed

    const cellSize = support * (1 + 1e-8)
    this.columns = Math.max(1, Math.floor(scene.size[0] / cellSize))
    this.rows = Math.max(1, Math.floor(scene.size[1] / cellSize))
    this.nearbyCells = Array.from({ length: this.columns * this.rows }, (_, cell) => {
      const columns = neighborIndexes(cell % this.columns, this.columns, scene.periodic[0])
      const rows = neighborIndexes(Math.floor(cell / this.columns), this.rows, scene.periodic[1])
      return rows.flatMap(row => columns.map(column => row * this.columns + column))
    })
    this.cellHeads = new Int32Array(this.nearbyCells.length)
    this.particleLinks = new Int32Array(count)
    this.particleCells = new Uint32Array(count)
    this.walls = sampleWallPositions(scene, support).map(([x, y]) => ({
      x, y, cells: this.nearbyCells[this.cellAt(x, y)],
    }))
    this.wallNeighbors = new Int32Array(count)
    this.wallOffsets = new Float64Array(count * 3)
    this.reset()
  }

  reset(): Float32Array {
    this.requireAlive()
    const initial = this.scene.initialState()
    this.committed.positions.set(initial.positions)
    this.committed.motion.set(initial.motion)
    return Float32Array.from(initial.positions)
  }

  async advance(substeps: number): Promise<Float32Array> {
    this.requireAlive()
    if (!Number.isInteger(substeps) || substeps < 1 || substeps > this.scene.maxSubsteps) {
      throw new RangeError(`Choose between 1 and ${this.scene.maxSubsteps} substeps`)
    }
    const { committed, working, first, second } = this
    working.positions.set(committed.positions)
    working.motion.set(committed.motion)
    for (let step = 0; step < substeps; step++) {
      this.integrate(working, working, first, 1, false)
      this.integrate(working, first, second, 0.25, false)
      this.integrate(working, second, working, 2 / 3, true)
      validateState(working.positions, working.motion, this.scene.size)
    }
    committed.positions.set(working.positions)
    committed.motion.set(working.motion)
    return Float32Array.from(committed.positions)
  }

  destroy(): void {
    this.destroyed = true
  }

  private requireAlive(): void {
    if (this.destroyed) {
      throw new Error('The fluid has been destroyed')
    }
  }

  private cellAt(x: number, y: number): number {
    const [width, height] = this.scene.size
    if (this.scene.periodic[0]) x = wrap(x, width)
    if (this.scene.periodic[1]) y = wrap(y, height)
    const column = Math.max(0, Math.min(this.columns - 1, Math.floor(x / (width / this.columns))))
    const row = Math.max(0, Math.min(this.rows - 1, Math.floor(y / (height / this.rows))))
    return row * this.columns + column
  }

  private buildGrid({ positions, motion }: State): void {
    const { size: [width, height], periodic: [periodicX, periodicY], gravity, particleCount } = this.scene
    this.cellHeads.fill(-1)
    for (let particle = particleCount - 1; particle >= 0; particle--) {
      const offset = particle * 4
      const x = positions[particle * 2]
      const y = positions[particle * 2 + 1]
      const density = motion[offset + 2]
      if (!Number.isFinite(x) || !Number.isFinite(y)
        || !Number.isFinite(motion[offset]) || !Number.isFinite(motion[offset + 1])
        || !Number.isFinite(density) || density <= 0) {
        throw new Error('A particle state became nonfinite or had nonpositive density.')
      }
      if ((!periodicX && (x < 0 || x > width)) || (!periodicY && (y < 0 || y > height))) {
        throw new Error('A particle reached the solid-wall penetration limit.')
      }
      const cell = this.cellAt(x, y)
      this.particleCells[particle] = cell
      this.particleLinks[particle] = this.cellHeads[cell]
      this.cellHeads[cell] = particle

      const ratio = density / REST_DENSITY
      const ratioCubed = ratio * ratio * ratio
      const pressure = this.pressureScale * (ratioCubed * ratioCubed * ratio - 1)
      this.pressures[particle] = this.scene.freeSurface ? Math.max(0, pressure) : pressure
      this.pressureTerms[particle] = this.pressures[particle] / (density * density)
      this.soundSpeeds[particle] = this.scene.soundSpeed * ratioCubed
      this.rates[offset] = gravity[0]
      this.rates[offset + 1] = gravity[1]
      this.rates[offset + 2] = 0
    }
  }

  private gradient(distance: number): number {
    const q = distance / this.smoothing
    const taper = 1 - q / 2
    return this.gradientScale * q * taper * taper * taper / distance
  }

  private acousticPressure(approach: number, sound: number, denominator: number, densitySum: number): number {
    return approach < 0
      ? -this.scene.artificialViscosity * sound * this.smoothing * approach / (denominator * 0.5 * densitySum)
      : 0
  }

  private evaluate(state: State): void {
    this.buildGrid(state)
    const { positions, motion } = state
    const { rates, pressureTerms, soundSpeeds, cellHeads, particleLinks, particleCells, mass } = this
    const { size: [width, height], periodic: [periodicX, periodicY], particleCount } = this.scene

    for (let particle = 0; particle < particleCount; particle++) {
      const offset = particle * 4
      const x = positions[particle * 2]
      const y = positions[particle * 2 + 1]
      const vx = motion[offset]
      const vy = motion[offset + 1]
      const density = motion[offset + 2]
      for (const cell of this.nearbyCells[particleCells[particle]]) {
        let neighbor = cellHeads[cell]
        while (neighbor !== -1 && neighbor <= particle) neighbor = particleLinks[neighbor]
        for (; neighbor !== -1; neighbor = particleLinks[neighbor]) {
          const dx = minimumImage(x - positions[neighbor * 2], width, periodicX)
          const dy = minimumImage(y - positions[neighbor * 2 + 1], height, periodicY)
          const distanceSquared = dx * dx + dy * dy
          if (distanceSquared >= this.supportSquared) continue
          if (distanceSquared === 0) throw new Error('Two fluid particles coincided.')

          const other = neighbor * 4
          const otherDensity = motion[other + 2]
          const densitySum = density + otherDensity
          const relativeX = vx - motion[other]
          const relativeY = vy - motion[other + 1]
          const approach = relativeX * dx + relativeY * dy
          const gradient = this.gradient(Math.sqrt(distanceSquared))
          const denominator = distanceSquared + this.regularization
          const radialFactor = gradient * distanceSquared / denominator

          const compression = mass * gradient * approach
          const diffusion = this.diffusionScale * (density - otherDensity) * radialFactor
          rates[offset + 2] += compression + mass / otherDensity * diffusion
          rates[other + 2] += compression - mass / density * diffusion

          const sound = (soundSpeeds[particle] + soundSpeeds[neighbor]) / 2
          const acoustic = this.acousticPressure(approach, sound, denominator, densitySum)
          const pressureFactor = -mass * (pressureTerms[particle] + pressureTerms[neighbor] + acoustic) * gradient
          const viscousFactor = this.viscosityScale / densitySum * radialFactor
          const ax = pressureFactor * dx + viscousFactor * relativeX
          const ay = pressureFactor * dy + viscousFactor * relativeY
          rates[offset] += ax
          rates[offset + 1] += ay
          rates[other] -= ax
          rates[other + 1] -= ay
        }
      }
    }

    for (const wall of this.walls) this.applyWall(wall, state)
  }

  private applyWall(wall: Wall, { positions, motion }: State): void {
    const { rates, cellHeads, particleLinks, pressures, pressureTerms, soundSpeeds, wallNeighbors, wallOffsets, mass } = this
    const { size: [width, height], periodic: [periodicX, periodicY], gravity: [gx, gy] } = this.scene
    let weight = 0
    let pressure = 0
    let ghostX = 0
    let ghostY = 0
    let count = 0
    for (const cell of wall.cells) {
      for (let particle = cellHeads[cell]; particle !== -1; particle = particleLinks[particle]) {
        const dx = minimumImage(positions[particle * 2] - wall.x, width, periodicX)
        const dy = minimumImage(positions[particle * 2 + 1] - wall.y, height, periodicY)
        const distanceSquared = dx * dx + dy * dy
        if (distanceSquared >= this.supportSquared) continue
        const distance = Math.sqrt(distanceSquared)
        const q = distance / this.smoothing
        const taper = 1 - q / 2
        const w = this.kernelScale * taper ** 4 * (1 + 2 * q)
        const offset = particle * 4
        weight += w
        pressure += (pressures[particle] - motion[offset + 2] * (gx * dx + gy * dy)) * w
        ghostX -= motion[offset] * w
        ghostY -= motion[offset + 1] * w
        wallNeighbors[count] = particle
        wallOffsets[count * 3] = dx
        wallOffsets[count * 3 + 1] = dy
        wallOffsets[count * 3 + 2] = distance
        count++
      }
    }
    if (weight === 0) return

    pressure /= weight
    if (this.scene.freeSurface) pressure = Math.max(0, pressure)
    const wallRatio = (1 + pressure / this.pressureScale) ** (1 / 7)
    const wallDensity = REST_DENSITY * wallRatio
    if (!Number.isFinite(wallDensity) || wallDensity <= 0) {
      throw new Error('A solid-wall pressure produced an invalid density.')
    }
    const wallPressureTerm = pressure / (wallDensity * wallDensity)
    const wallSound = this.scene.soundSpeed * wallRatio ** 3
    ghostX /= weight
    ghostY /= weight
    for (let i = 0; i < count; i++) {
      const distance = wallOffsets[i * 3 + 2]
      if (distance === 0) continue
      const dx = wallOffsets[i * 3]
      const dy = wallOffsets[i * 3 + 1]
      const particle = wallNeighbors[i]
      const offset = particle * 4
      const [vx, vy, density] = [motion[offset], motion[offset + 1], motion[offset + 2]]
      const grad = this.gradient(distance)
      const distanceSquared = distance * distance
      const denominator = distanceSquared + this.regularization
      const densitySum = density + wallDensity
      const acoustic = this.acousticPressure(vx * dx + vy * dy, (soundSpeeds[particle] + wallSound) / 2, denominator, densitySum)
      const pressureFactor = -mass * (pressureTerms[particle] + wallPressureTerm + acoustic) * grad
      const viscousFactor = this.viscosityScale / densitySum * grad * distanceSquared / denominator
      const relativeX = vx - ghostX
      const relativeY = vy - ghostY
      rates[offset + 2] += density / wallDensity * mass * grad * (relativeX * dx + relativeY * dy)
      rates[offset] += pressureFactor * dx + viscousFactor * relativeX
      rates[offset + 1] += pressureFactor * dy + viscousFactor * relativeY
    }
  }

  private integrate(base: State, input: State, output: State, weight: number, wrapPositions: boolean): void {
    this.evaluate(input)
    const { particleCount, timeStep, size: [width, height], periodic: [periodicX, periodicY] } = this.scene
    const baseWeight = 1 - weight
    for (let particle = 0; particle < particleCount; particle++) {
      const position = particle * 2
      const motion = particle * 4
      const x = baseWeight * base.positions[position] + weight * (input.positions[position] + timeStep * input.motion[motion])
      const y = baseWeight * base.positions[position + 1] + weight * (input.positions[position + 1] + timeStep * input.motion[motion + 1])
      output.positions[position] = wrapPositions && periodicX ? wrap(x, width) : x
      output.positions[position + 1] = wrapPositions && periodicY ? wrap(y, height) : y
      for (let component = motion; component < motion + 3; component++) {
        output.motion[component] = baseWeight * base.motion[component]
          + weight * (input.motion[component] + timeStep * this.rates[component])
      }
    }
  }
}
