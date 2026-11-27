export type SceneId = 'vortex' | 'channel' | 'dam' | 'dam-wall'

type Vector = readonly [number, number]
type InitialState = { positions: Float64Array<ArrayBuffer>; motion: Float64Array<ArrayBuffer> }

export interface Scene {
  id: SceneId
  name: string
  description: string
  size: Vector
  periodic: readonly [boolean, boolean]
  spacing: number
  soundSpeed: number
  viscosity: number
  diffusion: number
  artificialViscosity: number
  gravity: Vector
  freeSurface: boolean
  timeStep: number
  maxSubsteps: number
  particleCount: number
  endTime: number | null
  gate: { x: number; height: number } | null
  initialState(): InitialState
}

export interface FluidSolver {
  reset(): Float32Array
  advance(substeps: number): Promise<Float32Array>
  destroy(): void
}

export const REST_DENSITY = 1_000

function lattice(
  columns: number,
  rows: number,
  spacing: number,
  sample: (x: number, y: number) => readonly [number, number, number],
): InitialState {
  const count = columns * rows
  const positions = new Float64Array(count * 2)
  const motion = new Float64Array(count * 4)
  for (let id = 0; id < count; id++) {
    const x = ((id % columns) + 0.5) * spacing
    const y = (Math.floor(id / columns) + 0.5) * spacing
    positions.set([x, y], id * 2)
    motion.set(sample(x, y), id * 4)
  }
  return { positions, motion }
}

const vortexSpacing = 0.125
const vortexSoundSpeed = 20
const channelSpacing = 0.04
const damSpacing = 0.04
const damDefaults = {
  spacing: damSpacing,
  soundSpeed: 30,
  viscosity: 0.000001,
  diffusion: 0.1,
  artificialViscosity: 0.05,
  gravity: [0, -9.81],
  freeSurface: true,
  periodic: [false, false],
  timeStep: 1 / 4_000,
  maxSubsteps: 24,
  particleCount: 150,
  endTime: 0.5,
  gate: { x: 0.6, height: 0.4 },
  initialState: () => lattice(15, 10, damSpacing, () => [0, 0, REST_DENSITY]),
} as const satisfies Omit<Scene, 'id' | 'name' | 'description' | 'size'>

export const SCENES: Readonly<Record<SceneId, Scene>> = {
  vortex: {
    id: 'vortex',
    name: 'Periodic vortex',
    description: 'Watch a periodic vortex. Particles leaving one edge reappear on the opposite side.',
    size: [4, 2],
    periodic: [true, true],
    spacing: vortexSpacing,
    soundSpeed: vortexSoundSpeed,
    viscosity: 0.02,
    diffusion: 0.1,
    artificialViscosity: 0.03,
    gravity: [0, 0],
    freeSurface: false,
    timeStep: 1 / 600,
    maxSubsteps: 8,
    particleCount: 512,
    endTime: null,
    gate: null,
    initialState: () => lattice(32, 16, vortexSpacing, (x, y) => {
      const speed = 0.6
      const angleX = Math.PI * x
      const angleY = Math.PI * y
      const pressure = REST_DENSITY * speed ** 2 / 4 * (Math.cos(2 * angleX) + Math.cos(2 * angleY))
      const density = REST_DENSITY * (1 + 7 * pressure / (REST_DENSITY * vortexSoundSpeed ** 2)) ** (1 / 7)
      return [speed * Math.sin(angleX) * Math.cos(angleY), -speed * Math.cos(angleX) * Math.sin(angleY), density]
    }),
  },
  channel: {
    id: 'channel',
    name: 'Walled channel',
    description: 'Fluid flows between fixed walls above and below. Particles wrap from right to left.',
    size: [1.2, 0.8],
    periodic: [true, false],
    spacing: channelSpacing,
    soundSpeed: 30,
    viscosity: 0.01,
    diffusion: 0,
    artificialViscosity: 0,
    gravity: [0.02, 0],
    freeSurface: false,
    timeStep: 1 / 4_000,
    maxSubsteps: 16,
    particleCount: 600,
    endTime: null,
    gate: null,
    initialState: () => lattice(30, 20, channelSpacing, (_, y) => [y * (0.8 - y), 0, REST_DENSITY]),
  },
  dam: {
    ...damDefaults,
    id: 'dam',
    name: 'Dam break',
    description: 'Press Play to release the gate and watch the surge move through the wide tank.',
    size: [2.4, 0.8],
  },
  'dam-wall': {
    ...damDefaults,
    id: 'dam-wall',
    name: 'Dam break into a wall',
    description: 'Release the same water column in a shorter tank. The solver pauses if the density leaves its valid range.',
    size: [1.2, 0.8],
  },
}

const vortex = SCENES.vortex
export const DOMAIN_SIZE = vortex.size
export const TIME_STEP = vortex.timeStep
export const SPACING = vortex.spacing
export const PARTICLE_COUNT = vortex.particleCount
export const SOUND_SPEED = vortex.soundSpeed
export const SMOOTHING = 1.5 * SPACING
export const MASS = REST_DENSITY * SPACING ** 2
export const VISCOSITY = vortex.viscosity
export const DIFFUSION = vortex.diffusion
export const ARTIFICIAL_VISCOSITY = vortex.artificialViscosity
export const MAX_SUBSTEPS = vortex.maxSubsteps

export function initialState(): { positions: Float32Array<ArrayBuffer>; motion: Float32Array<ArrayBuffer> } {
  const { positions, motion } = vortex.initialState()
  return { positions: Float32Array.from(positions), motion: Float32Array.from(motion) }
}

export function validateState(
  positions: Float32Array | Float64Array,
  motion: Float32Array | Float64Array,
  size: Vector = DOMAIN_SIZE,
): void {
  if (!positions.every((value, index) => value >= 0 && value <= size[index % 2])) {
    throw new Error('A particle moved outside the domain.')
  }
  if (!motion.every(Number.isFinite)) {
    throw new Error('The fluid state became nonfinite.')
  }
  if (!motion.every((value, index) => index % 4 !== 2 || Math.abs(value / REST_DENSITY - 1) <= 0.02)) {
    throw new Error('Density exceeded the ±2% limit.')
  }
}
