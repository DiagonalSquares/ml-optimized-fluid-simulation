export const DOMAIN_SIZE = Object.freeze([4, 2] as const)
export const TIME_STEP = 1 / 600
export const SPACING = 0.125
const COLUMNS = DOMAIN_SIZE[0] / SPACING
const ROWS = DOMAIN_SIZE[1] / SPACING
export const PARTICLE_COUNT = COLUMNS * ROWS

export const REST_DENSITY = 1_000
export const SOUND_SPEED = 20
export const SMOOTHING = 1.5 * SPACING
export const MASS = REST_DENSITY * SPACING ** 2
export const VISCOSITY = 0.02
export const DIFFUSION = 0.1
export const ARTIFICIAL_VISCOSITY = 0.03
export const MAX_SUBSTEPS = 8

export interface FluidSolver {
  reset(): Float32Array
  advance(substeps: number): Promise<Float32Array>
  destroy(): void
}

export function initialState(): { positions: Float32Array<ArrayBuffer>; motion: Float32Array<ArrayBuffer> } {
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

export function validateState(
  positions: Float32Array | Float64Array,
  motion: Float32Array | Float64Array,
): void {
  if (!positions.every((value, index) => value >= 0 && value <= DOMAIN_SIZE[index % 2])
    || !motion.every((value, index) => Number.isFinite(value)
      && (index % 4 !== 2 || Math.abs(value / REST_DENSITY - 1) <= 0.02))) {
    throw new Error('The fluid moved outside its numerical limits.')
  }
}
