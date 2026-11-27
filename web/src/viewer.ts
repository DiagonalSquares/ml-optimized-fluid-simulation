import { DOMAIN_SIZE, MAX_SUBSTEPS, PARTICLE_COUNT, TIME_STEP, type FluidSolver } from './scene'
import { FluidSimulation } from './sim'
import './viewer.css'

function requireElement<T extends Element>(selector: string, type: new () => T): T {
  const element = document.querySelector(selector)
  if (!(element instanceof type)) {
    throw new Error(`The fluid viewer is missing ${selector}.`)
  }
  return element
}

const canvas = requireElement('#fluid-canvas', HTMLCanvasElement)
const playButton = requireElement('#toggle-playback', HTMLButtonElement)
const resetButton = requireElement('#reset', HTMLButtonElement)
const clock = requireElement('#simulation-time', HTMLOutputElement)
const status = requireElement('#simulation-status', HTMLElement)

function canvasContext(): CanvasRenderingContext2D {
  const context = canvas.getContext('2d')
  if (!context) {
    status.textContent = 'Canvas 2D is unavailable in this browser.'
    throw new Error('Canvas 2D is unavailable.')
  }
  return context
}

const context = canvasContext()
const [domainWidth, domainHeight] = DOMAIN_SIZE
const colors = ['#64d8c8', '#87bfff', '#edcf8b', '#d3defb']
const dye = new Uint8Array(PARTICLE_COUNT)
type Backend =
  | { name: 'WebGPU'; solver: FluidSolver; device: GPUDevice }
  | { name: 'CPU'; solver: FluidSolver }

let simulation: FluidSolver | undefined
let backendName: Backend['name'] = 'WebGPU'
let positions: Float32Array = new Float32Array(0)
let playing = false
let resetting = false
let needsRecovery = false
let advancing = false
let request: number | null = null
let previousTime: number | null = null
let remainder = 0
let completedSubsteps = 0

function draw(): void {
  const { width, height } = canvas.getBoundingClientRect()
  if (width === 0 || height === 0) return

  const scale = Math.min(window.devicePixelRatio || 1, 2)
  const pixelWidth = Math.max(1, Math.round(width * scale))
  const pixelHeight = Math.max(1, Math.round(height * scale))
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth
    canvas.height = pixelHeight
  }

  context.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0)
  context.fillStyle = '#10262c'
  context.fillRect(0, 0, width, height)
  context.strokeStyle = '#27424b'
  context.lineWidth = 1
  context.beginPath()
  for (let x = 1; x < domainWidth; x++) {
    const column = x * width / domainWidth
    context.moveTo(column, 0)
    context.lineTo(column, height)
  }
  for (let y = 1; y < domainHeight; y++) {
    const row = y * height / domainHeight
    context.moveTo(0, row)
    context.lineTo(width, row)
  }
  context.stroke()

  const radius = Math.max(1, Math.sqrt(width * height / PARTICLE_COUNT) * 0.15)
  for (let group = 0; group < colors.length; group++) {
    context.fillStyle = colors[group]
    context.beginPath()
    for (let i = 0; i < positions.length / 2; i++) {
      if (dye[i] !== group) continue
      const x = positions[i * 2] * width / domainWidth
      const y = (1 - positions[i * 2 + 1] / domainHeight) * height
      context.moveTo(x + radius, y)
      context.arc(x, y, radius, 0, 2 * Math.PI)
    }
    context.fill()
  }
}

function showPositions(next: Float32Array, steps: number): void {
  if (next.length !== 2 * PARTICLE_COUNT || next.some(value => !Number.isFinite(value))) {
    throw new Error('The simulation produced an invalid particle position.')
  }
  positions = next
  clock.textContent = `${(steps * TIME_STEP).toFixed(2)} s`
  draw()
}

function reset(solver: FluidSolver): void {
  const initialPositions = solver.reset()
  for (let i = 0; i < dye.length; i++) {
    const x = initialPositions[i * 2] / domainWidth
    const y = initialPositions[i * 2 + 1] / domainHeight
    dye[i] = Math.floor((x + y * 0.25) * colors.length) % colors.length
  }
  completedSubsteps = 0
  previousTime = null
  remainder = 0
  resetting = false
  showPositions(initialPositions, completedSubsteps)
  if (needsRecovery) {
    needsRecovery = false
    playButton.disabled = false
    setPlaying(false)
  }
}

function showError(error: unknown): void {
  playing = false
  resetting = false
  simulation = undefined
  playButton.disabled = true
  resetButton.disabled = true
  playButton.textContent = 'Play'
  status.textContent = error instanceof Error ? error.message : 'The simulation stopped.'
}

function schedule(): void {
  if (request === null && !advancing && (playing || resetting)) {
    request = requestAnimationFrame(now => {
      request = null
      void frame(now).catch(showError)
    })
  }
}

async function frame(now: number): Promise<void> {
  const solver = simulation
  if (!solver) return
  if (resetting) reset(solver)
  if (!playing) return

  if (previousTime !== null) {
    remainder = Math.min(remainder + (now - previousTime) / 1000, MAX_SUBSTEPS * TIME_STEP)
  }
  previousTime = now
  const steps = Math.min(MAX_SUBSTEPS, Math.floor(remainder / TIME_STEP))
  if (steps > 0) {
    remainder = Math.max(0, remainder - steps * TIME_STEP)
    advancing = true
    try {
      const next = await solver.advance(steps)
      completedSubsteps += steps
      if (!resetting && simulation === solver) showPositions(next, completedSubsteps)
    } catch (error) {
      if (simulation === solver) {
        needsRecovery = true
        setPlaying(false)
        playButton.disabled = true
        const message = error instanceof Error ? error.message : 'The simulation stopped.'
        status.textContent = `${message} Reset to continue.`
      }
    } finally {
      advancing = false
    }
  }
  schedule()
}

function setPlaying(value: boolean): void {
  playing = value
  previousTime = null
  remainder = 0
  playButton.textContent = playing ? 'Pause' : 'Play'
  status.textContent = playing ? `Running on ${backendName}` : backendName === 'CPU' ? 'Paused on CPU' : 'Paused'
  schedule()
}

playButton.addEventListener('click', () => setPlaying(!playing))
resetButton.addEventListener('click', () => {
  resetting = true
  schedule()
})

new ResizeObserver(draw).observe(canvas)

async function chooseBackend(): Promise<Backend> {
  let device: GPUDevice | undefined
  try {
    const adapter = await navigator.gpu?.requestAdapter()
    if (adapter) {
      device = await adapter.requestDevice()
      const solver = await FluidSimulation.create(device)
      return { name: 'WebGPU', solver, device }
    }
  } catch {
    device?.destroy()
  }
  const { CpuFluidSimulation } = await import('./cpu-fluid')
  return { name: 'CPU', solver: new CpuFluidSimulation() }
}

async function start(): Promise<void> {
  const backend = await chooseBackend()
  const { solver } = backend
  simulation = solver
  backendName = backend.name
  if (backend.name === 'WebGPU') {
    const { device } = backend
    void device.lost.then(() => {
      if (simulation === solver) {
        showError(new Error('The GPU connection was lost. Reload to restart.'))
      }
    })
  }
  reset(solver)
  playButton.disabled = false
  resetButton.disabled = false
  setPlaying(!window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  window.addEventListener('pagehide', event => {
    if (event.persisted) return
    simulation = undefined
    solver.destroy()
    if (backend.name === 'WebGPU') backend.device.destroy()
  })
}

void start().catch(showError)
