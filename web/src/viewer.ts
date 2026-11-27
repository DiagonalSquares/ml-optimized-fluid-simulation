import { SCENES, type FluidSolver, type Scene } from './scene'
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
const viewport = requireElement('#fluid-viewport', HTMLElement)
const scenario = requireElement('#scenario', HTMLSelectElement)
const description = requireElement('#scenario-description', HTMLElement)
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
const colors = ['#64d8c8', '#87bfff', '#edcf8b', '#d3defb']
const scenes = Object.values(SCENES)

type Backend =
  | { name: 'WebGPU'; solver: FluidSolver; device: GPUDevice }
  | { name: 'CPU'; solver: FluidSolver }

type Run = {
  backend: Backend
  scene: Scene
  advancing: boolean
}

let shownScene = SCENES.vortex
let active: Run | undefined
let selection = 0
let positions: Float32Array = new Float32Array(0)
let dye = new Uint8Array(0)
let playing = false
let resetting = false
let needsRecovery = false
let gateReleased = false
let request: number | null = null
let previousTime: number | null = null
let remainder = 0
let completedSubsteps = 0

function drawBarriers(width: number, height: number): void {
  const { size, periodic, gate } = shownScene
  context.strokeStyle = '#9eadb4'
  context.lineWidth = 3
  context.beginPath()
  if (!periodic[0]) {
    context.moveTo(1.5, 0)
    context.lineTo(1.5, height)
    context.moveTo(width - 1.5, 0)
    context.lineTo(width - 1.5, height)
  }
  if (!periodic[1]) {
    context.moveTo(0, 1.5)
    context.lineTo(width, 1.5)
    context.moveTo(0, height - 1.5)
    context.lineTo(width, height - 1.5)
  }
  context.stroke()

  if (gate && !gateReleased) {
    const x = gate.x * width / size[0]
    context.strokeStyle = '#f2bf73'
    context.setLineDash([6, 5])
    context.beginPath()
    context.moveTo(x, (1 - gate.height / size[1]) * height)
    context.lineTo(x, height)
    context.stroke()
    context.setLineDash([])
  }
}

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

  const [domainWidth, domainHeight] = shownScene.size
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

  const radius = Math.max(1, shownScene.spacing * width / domainWidth * 0.15)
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
  drawBarriers(width, height)
}

function showPositions(next: Float32Array): void {
  if (next.length !== 2 * shownScene.particleCount || next.some(value => !Number.isFinite(value))) {
    throw new Error('The simulation produced an invalid particle position.')
  }
  positions = next
  clock.textContent = `${(completedSubsteps * shownScene.timeStep).toFixed(2)} s`
  draw()
}

function reset(run: Run): void {
  const { scene, backend } = run
  const initialPositions = backend.solver.reset()
  const [width, height] = scene.size
  dye = new Uint8Array(scene.particleCount)
  for (let i = 0; i < dye.length; i++) {
    const x = initialPositions[i * 2] / width
    const y = initialPositions[i * 2 + 1] / (scene.gate?.height ?? height)
    dye[i] = Math.floor((scene.gate ? y : x + y * 0.25) * colors.length) % colors.length
  }
  completedSubsteps = 0
  previousTime = null
  remainder = 0
  resetting = false
  gateReleased = false
  if (scene.gate || needsRecovery) setPlaying(false)
  needsRecovery = false
  playButton.disabled = false
  showPositions(initialPositions)
}

function dispose(backend: Backend): void {
  backend.solver.destroy()
  if (backend.name === 'WebGPU') backend.device.destroy()
}

function retireActive(): void {
  const previous = active
  active = undefined
  if (previous && !previous.advancing) dispose(previous.backend)
}

function showError(error: unknown): void {
  playing = false
  resetting = false
  retireActive()
  playButton.disabled = true
  resetButton.disabled = true
  playButton.textContent = 'Play'
  status.textContent = error instanceof Error ? error.message : 'The simulation stopped.'
}

function schedule(): void {
  if (request === null && active && !active.advancing && (playing || resetting)) {
    request = requestAnimationFrame(now => {
      request = null
      void frame(now).catch(showError)
    })
  }
}

async function frame(now: number): Promise<void> {
  const run = active
  if (!run) return
  if (resetting) reset(run)
  if (!playing) return

  const { endTime, maxSubsteps, timeStep } = run.scene
  const maxSteps = endTime === null ? Infinity : Math.round(endTime / timeStep)
  if (previousTime !== null) {
    remainder = Math.min(remainder + (now - previousTime) / 1000, maxSubsteps * timeStep)
  }
  previousTime = now
  const steps = Math.min(maxSteps - completedSubsteps, Math.floor(remainder / timeStep))
  if (steps > 0) {
    remainder = Math.max(0, remainder - steps * timeStep)
    run.advancing = true
    try {
      const next = await run.backend.solver.advance(steps)
      if (!resetting && active === run) {
        completedSubsteps += steps
        showPositions(next)
        if (completedSubsteps === maxSteps) {
          needsRecovery = true
          setPlaying(false)
          playButton.disabled = true
          status.textContent = 'Run complete. Reset to run it again.'
        }
      }
    } catch (error) {
      if (active === run && !resetting) {
        needsRecovery = true
        setPlaying(false)
        playButton.disabled = true
        const message = error instanceof Error ? error.message : 'The simulation stopped.'
        status.textContent = `${message} Reset to continue.`
      }
    } finally {
      run.advancing = false
      if (active !== run) dispose(run.backend)
    }
  }
  schedule()
}

function setPlaying(value: boolean): void {
  playing = value
  previousTime = null
  remainder = 0
  playButton.textContent = playing ? 'Pause' : 'Play'
  const name = active?.backend.name
  status.textContent = playing ? `Running on ${name}` : name === 'CPU' ? 'Paused on CPU' : 'Paused'
  if (playing && shownScene.gate && !gateReleased) {
    gateReleased = true
    draw()
  }
  schedule()
}

async function chooseBackend(scene: Scene): Promise<Backend> {
  if (scene.id === 'vortex') {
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
  }
  const { CpuFluidSimulation } = await import('./cpu-fluid')
  return { name: 'CPU', solver: new CpuFluidSimulation(scene) }
}

async function load(scene: Scene, autoplay: boolean): Promise<void> {
  const ticket = ++selection
  retireActive()
  if (request !== null) {
    cancelAnimationFrame(request)
    request = null
  }
  shownScene = scene
  playing = false
  resetting = false
  needsRecovery = false
  positions = new Float32Array(0)
  gateReleased = false
  description.textContent = scene.description
  canvas.setAttribute('aria-label', `Live particle positions in ${scene.name}`)
  viewport.style.setProperty('--scene-ratio', String(scene.size[0] / scene.size[1]))
  clock.textContent = '0.00 s'
  playButton.textContent = 'Play'
  playButton.disabled = true
  resetButton.disabled = true
  status.textContent = 'Loading scenario…'
  draw()

  try {
    const backend = await chooseBackend(scene)
    if (ticket !== selection) {
      dispose(backend)
      return
    }
    const run = { scene, backend, advancing: false }
    active = run
    if (backend.name === 'WebGPU') {
      void backend.device.lost.then(() => {
        if (active === run) showError(new Error('The GPU connection was lost. Choose a scenario to restart.'))
      })
    }
    reset(run)
    resetButton.disabled = false
    setPlaying(autoplay && !scene.gate)
  } catch (error) {
    if (ticket === selection) showError(error)
  }
}

for (const scene of scenes) {
  scenario.add(new Option(scene.name, scene.id))
}
scenario.value = shownScene.id
scenario.addEventListener('change', () => {
  const scene = scenes.find(scene => scene.id === scenario.value)
  if (scene) void load(scene, false)
})
playButton.addEventListener('click', () => setPlaying(!playing))
resetButton.addEventListener('click', () => {
  resetting = true
  if (shownScene.gate) setPlaying(false)
  schedule()
})
new ResizeObserver(draw).observe(canvas)
window.addEventListener('pagehide', event => {
  if (event.persisted) return
  selection++
  retireActive()
})
void load(shownScene, !window.matchMedia('(prefers-reduced-motion: reduce)').matches)
