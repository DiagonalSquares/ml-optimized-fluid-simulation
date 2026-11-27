import { CpuFluidSimulation } from '../src/cpu-fluid'
import { PARTICLE_COUNT, TIME_STEP, type FluidSolver } from '../src/scene'
import { FluidSimulation } from '../src/sim'

const rustReferenceAtHalfSecond = [
  [0, 0.13192165562471198, 0.03227383167730071],
  [7, 0.9677261683226983, 0.13192165562470964],
  [15, 1.8680783443752935, 0.032273831677300385],
  [72, 1.053499691381836, 0.5449494047923118],
  [300, 1.7380854039660787, 1.268727752724975],
  [511, 3.868078344375287, 1.9677261683226992],
]

async function checkSimulation(simulation: FluidSolver, label: string): Promise<string> {
  try {
    const initial = simulation.reset()
    const first = await simulation.advance(1)
    if (first.length !== PARTICLE_COUNT * 2 || first[0] <= initial[0] || first[1] >= initial[1]) {
      throw new Error(`${label} did not move the lower-left particle as expected.`)
    }
    let positions = first
    for (let step = 1; step < 300;) {
      const count = Math.min(8, 300 - step)
      positions = await simulation.advance(count)
      step += count
    }
    const maxError = Math.max(...rustReferenceAtHalfSecond.map(([id, x, y]) =>
      Math.hypot(positions[2 * id] - x, positions[2 * id + 1] - y),
    ))
    if (!(maxError <= 0.001)) {
      throw new Error(`${label} position error after ${300 * TIME_STEP} s was ${maxError} m.`)
    }
    simulation.reset()
    const replay = await simulation.advance(1)
    if (first.some((value, index) => !Object.is(replay[index], value))) {
      throw new Error(`${label} did not reproduce the first step after reset.`)
    }
    return `${label} advance, Rust comparison, and reset passed. Maximum sampled error ${maxError.toExponential(3)} m.`
  } finally {
    simulation.destroy()
  }
}

async function verify(output: HTMLElement): Promise<void> {
  const results = [await checkSimulation(new CpuFluidSimulation(), 'CPU')]
  const adapter = await navigator.gpu?.requestAdapter()
  if (adapter) {
    const device = await adapter.requestDevice()
    const errors: string[] = []
    device.addEventListener('uncapturederror', event => errors.push(event.error.message))
    try {
      results.push(await checkSimulation(await FluidSimulation.create(device), 'WebGPU'))
      await device.queue.onSubmittedWorkDone()
      if (errors.length > 0) {
        throw new Error(errors.join('\n'))
      }
      results.push(`Adapter ${adapter.info.vendor} ${adapter.info.architecture}.`)
    } finally {
      device.destroy()
    }
  } else {
    results.push('WebGPU is unavailable in this browser.')
  }
  output.dataset.status = 'passed'
  output.textContent = results.join('\n')
}

const output = document.getElementById('result')
if (!output) {
  throw new Error('Missing test result element')
}
verify(output).catch(error => {
  output.dataset.status = 'failed'
  output.textContent = error instanceof Error ? error.message : String(error)
})
