import { CpuFluidSimulation } from '../src/cpu-fluid'
import { SCENES, type Scene } from '../src/scene'

const channelReference = [
  [0, 0.020791739166439692, 0.020000042145171384],
  [14, 0.5807917391664399, 0.020000042145171395],
  [60, 0.02350044936707136, 0.09999977028712749],
  [149, 1.185580377919862, 0.1799996627052245],
]

const damReference = [
  [0, 0.025485463385252587, 0.015086617073560992],
  [14, 1.6654205204831274, 0.0319871870079659],
  [60, 0.021884423826622437, 0.1186251871299778],
  [149, 1.0709026479331516, 0.10571860491899351],
]

async function checkReference(scene: Scene, duration: number, reference: number[][]): Promise<string> {
  const simulation = new CpuFluidSimulation(scene)
  try {
    let positions = simulation.reset()
    if (positions.length !== scene.particleCount * 2) {
      throw new Error(`${scene.name} loaded the wrong number of particles.`)
    }
    const gate = scene.gate
    if (gate && !positions.every((value, index) =>
      value < (index % 2 === 0 ? gate.x : gate.height),
    )) {
      throw new Error('The initial water column extends past the dam gate.')
    }
    for (let remaining = Math.round(duration / scene.timeStep); remaining > 0;) {
      const substeps = Math.min(remaining, scene.maxSubsteps)
      positions = await simulation.advance(substeps)
      remaining -= substeps
    }
    const error = Math.max(...reference.map(([id, x, y]) =>
      Math.hypot(positions[2 * id] - x, positions[2 * id + 1] - y),
    ))
    if (!(error <= 0.001)) {
      throw new Error(`${scene.name} differs from the Rust fixture by ${error} m.`)
    }
    if (scene.gate && !(Math.max(...positions.filter((_, index) => index % 2 === 0)) > 1.65)) {
      throw new Error('The released water did not reach the expected part of the wide tank.')
    }
    return `${scene.name} at ${duration} s matched the Rust fixture within ${error.toExponential(3)} m.`
  } finally {
    simulation.destroy()
  }
}

async function checkWallImpact(): Promise<string> {
  const scene = SCENES['dam-wall']
  const simulation = new CpuFluidSimulation(scene)
  try {
    let completed = 0
    for (; completed * scene.timeStep < 0.5; completed += 16) {
      try {
        await simulation.advance(16)
      } catch (error) {
        if (error instanceof Error && error.message.includes('Density') && completed * scene.timeStep > 0.29
          && completed * scene.timeStep < 0.32) {
          return `Short tank stopped at the expected density guard after ${(completed * scene.timeStep).toFixed(3)} s.`
        }
        throw error
      }
    }
    throw new Error('The short tank should reach the density guard.')
  } finally {
    simulation.destroy()
  }
}

async function verify(output: HTMLElement): Promise<void> {
  const results = [
    await checkReference(SCENES.channel, 0.05, channelReference),
    await checkReference(SCENES.dam, 0.5, damReference),
    await checkWallImpact(),
  ]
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
