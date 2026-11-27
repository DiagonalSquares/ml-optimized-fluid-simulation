import { GpuGrid, type GridOptions } from '../src/main'

const INVALID = 0xffffffff
type Point = readonly [number, number]
type Pair = [number, number]
type Geometry = Pick<GridOptions, 'size' | 'periodic' | 'radius'>

function equal<T>(actual: T, expected: T, label: string): void {
  if (!Object.is(actual, expected)) {
    throw new Error(`${label}: expected ${expected}, got ${actual}`)
  }
}

function sameBuffer(actual: Uint32Array, expected: Uint32Array, label: string): void {
  equal(actual.length, expected.length, `${label} length`)
  for (let index = 0; index < actual.length; index++) {
    equal(actual[index], expected[index], `${label}[${index}]`)
  }
}

function referenceKey(point: Point, geometry: Geometry, dimensions: Point): number {
  const cells = point.map((value, axis) => {
    const extent = Math.fround(geometry.size[axis])
    const periodic = geometry.periodic[axis]
    if (!Number.isFinite(value) || value < (periodic ? -extent : 0) || value > (periodic ? 2 * extent : extent)) {
      return -1
    }
    const normalized = periodic ? ((value % extent) + extent) % extent : value
    const width = Math.fround(extent / dimensions[axis])
    return Math.min(dimensions[axis] - 1, Math.floor(Math.fround(Math.fround(normalized) / width)))
  })
  return cells.includes(-1) ? INVALID : cells[0] + cells[1] * dimensions[0]
}

function closeCells(a: number, b: number, dimensions: Point, periodic: Geometry['periodic']): boolean {
  const x = Math.abs(a % dimensions[0] - b % dimensions[0])
  const y = Math.abs(Math.floor(a / dimensions[0]) - Math.floor(b / dimensions[0]))
  return (x <= 1 || (periodic[0] && x === dimensions[0] - 1))
    && (y <= 1 || (periodic[1] && y === dimensions[1] - 1))
}

function minimumDistance(a: Point, b: Point, geometry: Geometry): number {
  const delta = a.map((value, axis) => {
    const distance = value - b[axis]
    const length = Math.fround(geometry.size[axis])
    return geometry.periodic[axis] ? distance - Math.round(distance / length) * length : distance
  })
  return Math.hypot(delta[0], delta[1])
}

function check(
  positions: Float32Array,
  geometry: Geometry,
  dimensions: Point,
  pairs: Uint32Array,
  ranges: Uint32Array,
  counts: Uint32Array,
  verifyCompleteness: boolean,
): void {
  const points: Point[] = Array.from({ length: positions.length / 2 }, (_, i) => [positions[2 * i], positions[2 * i + 1]])
  const keys = points.map(point => referenceKey(point, geometry, dimensions))
  const expectedPairs: Pair[] = keys.map((key, id) => [key, id])
  expectedPairs.sort(([a, i], [b, j]) => a - b || i - j)
  const packedPairs = new Uint32Array(pairs.length).fill(INVALID)
  packedPairs.set(expectedPairs.flat())
  sameBuffer(pairs, packedPairs, 'Sorted pairs')

  const expectedRanges = new Uint32Array(ranges.length)
  for (const [index, [key]] of expectedPairs.entries()) {
    if (key === INVALID) {
      break
    }
    if (expectedPairs[index - 1]?.[0] !== key) {
      expectedRanges[key * 2] = index
    }
    expectedRanges[key * 2 + 1] = index + 1
  }
  sameBuffer(ranges, expectedRanges, 'Cell ranges')

  const occupied: number[] = []
  for (let key = 0; key < ranges.length / 2; key++) {
    if (expectedRanges[key * 2 + 1] > expectedRanges[key * 2]) {
      occupied.push(key)
    }
  }
  const totals = new Map(occupied.map(key => [key, occupied.reduce((sum, other) => {
    return closeCells(key, other, dimensions, geometry.periodic)
      ? sum + expectedRanges[other * 2 + 1] - expectedRanges[other * 2]
      : sum
  }, -1)]))
  const expectedCounts = new Uint32Array(counts.length)
  expectedCounts.set(keys.map(key => totals.get(key) ?? 0))
  sameBuffer(counts, expectedCounts, 'Candidate counts')

  if (verifyCompleteness) {
    for (const [i, point] of points.entries()) {
      if (keys[i] === INVALID) {
        continue
      }
      for (let j = i + 1; j < points.length; j++) {
        if (keys[j] !== INVALID && minimumDistance(point, points[j], geometry) < geometry.radius) {
          equal(closeCells(keys[i], keys[j], dimensions, geometry.periodic), true, `Missing candidate ${i},${j}`)
        }
      }
    }
  }
}

function seededPoints(count: number, geometry: Geometry): Point[] {
  let state = 0xbadcafe
  const next = () => {
    state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0
    return state / 2 ** 32
  }
  return Array.from({ length: count }, (_, index) => {
    if (index % 11 === 0) {
      return [0.0625, 0.0625]
    }
    return [next() * geometry.size[0], next() * geometry.size[1]]
  })
}

async function exercise(device: GPUDevice, geometry: Geometry, frames: readonly (readonly Point[])[]): Promise<void> {
  const particleCount = frames[0].length
  const grid = await GpuGrid.create(device, { ...geometry, particleCount })
  const positions = device.createBuffer({
    size: Math.max(1, particleCount) * 8,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })
  const buffers = [grid.sortedPairs, grid.cellRanges, grid.candidateCounts]
  const bytes = buffers.reduce((sum, buffer) => sum + buffer.size, 0)
  const readback = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  try {
    for (const frame of frames) {
      equal(frame.length, particleCount, 'Particle count')
      const data = Float32Array.from(frame.flat())
      if (data.length > 0) {
        device.queue.writeBuffer(positions, 0, data)
      }
      const encoder = device.createCommandEncoder()
      grid.encode(encoder, positions, { countCandidates: true })
      let offset = 0
      for (const buffer of buffers) {
        encoder.copyBufferToBuffer(buffer, 0, readback, offset, buffer.size)
        offset += buffer.size
      }
      device.queue.submit([encoder.finish()])
      await readback.mapAsync(GPUMapMode.READ)
      try {
        const output = readback.getMappedRange()
        const pairs = new Uint32Array(output, 0, buffers[0].size / 4)
        const ranges = new Uint32Array(output, buffers[0].size, buffers[1].size / 4)
        const counts = new Uint32Array(output, buffers[0].size + buffers[1].size, buffers[2].size / 4)
        check(data, geometry, grid.dimensions, pairs, ranges, counts, particleCount <= 513)
      } finally {
        readback.unmap()
      }
    }
  } finally {
    readback.destroy()
    positions.destroy()
    grid.destroy()
  }
}

async function run(result: HTMLElement): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) {
    result.dataset.status = 'unsupported'
    result.textContent = 'No WebGPU adapter is available.'
    return
  }
  const device = await adapter.requestDevice()
  const errors: string[] = []
  device.addEventListener('uncapturederror', event => errors.push(event.error.message))
  const normal: Geometry = { size: [4, 2], periodic: [true, false], radius: 0.24 }
  const cases: readonly { geometry: Geometry; frames: readonly (readonly Point[])[] }[] = [
    { geometry: normal, frames: [[]] },
    { geometry: normal, frames: [[[0.0625, 0.0625]], [[3.5, 1.75]]] },
    { geometry: normal, frames: [[[0, 0], [4, 2], [-4, 0], [8, 2], [-0.0625, 0.25], [3.99, 0.25], [1.25, 0.5], [NaN, 0], [0, Infinity], [0, -1], [-4.5, 0]]] },
    { geometry: { size: [0.5, 0.25], periodic: [true, true], radius: 0.24 }, frames: [[[0, 0], [0.49, 0.24], [0.25, 0.1]]] },
    { geometry: normal, frames: [seededPoints(513, normal), Array.from({ length: 513 }, () => [3.5, 1.75])] },
    { geometry: { ...normal, periodic: [false, false] }, frames: [seededPoints(4_097, normal)] },
    { geometry: { size: [1_024, 0.5], periodic: [true, false], radius: 0.24 }, frames: [[[0.05, 0.125], [1_023.9, 0.125], [1_023.999, 0.125], [500.249, 0.125], [500.488, 0.125]]] },
  ]
  try {
    for (const { geometry, frames } of cases) {
      await exercise(device, geometry, frames)
    }
    await device.queue.onSubmittedWorkDone()
    equal(errors.join('\n'), '', 'WebGPU validation errors')
    result.dataset.status = 'passed'
    result.textContent = `${cases.length} WebGPU grid cases passed. Adapter ${adapter.info.vendor} ${adapter.info.architecture}. Software fallback ${adapter.info.isFallbackAdapter}.`
  } finally {
    device.destroy()
  }
}

const output = document.getElementById('result')
if (!output) {
  throw new Error('Missing test result element')
}
run(output).catch(error => {
  output.dataset.status = 'failed'
  output.textContent = error instanceof Error ? (error.stack ?? error.message) : String(error)
})
