import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const dist = fileURLToPath(new URL('../dist/', import.meta.url))
const read = (path) => readFileSync(join(dist, path))
const files = readdirSync(dist, { recursive: true, withFileTypes: true })
const limit = 25 * 1024 * 1024
for (const entry of files.filter((item) => item.isFile())) {
  assert(statSync(join(entry.parentPath, entry.name)).size < limit, entry.name + ' exceeds the asset budget')
}
assert(read('index.html').toString().includes('content="noindex, nofollow"'))
assert.match(read('_headers').toString(), /^\/\*\r?\n\s+X-Robots-Tag: noindex, nofollow/m)
const notices = [
  'README.txt', 'SegPilot-Apache-2.0.txt', 'React-MIT.txt', 'ONNX-Runtime-MIT.txt',
  'ONNX-Runtime-ThirdPartyNotices.txt', 'Emscripten-LICENSE.txt', 'musl-COPYRIGHT.txt',
  'ONNX-NOTICE.txt', 'protobuf-utf8-range-MIT.txt', 'RE2-rune-notice.txt',
]
for (const notice of notices) {
  assert(read('licenses/' + notice).length > 0, 'Missing distribution notice ' + notice)
}
const manifest = JSON.parse(read('models/manifest.json'))
const expected = Object.values(manifest.models)
assert.equal(expected.length, 16)
for (const model of expected) {
  const relativePath = 'models/' + model.file
  assert(existsSync(join(dist, relativePath)),
    `Missing ${relativePath}. See docs/INFRA_HANDOVER.md to install the verified ONNX exports.`)
  const bytes = read(relativePath)
  assert.equal(bytes.length, model.bytes, model.file)
  assert.equal(createHash('sha256').update(bytes).digest('hex'), model.sha256, model.file)
}
assert.deepEqual(
  readdirSync(join(dist, 'models')).filter((file) => file.endsWith('.onnx')).sort(),
  expected.map((model) => model.file).sort(),
)
const wasm = files.filter((entry) => entry.name.endsWith('.wasm'))
assert.equal(wasm.length, 1)
assert(wasm[0].name.startsWith('ort-wasm-simd-threaded-'))
const js = files.filter((entry) => entry.name.endsWith('.js'))
assert(js.every((entry) => !readFileSync(join(entry.parentPath, entry.name), 'utf8')
  .includes('Simulated model load failure.')))
console.log(`Verified 16 byte-exact models, one ${statSync(join(wasm[0].parentPath, wasm[0].name)).size}-byte WASM runtime, and noindex.`)
