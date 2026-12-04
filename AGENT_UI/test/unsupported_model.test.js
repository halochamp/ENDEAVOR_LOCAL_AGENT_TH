const test = require('node:test')
const assert = require('node:assert')
const fs = require('node:fs')
const path = require('node:path')
const { modelServerStatusText } = require('../ui/lib/format')

const renderer = fs.readFileSync(path.join(__dirname, '..', 'ui', 'renderer.js'), 'utf8')
const html = fs.readFileSync(path.join(__dirname, '..', 'ui', 'index.html'), 'utf8')

test('status text names a server model that TH does not support', () => {
  const text = modelServerStatusText({
    state: 'unsupported_model', healthy: false, loaded_model: 'x/Qwen3.5-9B',
    error: 'server ใช้ Qwen3.5-9B ที่ TH ไม่รองรับ',
  })
  assert.strictEqual(text, '⚠ server ใช้ Qwen3.5-9B ที่ TH ไม่รองรับ')
  assert.match(modelServerStatusText({ state: 'unsupported_model' }), /TH ไม่รองรับ/)  // even without a message
})

test('header shows the server model with a warning and the chat gets one clear message', () => {
  assert.match(renderer, /ev\.unsupported_model \? String\(ev\.loaded_model/)
  assert.match(renderer, /el\.classList\.toggle\('warn', !!unsupportedServerModel\)/)
  assert.match(renderer, /server ใช้ \$\{name\} ที่ TH ไม่รองรับ/)
  assert.match(renderer, /if \(bad !== unsupportedServerModel\)/)        // one message per change, not one per poll
  assert.match(html, /\.h-model\.warn \{[^}]*var\(--red\)/)
  assert.match(renderer, /'unsupported_model'\]\.includes/)             // the status dot turns red too
})

test('the model server state is requested on connect and re-checked in the background, not only in Settings', () => {
  const open = renderer.slice(renderer.indexOf("ws.addEventListener('open'"), renderer.indexOf("if (activePanel === 'settings') {"))
  assert.match(open, /wsSend\(\{ type: 'get_model_server_status' \}\)/)
  assert.match(open, /backgroundModelStatusTimer = setInterval\(/)
})
