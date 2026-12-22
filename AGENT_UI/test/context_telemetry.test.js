const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')

const source = fs.readFileSync(path.join(__dirname, '..', 'ui', 'renderer.js'), 'utf8')

test('system telemetry updates context bar independently of response completion', () => {
  const nodes = Object.fromEntries(
    ['telemetry-text', 'ctx-pct', 'ctx-graph', 'ctx-tokens', 'ctx-compact-percent'].map(id => [id, { textContent: '', className: '', children: [{ style: {} }, { style: {} }, { style: {} }] }]),
  )
  const context = {
    document: { getElementById: id => nodes[id] },
    systemTelemetryText: () => 'host metrics',
  }
  const telemetryFn = source.slice(source.indexOf('function applySystemTelemetry'), source.indexOf('function setPhase'))
  const ctxFn = source.slice(source.indexOf('let ctxStatic'), source.indexOf('function _setPdfBusy'))
  vm.runInNewContext(telemetryFn + ctxFn, context)

  assert.match(source, /case 'system_telemetry':\s*applySystemTelemetry\(ev\)/)
  context.applySystemTelemetry({ ctx_tokens: 25, ctx_max_tokens: 100 })
  assert.equal(nodes['ctx-pct'].textContent, '25%')
  assert.equal(nodes['ctx-tokens'].textContent, '25 / 100 token')

  context.applySystemTelemetry({ ctx_tokens: 25, ctx_max_tokens: 100, ctx_system_tokens: 4, ctx_tool_tokens: 7 })
  const widths = () => nodes['ctx-graph'].children.map(c => c.style.width).join(' ')
  assert.equal(widths(), '4% 7% 14%', 'system, tools, conversation')
  context.applySystemTelemetry({ ctx_tokens: 75, ctx_max_tokens: 100 })
  assert.equal(widths(), '4% 7% 64%', 'a frame without the split keeps the last one')
  assert.equal(nodes['ctx-pct'].textContent, '75%')
  context.applySystemTelemetry({ ctx_tokens: 0, ctx_max_tokens: 100 })
  assert.equal(nodes['ctx-pct'].textContent, '0%')
  context.applySystemTelemetry({ ctx_tokens: 0, ctx_max_tokens: 100 })
  assert.equal(nodes['ctx-pct'].textContent, '0%')
  assert.equal(nodes['telemetry-text'].textContent, 'host metrics')
})

test('compact point: follows the agent, is not moved while the list is open, and sends the choice', () => {
  const select = { value: '50', blur() { if (context.document.activeElement === select) context.document.activeElement = null } }
  const sent = []
  const context = {
    document: { activeElement: null, getElementById: id => (id === 'ctx-compact-percent' ? select : null) },
    wsSend: msg => { sent.push(msg); return true }, addSystem() {},
  }
  vm.runInNewContext(source.slice(source.indexOf('function renderCompactPercent'), source.indexOf('function _setPdfBusy')), context)
  context.renderCompactPercent(70)
  assert.equal(select.value, '70')
  context.renderCompactPercent(undefined)
  assert.equal(select.value, '70')
  context.document.activeElement = select
  context.renderCompactPercent(50)
  assert.equal(select.value, '70')
  select.value = '40'
  context.setCompactPercent(select)
  assert.equal(JSON.stringify(sent), JSON.stringify([{ type: 'set_compact_percent', percent: 40 }]))
  assert.match(source, /compactPercent\.addEventListener\('change', \(\) => setCompactPercent\(compactPercent\)\)/)
})
