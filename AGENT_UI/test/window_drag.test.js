// Moving the window by its top bar: WKWebView ignores Electron's -webkit-app-region, so ui/bridge.js asks the Rust core.
const test = require('node:test')
const assert = require('node:assert')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const { ROOT, rust } = require('./shell_sources')

function load() {
  const calls = [], on = {}
  const document = { addEventListener: (type, fn) => { (on[type] = on[type] || []).push(fn) } }
  const window = { __TAURI__: { core: { invoke: async name => { calls.push(name) } }, event: { listen() {} } } }
  vm.runInNewContext(fs.readFileSync(path.join(ROOT, 'ui', 'bridge.js'), 'utf8'), { window, document })
  const fire = (type, where, o = {}) => {
    // `where`: which of the two selector groups (the bar, a control) the target is inside
    const target = { closest: sel => (sel.includes('#header') ? where.bar : sel.includes('button') ? where.control : false) ? {} : null }
    const e = { button: 0, detail: 1, clientX: 5, clientY: 5, target, prevented: false, preventDefault() { this.prevented = true }, ...o }
    for (const fn of on[type] || []) fn(e)
    return e
  }
  return { calls, fire }
}

test('holding the top bar moves the window and selects no text', () => {
  const { calls, fire } = load()
  assert.equal(fire('mousedown', { bar: true }).prevented, true)
  assert.deepEqual(calls, ['start_window_drag'])
})

test('buttons on the bar, the rest of the page and other mouse buttons do not move it', () => {
  const { calls, fire } = load()
  assert.equal(fire('mousedown', { bar: true, control: true }).prevented, false)
  assert.equal(fire('mousedown', {}).prevented, false)
  fire('mousedown', { bar: true }, { button: 2 })
  assert.deepEqual(calls, [])
})

test('a double click zooms, unless the mouse moved before the button came up', () => {
  const { calls, fire } = load()
  fire('mousedown', { bar: true }, { detail: 2 })
  fire('mouseup', { bar: true }, { detail: 2 })
  assert.deepEqual(calls, ['toggle_window_zoom'])
  fire('mousedown', { bar: true }, { detail: 2 })
  fire('mouseup', { bar: true }, { detail: 2, clientX: 40 })
  fire('mouseup', { bar: true })
  assert.deepEqual(calls, ['toggle_window_zoom'])
})

test('the page relies on no Electron drag CSS, and the core really starts the drag', () => {
  assert.doesNotMatch(fs.readFileSync(path.join(ROOT, 'ui', 'index.html'), 'utf8'), /app-region/)
  assert.match(rust, /\.start_dragging\(\)/)
})
