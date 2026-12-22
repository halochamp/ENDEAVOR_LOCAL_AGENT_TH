// tools/models.py (the Model page backend) against an empty Hugging Face cache and an unreachable endpoint.
// Offline, one `list` once took over 5 minutes (huggingface_hub retries) while the page polls every 3 s, so the page froze
// and python processes piled up on any Mac that is offline and missing a model.
const assert = require('node:assert/strict')
const { spawnSync } = require('node:child_process')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const test = require('node:test')

const ROOT = path.join(__dirname, '..')
const script = path.join(ROOT, 'tools', 'models.py')

// The app runs models.py with the agent's `mlx` python (it has huggingface_hub). A bare python3 without it fails fast and
// would hide the slow offline path, so this test needs that python (set MLX_PYTHON, or run it from the activated mlx env).
const PY = process.env.MLX_PYTHON || 'python3'
const hasHub = spawnSync(PY, ['-c', 'import huggingface_hub'], { encoding: 'utf8' }).status === 0

const NEEDS = 'needs the mlx python (huggingface_hub): set MLX_PYTHON'

function list(env, ...extra) {
  const t0 = Date.now()
  const r = spawnSync(PY, [script, 'list', ...extra], { env: { ...process.env, ...env }, encoding: 'utf8', timeout: 60_000 })
  return { ms: Date.now() - t0, out: r.stdout ? JSON.parse(r.stdout.trim().split('\n').pop()) : null, status: r.status, signal: r.signal }
}

test('offline with nothing downloaded: a plain list never touches the network; --check answers within seconds', { skip: !hasHub && NEEDS }, () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agentth-models-'))
  const env = { HUGGINGFACE_HUB_CACHE: path.join(tmp, 'hf'), HF_ENDPOINT: 'http://10.255.255.1', AGENT_TH_UI_STATE: path.join(tmp, 'state') }
  fs.mkdirSync(env.HUGGINGFACE_HUB_CACHE)
  const plain = list(env)
  assert.equal(plain.signal, null, 'not killed by the 60 s guard')
  assert.ok(plain.out && plain.out.ok, 'answers')
  assert.ok(plain.out.models.every(m => m.state === 'missing'), 'nothing is downloaded')
  assert.equal(plain.out.models.length, 4, 'one row per model, not per slot')
  assert.ok(plain.ms < 3_000, `plain list took ${plain.ms} ms (the network is asked only on open / Refresh)`)
  const checked = list(env, '--check')
  assert.ok(checked.out && checked.out.ok)
  assert.ok(checked.ms < 12_000, `list --check took ${checked.ms} ms (one 5 s attempt, then the rest are skipped)`)
  fs.rmSync(tmp, { recursive: true, force: true })
})

test('the Model page asks once on open and on Refresh; it polls only while something downloads', () => {
  const src = fs.readFileSync(path.join(ROOT, 'ui', 'models.js'), 'utf8')
  assert.match(src, /if \(inFlight\) \{ again = true; return \}/)
  assert.match(src, /open\(\) \{\s*refresh\(true\)/)
  assert.match(src, /getElementById\('model-refresh'\)/)
  assert.match(src, /const downloading = data\.models\.some\(m => m\.state === 'downloading' \|\| m\.state === 'queued'\)/)
})

test('a download that goes silent is restarted, and one that never brings a byte ends with an error', { skip: !hasHub && NEEDS }, () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agentth-stall-'))
  const fake = path.join(tmp, 'fake.py')
  // stands in for the download child: try 1 brings some bytes then hangs, try 2 completes
  fs.writeFileSync(fake, `import os, sys, time
d = os.environ["FAKE_DIR"]; n = len(os.listdir(d))
b = os.path.join(os.environ["HUGGINGFACE_HUB_CACHE"], "models--o--n", "blobs"); os.makedirs(b, exist_ok=True)
open(os.path.join(d, str(n)), "w").write(f"http={os.environ.get('HF_HUB_DISABLE_XET')} parts={sorted(os.listdir(b))}")
if os.environ["FAKE_MODE"] == "dead": time.sleep(60)
open(os.path.join(b, f"x{n}.incomplete"), "wb").write(b"1" * 100)
if n == 0: time.sleep(60)
`)
  const run = mode => {
    const dir = path.join(tmp, mode)
    fs.mkdirSync(dir)
    const code = `import sys; sys.path.insert(0, ${JSON.stringify(path.join(ROOT, 'tools'))}); import models as m; m.STATE.mkdir(parents=True, exist_ok=True); m.__file__ = ${JSON.stringify(fake)}; print("RESULT", m.supervised_fetch("o/n", "r"))`
    const r = spawnSync(PY, ['-c', code], {
      env: { ...process.env, FAKE_DIR: dir, FAKE_MODE: mode, HUGGINGFACE_HUB_CACHE: path.join(tmp, `hf-${mode}`),
        AGENT_TH_UI_STATE: path.join(tmp, 'state'), AGENT_TH_DL_STALL_S: '0.8', AGENT_TH_DL_RETRY_S: '0.05' },
      encoding: 'utf8', timeout: 40_000 })
    return { out: r.stdout, err: r.stderr, tries: fs.readdirSync(dir).length,
      seen: n => fs.readFileSync(path.join(dir, String(n)), 'utf8') }
  }
  const ok = run('hang-once')
  assert.match(ok.out, /RESULT None/, ok.err)
  assert.equal(ok.tries, 2)
  // on a slow line the Xet downloader writes nothing for minutes and starts again after a restart: go on over plain HTTP,
  // which resumes, and never let HTTP append to a part that Xet left
  assert.equal(ok.seen(0), 'http=None parts=[]')
  assert.equal(ok.seen(1), 'http=1 parts=[]')
  assert.deepEqual(fs.readdirSync(path.join(tmp, 'state', 'downloads')).filter(f => f.endsWith('.http')), [], 'a finished download forgets it')
  const dead = run('dead')
  assert.match(dead.out, /RESULT no data for/, dead.err)
  assert.equal(dead.tries, 5)
  fs.rmSync(tmp, { recursive: true, force: true })
})

test('a model that finishes while the Model page is closed is still noticed', () => {
  const src = fs.readFileSync(path.join(ROOT, 'ui', 'models.js'), 'utf8')
  assert.match(src, /!downloading \? 0 : pageOpen \? 3000 : 60000/)
  assert.match(src, /pageOpen = false\s*if \(data\) pollWhileDownloading\(\)/)
})

test('switched-off speed-ups are neither downloaded nor counted, and a moved refs/main is repaired after a download', { skip: !hasHub && NEEDS }, () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agentth-ref-'))
  const hf = path.join(tmp, 'hf')
  const env = { ...process.env, HUGGINGFACE_HUB_CACHE: hf, AGENT_TH_UI_STATE: path.join(tmp, 'state') }
  fs.mkdirSync(hf)
  const plain = list(env)
  const qwen4 = plain.out.models.find(m => m.id === 'mlx-community/Qwen4-35B-A3B-4bit')
  assert.deepEqual(qwen4.repos.map(r => r.repo_id), ['mlx-community/Qwen4-35B-A3B-4bit'])
  const refs = path.join(hf, 'models--o--n', 'refs')
  fs.mkdirSync(refs, { recursive: true })
  fs.writeFileSync(path.join(refs, 'main'), 'newer')
  const code = `import sys, types; sys.path.insert(0, ${JSON.stringify(path.join(ROOT, 'tools'))}); import models as m
sys.modules["huggingface_hub"] = types.SimpleNamespace(snapshot_download=lambda repo, revision: None)
print(m.fetch("o/n", "pinned"))`
  const r = spawnSync(PY, ['-c', code], { env, encoding: 'utf8', timeout: 20_000 })
  assert.equal(r.status, 0, r.stderr)
  assert.equal(fs.readFileSync(path.join(refs, 'main'), 'utf8'), 'pinned')
  fs.rmSync(tmp, { recursive: true, force: true })
})

test('the Model page scrolls: blocks of a settings page never shrink', () => {
  const css = fs.readFileSync(path.join(ROOT, 'ui', 'index.html'), 'utf8')
  assert.match(css, /\.settings-body > \* \{ flex-shrink: 0; \}/)
})

test('a complete model whose refs/main was moved by another tool is repaired by the list; an incomplete one is left alone', { skip: !hasHub && NEEDS }, () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agentth-moved-'))
  const hf = path.join(tmp, 'hf')
  const env = { ...process.env, HUGGINGFACE_HUB_CACHE: hf, AGENT_TH_UI_STATE: path.join(tmp, 'state') }
  const code = `import sys; sys.path.insert(0, ${JSON.stringify(path.join(ROOT, 'tools'))}); import models as m
from pathlib import Path
slot = next(s for s in m.model_slots.current_registry().slots if s.slot_id == "qwen38-27b-ar")
ref = m.model_slots._repo_cache_dir(m.cache_root(), slot.target.repo_id) / "refs" / "main"
ref.parent.mkdir(parents=True); ref.write_text("newer")
def preflight(s):
    if ref.read_text() != s.target.revision or not complete: raise m.model_slots.ModelSlotError("not usable")
m.model_slots.preflight_slot = preflight
complete = False; a = m.check(slot); left = ref.read_text()
complete = True; b = m.check(slot)
print(a[0], left, b[0], ref.read_text() == slot.target.revision)`
  const r = spawnSync(PY, ['-c', code], { env, encoding: 'utf8', timeout: 20_000 })
  assert.equal(r.stdout.trim(), 'False newer True True', r.stderr)
  fs.rmSync(tmp, { recursive: true, force: true })
})

test('delete removes every name of the model files, keeps what others use, and refuses a model in use', { skip: !hasHub && NEEDS }, () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'agentth-delete-'))
  const hub = path.join(home, 'hub')
  const REPO = 'TheCluster/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-MLX-mxfp4'
  const mk = (...p) => { const f = path.join(...p); fs.mkdirSync(path.dirname(f), { recursive: true }); return f }
  const env = { ...process.env, HOME: home, HUGGINGFACE_HUB_CACHE: hub, AGENT_TH_UI_STATE: path.join(home, 'state') }
  const run = (...a) => JSON.parse(spawnSync(PY, [script, ...a], { env, encoding: 'utf8', timeout: 40_000 }).stdout.trim().split('\n').pop())
  const mine = path.join(hub, 'models--' + REPO.replace('/', '--'))
  const other = path.join(hub, 'models--some--other')
  // the weights under three names: cache, shared store, ~/Models; plus a shared blob another model uses too
  fs.writeFileSync(mk(mine, 'blobs', 'w'), Buffer.alloc(2_000_000, 1))
  fs.linkSync(path.join(mine, 'blobs', 'w'), mk(hub, 'blobs', 'aa', 'w'))
  fs.linkSync(path.join(mine, 'blobs', 'w'), mk(home, 'Models', 'My9B', 'model.safetensors'))
  fs.writeFileSync(path.join(home, 'Models', 'My9B', 'my-notes.txt'), 'keep me')
  fs.writeFileSync(mk(home, 'Models', 'Unrelated', 'model.safetensors'), 'other weights')
  fs.writeFileSync(mk(hub, 'blobs', 'bb', 'common'), 'shared')
  fs.symlinkSync('../../../blobs/bb/common', mk(mine, 'snapshots', 'r', 'common'))
  fs.symlinkSync('../../../blobs/bb/common', mk(other, 'snapshots', 'r', 'common'))

  assert.equal(list(env).out.models.find(m => m.id === REPO).leftover_gb, 0.1, 'an unfinished download is offered for deletion')
  const info = run('delete_info', REPO)
  assert.equal(info.ok, true)
  assert.equal(info.folders.length, 2)
  assert.ok(fs.existsSync(path.join(mine, 'blobs', 'w')), 'delete_info changes nothing')

  // a program that has the weights open (here: this test) blocks it
  const big = path.join(mine, 'blobs', 'big')
  const fd = fs.openSync(big, 'w'); fs.ftruncateSync(fd, 60_000_000)
  assert.equal(run('delete', REPO).ok, false)
  assert.ok(fs.existsSync(big))
  fs.closeSync(fd)

  assert.equal(run('delete', REPO).ok, true)
  assert.equal(fs.existsSync(mine), false)
  assert.equal(fs.existsSync(path.join(hub, 'blobs', 'aa', 'w')), false)
  assert.deepEqual(fs.readdirSync(path.join(home, 'Models', 'My9B')), ['my-notes.txt'], "the user's own file stays")
  assert.equal(fs.readFileSync(path.join(other, 'snapshots', 'r', 'common'), 'utf8'), 'shared', 'the other model still works')
  assert.ok(fs.existsSync(path.join(home, 'Models', 'Unrelated', 'model.safetensors')))
  assert.equal(run('delete', REPO).ok, false, 'nothing left')
  assert.equal(run('delete', 'some/other').ok, false, 'only registered models')

  const code = `import sys, json, pathlib; sys.path.insert(0, ${JSON.stringify(path.join(ROOT, 'tools'))}); import models as m
m.RUNTIME_SETTINGS = pathlib.Path(${JSON.stringify(home)}) / "runtime_settings.json"; m.RUNTIME_SETTINGS.write_text(json.dumps({"model": "a/b"}))
print(bool(m.in_use("a/b", {"dirs": [], "twins": []})), m.in_use("c/d", {"dirs": [], "twins": []}))
m.RUNTIME_SETTINGS.unlink(); r = m.model_slots.current_registry()
print(bool(m.in_use(r.get(r.default_slot_id).target.repo_id, {"dirs": [], "twins": []})))`
  assert.equal(spawnSync(PY, ['-c', code], { env, encoding: 'utf8' }).stdout.trim(), 'True None\nTrue')
  fs.rmSync(home, { recursive: true, force: true })
})

test('download speed is averaged over a minute and gives a remaining time only after a while', { skip: !hasHub && NEEDS }, () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agentth-speed-'))
  const code = `import sys; sys.path.insert(0, ${JSON.stringify(path.join(ROOT, 'tools'))}); import models as m
m.STATE.mkdir(parents=True); clock = [1000.0]; m.time.time = lambda: clock[0]
s = []; out = []
for i in range(41):
    m.record_speed("o/n", s, i * 50_000_000); out.append(m.progress("o/n", i * 50_000_000, 10_000_000_000)); clock[0] += 5
print(out[0]["speed_mbps"], out[2], out[40]["speed_mbps"], out[40]["eta_s"], len(s) <= 14)
clock[0] += 60; print(m.progress("o/n", 1, 2))`
  const r = spawnSync(PY, ['-c', code], { env: { ...process.env, AGENT_TH_UI_STATE: path.join(tmp, 's') }, encoding: 'utf8' })
  assert.equal(r.stdout.trim(), "None {'speed_mbps': 10.0, 'eta_s': None} 10.0 800 True\n{'speed_mbps': None, 'eta_s': None}", r.stderr)
  fs.rmSync(tmp, { recursive: true, force: true })
})

test('the page never deletes without the confirm dialog, and the bridge allows only known actions', () => {
  const src = fs.readFileSync(path.join(ROOT, 'ui', 'models.js'), 'utf8')
  assert.equal(src.match(/modelAction\('delete',/g).length, 1)
  assert.match(src, /else if \(await confirmDelete\(m, info\)\) \{\s*const r = await a\.modelAction\('delete', m\.id\)/)
  assert.match(src, /no\.focus\(\)/)
  const rs = fs.readFileSync(path.join(ROOT, 'src-tauri', 'src', 'commands.rs'), 'utf8')
  assert.match(rs, /\["download", "cancel", "delete_info", "delete"\]\.contains/)
})

test('the ways to run one model have different names on its card', () => {
  const src = fs.readFileSync(path.join(ROOT, 'ui', 'models.js'), 'utf8')
  const variantName = eval(src.match(/const variantName = (.+)/)[1])
  const seen = new Map()
  for (const slot of JSON.parse(fs.readFileSync(path.join(ROOT, '..', 'model_slots.json'), 'utf8')).slots) {
    const names = seen.get(slot.target.repo_id) || []
    const name = variantName({ label: slot.label, acceleration: '' })
    assert.ok(name && !name.includes('mlx-vlm') && !names.includes(name), `${slot.label} -> "${name}"`)
    seen.set(slot.target.repo_id, [...names, name])
  }
})
