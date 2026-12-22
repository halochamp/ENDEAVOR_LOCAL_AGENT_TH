// models.js — the Model page (Agent TH desktop app). Lists the agent's tested models (tools/models.py via the Rust core), their
// size, the RAM they need next to this Mac's RAM, and downloads them in the background. A downloaded model is what
// Settings -> Model offers (renderer.js asks downloadedIds()). Built with textContent only: no data reaches innerHTML.
;(function () {
  const RESERVE_GB = 8 // comfortable: macOS and the open apps keep this much RAM for themselves
  const LIMIT_GB = 4 // the agent never uses more than the RAM of this Mac minus this (scripts/ram_limit.py)
  let data = null
  let timer = null
  let timerEvery = 0
  let busy = new Set()
  const notes = new Map() // model id -> why its delete was refused or failed; kept until the next try
  let again = false // a refresh asked for meanwhile (after a delete, say) runs right after it
  let inFlight = false // a slow answer (offline, a big cache) must not let polls pile up

  const api = () => window.electronAPI && window.electronAPI.models ? window.electronAPI : null
  const el = (tag, cls, text) => {
    const n = document.createElement(tag)
    if (cls) n.className = cls
    if (text != null) n.textContent = text
    return n
  }
  const gb = n => (n == null ? '—' : `${Number.isInteger(n) ? n : n.toFixed(1)} GB`)

  function fit(ram, machine) {
    if (ram == null) return { cls: '', label: 'ยังไม่ได้วัด RAM' }
    const usable = machine - RESERVE_GB
    if (ram <= usable) return { cls: 'fit-ok', label: 'เครื่องนี้พอ', bar: '' }
    if (ram <= machine - LIMIT_GB) return { cls: 'fit-tight', label: 'ตึง: ปิดแอปอื่นก่อน', bar: 'tight' }
    return { cls: 'fit-no', label: 'RAM ไม่พอ', bar: 'no' }
  }

  // "Qwen4 35B · SSD Stream (mlx-vlm 0.8.4)" -> "SSD Stream": two ways to run one model must not look the same
  const variantName = (v) => v.label.split(' · ').slice(1).join(' · ').replace(/ \(mlx-vlm [^)]*\)/, '') || v.acceleration

  function remaining(s) {
    if (s < 60) return 'ไม่ถึง 1 นาที'
    const min = Math.round(s / 60)
    if (min < 60) return `ราว ${min} นาที`
    return `ราว ${Math.floor(min / 60)} ชม.${min % 60 ? ` ${min % 60} นาที` : ''}`
  }

  function speedLine(d) {
    if (!d || d.speed_mbps == null) return 'กำลังวัดความเร็ว…'
    const speed = `${d.speed_mbps >= 10 ? Math.round(d.speed_mbps) : d.speed_mbps} MB/s`
    if (d.speed_mbps < 0.1) return 'รอข้อมูลจากเซิร์ฟเวอร์…'
    return d.eta_s == null ? `${speed} · กำลังประเมินเวลา…` : `${speed} · เหลือ${remaining(d.eta_s)}`
  }

  function deleteButton(m, text) {
    const b = el('button', 'settings-link model-delete', text)
    b.type = 'button'
    b.disabled = busy.has(m.id)
    b.addEventListener('click', () => askDelete(m))
    return b
  }

  // Nothing is deleted without this dialog: it names the folders and the space first, and Cancel has the focus.
  function confirmDelete(m, info) {
    return new Promise(resolve => {
      const overlay = el('div', 'model-confirm')
      const box = el('div', 'model-confirm-box')
      box.setAttribute('role', 'alertdialog')
      box.setAttribute('aria-modal', 'true')
      const usable = m.state === 'installed' || m.state === 'partial'
      box.append(
        el('div', 'model-confirm-title', usable ? `ลบ ${m.name} ออกจากเครื่อง?` : `ลบไฟล์ที่โหลดค้างของ ${m.name}?`),
        el('div', null, `ได้พื้นที่คืนประมาณ ${info.freed_gb < 0.1 ? 'ไม่ถึง 0.1 GB' : gb(info.freed_gb)}`),
      )
      if (info.kept_gb >= 0.1) box.append(el('div', 'model-sub', `อีก ${gb(info.kept_gb)} ยังไม่คืน เพราะมีไฟล์เดียวกันอยู่ที่อื่นด้วย`))
      const folders = el('div', 'model-confirm-paths')
      for (const f of info.folders) folders.append(el('div', null, f))
      box.append(folders, el('div', 'model-sub', usable ? 'ลบแล้วกู้คืนไม่ได้ ถ้าจะใช้อีกต้องดาวน์โหลดใหม่จากหน้านี้' : 'ลบแล้วโหลดต่อจากเดิมไม่ได้ ต้องเริ่มโหลดใหม่'))
      const no = el('button', 'btn btn-ghost', 'ยกเลิก')
      const yes = el('button', 'btn btn-cancel', 'ลบ')
      no.type = yes.type = 'button'
      const done = answer => {
        document.removeEventListener('keydown', onKey, true)
        overlay.remove()
        resolve(answer)
      }
      const onKey = e => {
        if (e.key !== 'Escape') return
        e.stopPropagation()
        done(false)
      }
      document.addEventListener('keydown', onKey, true)
      overlay.addEventListener('click', e => { if (e.target === overlay) done(false) })
      no.addEventListener('click', () => done(false))
      yes.addEventListener('click', () => done(true))
      const buttons = el('div', 'model-confirm-buttons')
      buttons.append(no, yes)
      box.append(buttons)
      overlay.append(box)
      document.body.append(overlay)
      no.focus()
    })
  }

  async function askDelete(m) {
    const a = api()
    if (!a || busy.has(m.id)) return
    busy.add(m.id)
    render()
    let error = ''
    try {
      const info = await a.modelAction('delete_info', m.id)
      if (!info || !info.ok) error = (info && info.error) || 'ตรวจไฟล์ไม่ได้'
      else if (await confirmDelete(m, info)) {
        const r = await a.modelAction('delete', m.id)
        if (!r || !r.ok) error = (r && r.error) || 'ลบไม่สำเร็จ'
      }
    } catch (e) {
      error = String(e)
    } finally {
      busy.delete(m.id)
      if (error) notes.set(m.id, error)
      else notes.delete(m.id)
      render()
      await refresh(false)
    }
  }

  function statusCell(m) {
    const box = statusParts(m)
    if (notes.has(m.id)) box.append(el('span', 'err', notes.get(m.id)))
    return box
  }

  function statusParts(m) {
    const box = el('div', 'model-status')
    const current = typeof runtimeSettings !== 'undefined' && runtimeSettings && runtimeSettings.model === m.id
    if (m.state === 'installed') {
      box.append(el('span', 'ok', current ? 'ใช้อยู่' : 'ดาวน์โหลดแล้ว'))
      if (!current) box.append(deleteButton(m, 'ลบออกจากเครื่อง'))
      return box
    }
    if (m.state === 'downloading' || m.state === 'queued') {
      const bar = el('div', 'model-bar')
      bar.style.width = '100%'
      const fill = el('span', 'progress')
      fill.style.width = `${m.state === 'queued' ? 0 : Math.min(100, m.percent || 0)}%`
      bar.append(fill)
      const line = el('div', 'muted', m.state === 'queued' ? 'รอคิว (โหลดทีละตัว)' : `${Math.floor(m.percent || 0)}% · ${gb(m.done_gb)} / ${gb(m.size_gb)}`)
      const stop = el('button', 'settings-link', 'หยุด')
      stop.type = 'button'
      stop.disabled = busy.has(m.id)
      stop.addEventListener('click', () => act('cancel', m))
      box.append(bar, line)
      if (m.state === 'downloading') box.append(el('div', 'muted model-speed', speedLine(m.download)))
      box.append(stop)
      return box
    }
    const btn = el('button', 'btn btn-primary', `${m.state === 'partial' || (m.download && ['cancelled', 'stopped', 'error'].includes(m.download.state)) ? 'โหลดต่อ' : 'ดาวน์โหลด'}${m.size_gb ? ' ' + gb(m.size_gb) : ''}`)
    btn.type = 'button'
    btn.disabled = busy.has(m.id) || (m.size_gb != null && data && data.machine.disk_free_gb < m.size_gb + 2)
    btn.addEventListener('click', () => act('download', m))
    box.append(btn)
    if (m.state === 'partial') box.append(el('span', 'muted', 'ตัวเร่งบางแบบยังไม่ครบ'))
    if (m.download && m.download.state === 'error' && m.download.error) box.append(el('span', 'err', m.download.error))
    if (m.state === 'partial') box.append(deleteButton(m, 'ลบออกจากเครื่อง'))
    else if (m.leftover_gb) box.append(deleteButton(m, `ลบไฟล์ที่โหลดค้าง ${gb(m.leftover_gb)}`))
    if (m.download && m.download.state === 'stopped') box.append(el('span', 'muted', 'หยุดกลางทาง กดโหลดต่อได้'))
    return box
  }

  function render() {
    const list = document.getElementById('model-list')
    const machine = document.getElementById('model-machine')
    if (!list || !machine) return
    if (!data) return
    const m = data.machine
    machine.replaceChildren(
      el('span', null, `เครื่องนี้: ${m.chip || 'Mac'}`),
      el('span', null, `RAM ${m.ram_gb} GB`),
      el('span', null, `ดิสก์ว่าง ${gb(m.disk_free_gb)}`),
    )
    const head = el('div', 'model-row head')
    head.append(el('div', null, 'โมเดล'), el('div', null, 'ขนาด'), el('div', null, `RAM ที่ใช้ (เครื่องนี้ ${m.ram_gb} GB)`), el('div', null, 'สถานะ'))
    head.lastChild.style.textAlign = 'right'
    const rows = data.models.map(model => {
      const row = el('div', 'model-row')
      const name = el('div')
      name.append(el('div', 'model-name', model.name), el('div', 'model-sub', model.vision ? 'อ่านภาพได้' : 'ข้อความอย่างเดียว'))
      const chips = el('div', 'model-variants')
      for (const v of model.variants) {
        const chip = el('span', `model-chip${v.ready ? ' ready' : ''}`, variantName(v))
        chip.title = v.ready ? v.label : `${v.label}: ${v.reason || 'ยังไม่ได้ดาวน์โหลด'}`
        chips.append(chip)
      }
      name.append(chips)
      const f = fit(model.ram_gb, m.ram_gb)
      const ram = el('div')
      const bar = el('div', 'model-bar')
      if (model.ram_gb != null) {
        const fill = el('span', f.bar)
        fill.style.width = `${Math.min(100, (100 * model.ram_gb) / Math.max(1, m.ram_gb))}%`
        bar.append(fill)
      }
      const label = el('div', 'model-ram')
      label.append(el('span', null, model.ram_gb != null ? `~${model.ram_gb} GB · ` : ''), el('span', f.cls, f.label))
      ram.append(bar, label)
      if (model.ram_note) ram.append(el('div', 'model-sub', model.ram_note))
      row.append(name, el('div', 'model-sub', gb(model.size_gb)), ram, statusCell(model))
      return row
    })
    list.replaceChildren(head, ...rows)
  }

  // check = also ask Hugging Face for sizes not known yet: only when the page opens or the user presses Refresh
  // (never on a timer). While a download runs the page re-reads the disk every 3 s (60 s when closed), then stops on its own.
  function pollWhileDownloading() {
    const downloading = data.models.some(m => m.state === 'downloading' || m.state === 'queued')
    // with the page closed a slow disk check goes on, so a model that finishes later still appears in the list by itself
    const every = !downloading ? 0 : pageOpen ? 3000 : 60000
    if (every === timerEvery) return
    if (timer) clearInterval(timer)
    timer = every ? setInterval(() => refresh(false), every) : null
    timerEvery = every
  }

  async function refresh(check) {
    const a = api()
    if (!a) return
    if (inFlight) { again = true; return }
    inFlight = true
    const button = document.getElementById('model-refresh')
    if (button && check) button.disabled = true
    try {
      const r = await a.models(!!check)
      if (r && r.ok) {
        const before = downloadedKey()
        data = r
        render()
        pollWhileDownloading()
        // a model that just finished downloading must appear in Settings -> Model without a restart
        if (before !== downloadedKey() && typeof wsSend === 'function') wsSend({ type: 'get_runtime_settings' })
      } else {
        const list = document.getElementById('model-list')
        if (list) list.replaceChildren(el('div', 'settings-help', (r && r.error) || 'อ่านรายการโมเดลไม่ได้'))
      }
    } catch (e) {
      const list = document.getElementById('model-list')
      if (list) list.replaceChildren(el('div', 'settings-help', String(e)))
    } finally {
      inFlight = false
      if (button) button.disabled = false
      if (again) { again = false; refresh(false) }
    }
  }

  function downloadedKey() {
    return data ? data.models.filter(m => m.state === 'installed' || m.state === 'partial').map(m => m.id).sort().join('|') : ''
  }

  async function act(action, model) {
    const a = api()
    if (!a) return
    notes.delete(model.id)
    busy.add(model.id)
    render()
    try {
      const r = await a.modelAction(action, model.id)
      if (r && !r.ok && r.error) {
        model.download = { state: 'error', error: r.error }
      }
    } finally {
      busy.delete(model.id)
      await refresh(false)
    }
  }

  let pageOpen = false
  window.ThModels = {
    open() {
      refresh(true)
      pageOpen = true
      if (data) pollWhileDownloading()
    },
    close() {
      pageOpen = false
      if (data) pollWhileDownloading()
    },
    // ids of models whose target is downloaded; null until the first answer (then Settings shows everything)
    downloadedIds() {
      if (!data) return null
      return new Set(data.models.filter(m => m.state === 'installed' || m.state === 'partial').map(m => m.id))
    },
  }

  // learn what is downloaded once at start, so Settings filters its list even before the Model page is opened
  const start = () => {
    refresh(false)
    const button = document.getElementById('model-refresh')
    if (button) button.addEventListener('click', () => refresh(true))
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start)
  else start()
})()
