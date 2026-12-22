/* renderer.js — WebSocket client + UI logic */

const WS_URL = 'ws://localhost:8765/ws?transport=desktop'
const MAX_ACTIVITY = 500


let ws = null
let wsConnected = false
let isBusy = false
let reconnectTimer = null
let currentSkill = ''
let currentHandoffLabel = ''  // Agent Handoff persona display name ('' = normal Agent)
let availableSkills = []
let builtinCmds = []
let thinkingEl = null
let firstAgentBubbleThisTurn = null  // refs must attach to this turn's main answer, not a later '(ต่อ)' continuation bubble
let streamingActive = false  // true while token stream is building response bubble
let workspaceRoot = ''
let currentDirPath = ''
let focusRoot = ''
let focusDirPath = ''

let suggestIdx = -1
let suggestItems = []
let suggestMode = ''  // 'command' | 'mention'
let suggestContext = null
let workspaceMentionFiles = []
let focusMentionFiles = []

let wsToken = null  // cached once; '' in browser dev mode (server needs AGENT_AUTH_DISABLED=1)
let currentRunId = null  // set on 'start' event, cleared on done/error/cancelled
let cancelPending = false  // true between clicking stop and the turn actually stopping; locks the "stopping…" notice so late phase/progress events don't overwrite it
let activePanel = null  // workspace | focus | activity | history | pdf | translate | settings | null
let attachedFilePath = null  // path of file attached via 📎 button (turn-only)
let pinnedFiles = []         // persistent per-Electron-session working set, up to PIN_MAX
const PIN_MAX = window.PinnedFiles ? window.PinnedFiles.PIN_MAX : 10
let editAccessState = { folders: [], focus_folder: '', max_folders: 10, error: '' }
let currentToolName = ''
let pendingTurnQuery = ''
let waitingSummaryTimer = null
let runtimeSettings = {
  model: '', selected: '', thinking_budget: 1024, server_mode: 'standalone', server_port: 8085,
  shared_server: false, model_locked: false, runtime_locked: false,
  switching: false, switch_state: 'idle', error: '',
  model_options: [], thinking_options: [], server_mode_options: [],
}
let modelServerSettings = {
  state: 'stopped', running: false, owned: false, healthy: false,
  watchdog_enabled: true, desired_state: 'running', action_state: '',
  selected_model: '', loaded_model: '', port: 8085, mode: 'standalone',
  managed_by_th: true, error: '',
}
let pdfTextState = {
  busy: false, jobId: '', outputPath: '', sourceName: '', rewriteThai: false,
}
let translateState = {
  busy: false, jobId: '', outputPath: '', sourceName: '', status: 'idle',
}
let modelServerStatusTimer = null
let pendingRuntimeRequest = null

const THINKING_SUMMARY_DELAY_MS = 6000

const _ATTACH_IMAGE_EXT = new Set(['.png','.jpg','.jpeg','.gif','.bmp','.webp','.heic','.heif','.tiff','.tif'])
const _ATTACH_AUDIO_EXT = new Set(['.m4a','.mp3','.wav','.aiff','.aif','.caf','.flac','.aac'])
const _ATTACH_VIDEO_EXT = new Set(['.mp4','.mov','.m4v'])
function _fileHint(p) {
  const ext = p.lastIndexOf('.') >= 0 ? p.slice(p.lastIndexOf('.')).toLowerCase() : ''
  if (_ATTACH_IMAGE_EXT.has(ext)) return `[ไฟล์แนบ (รูปภาพ): ${p}]\nใช้ tool: read_image`
  if (_ATTACH_AUDIO_EXT.has(ext)) return `[ไฟล์แนบ (เสียง): ${p}]\nใช้ tool: read_file (จะถอดเสียงเป็นข้อความอัตโนมัติ)`
  if (_ATTACH_VIDEO_EXT.has(ext)) return `[ไฟล์แนบ (วิดีโอ): ${p}]\nใช้ tool: read_file (จะถอดเสียงจากวิดีโอเป็นข้อความอัตโนมัติ)`
  return `[ไฟล์แนบ: ${p}]\nใช้ tool: read_file`
}

// ── Theme ──────────────────────────────────────────────────────────────────────
// lib/theme.js already set html[data-theme] + the hljs link before first paint
// (avoids a flash of the wrong theme); this re-applies it so the toggle button
// icon/title stay in sync, and handles user-triggered toggles afterward.
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme)
  try {
    localStorage.setItem('endeavor-theme', theme)
  } catch (e) {
    console.warn('theme persistence failed:', e)
  }
  const hljsLink = document.getElementById('hljs-theme')
  if (hljsLink) {
    hljsLink.href = theme === 'light'
      ? './vendor/github.min.css'
      : './vendor/github-dark.min.css'
  }
  const btn = document.getElementById('btn-theme')
  if (btn) {
    btn.textContent = theme === 'light' ? '☀️' : '🌙'
    btn.title = theme === 'light' ? 'สลับเป็น Dark' : 'สลับเป็น Light'
  }
}

function toggleTheme() {
  const current = document.documentElement.getAttribute('data-theme') || 'light'
  applyTheme(current === 'light' ? 'dark' : 'light')
}

// ── Compact mode ───────────────────────────────────────────────────────────────
// Mini always-on-top widget: hide
// sidebar/context bar, shrink the window (main.js owns the actual resize/pin via
// the 'set-compact' IPC message), keep only chat + input visible.
function applyCompact(compact) {
  document.body.classList.toggle('compact', compact)
  const btn = document.getElementById('btn-compact')
  if (btn) {
    btn.textContent = compact ? '▤' : '◱'
    btn.title = compact ? 'กลับสู่หน้าต่างเต็ม' : 'ย่อเป็นหน้าต่างเล็ก'
  }
  if (window.electronAPI && window.electronAPI.setCompact) window.electronAPI.setCompact(compact)
  const box = document.getElementById('messages')
  if (box) box.scrollTop = box.scrollHeight
}

function toggleCompact() {
  applyCompact(!document.body.classList.contains('compact'))
}

// ── WebSocket ──────────────────────────────────────────────────────────────────

async function getToken() {
  if (wsToken !== null) return wsToken
  if (window.electronAPI && window.electronAPI.getToken) {
    try { wsToken = await window.electronAPI.getToken() } catch { wsToken = '' }
  } else {
    wsToken = ''
  }
  return wsToken
}

async function connect() {
  clearTimeout(reconnectTimer)
  const token = await getToken()
  // Token rides in Sec-WebSocket-Protocol instead of ?token= — keeps it out
  // of server access logs. Server echoes the subprotocol back on accept.
  ws = token ? new WebSocket(WS_URL, [token]) : new WebSocket(WS_URL)

  // Effects injected into applyOpen/applyClose (lib/busy_state.js) — keeps the
  // connection-lifecycle logic single-source + spy-testable (UI-R8-1).
  const _disableInput = d => {
    document.getElementById('send-btn').disabled = d
    document.getElementById('input').disabled = d
  }
  const _connFx = {
    setStreamingActive: v => { streamingActive = v },
    setBusy,
    showCancelButton,
    setRunId: v => { currentRunId = v },
    discardStreaming,
    removeThinking,
    disableInput: _disableInput,
    setPhase,
    scheduleReconnect: () => { reconnectTimer = setTimeout(connect, 2000) },
    hideLabelNotice,
  }

  ws.addEventListener('open', () => {
    wsConnected = true
    console.log('[ws] connected')
    applyOpen({ isBusy }, _connFx)
    wsSend({ type: 'get_workspace_mentions' })
    wsSend({ type: 'get_focus_mentions' })
    wsSend({ type: 'get_approved_edit_folders' })
    // Ask for the model server's state right away and keep checking: a server running a model TH does not
    // support must be named in the header without opening Settings (see unsupportedServerModel).
    wsSend({ type: 'get_model_server_status' })
    if (!backgroundModelStatusTimer) {
      backgroundModelStatusTimer = setInterval(() => { if (wsConnected) wsSend({ type: 'get_model_server_status' }) }, 30000)
    }
    if (activePanel === 'settings') {
      wsSend({ type: 'get_runtime_settings' })
      wsSend({ type: 'get_model_server_status' })
      wsSend({ type: 'get_approved_edit_folders' })
    }
  })

  ws.addEventListener('close', () => {
    wsConnected = false
    // A disconnected websocket is not an outstanding runtime transaction.
    // Reconnect must reconstruct controls from the backend owner, not a stale
    // renderer selection.
    pendingRuntimeRequest = null
    runtimeSettings.switching = false
    runtimeSettings.switch_state = 'idle'
    console.log('[ws] disconnected')
    applyClose({ isBusy }, _connFx)
  })

  ws.addEventListener('error', () => {
    // Fires when the TCP connection itself fails (e.g. port 8765 not open yet).
    // The 'close' event always follows, so scheduleReconnect is handled there.
    // Surface a visible hint so the user isn't stuck watching a silent spinner.
    setPhase('⚠️ เชื่อมต่อ agent server ไม่ได้ — กำลังลองใหม่…')
  })

  ws.addEventListener('message', e => {
    try {
      handleEvent(JSON.parse(e.data))
    } catch (err) {
      console.error('[ws] parse error', err)
    }
  })
}

function wsSend(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj))
    return true
  }
  return false
}

// ── Event handler ──────────────────────────────────────────────────────────────

function handleEvent(ev) {
  switch (ev.type) {
    case 'status':
      applyStatus(ev)
      break
    case 'internet_state':
      applyInternetState(ev)
      break
    case 'ocr_engine_state':
      applyOcrState(ev)
      break
    case 'system_telemetry':
      applySystemTelemetry(ev)
      break
    case 'runtime_settings':
      applyRuntimeSettings(ev)
      break
    case 'model_server_status':
      applyModelServerStatus(ev)
      break
    case 'files':
      if (ev.scope === 'focus') {
        if (ev.root) focusRoot = ev.root
        if (ev.path) focusDirPath = ev.path
        renderFiles(ev.files || [], ev.path || '', ev.root || '', 'focus')
        renderFocusHeader()
      } else {
        if (ev.root) workspaceRoot = ev.root
        if (ev.path) currentDirPath = ev.path
        renderFiles(ev.files || [], ev.path || '', ev.root || '', 'workspace')
      }
      break
    case 'workspace_mentions': {
      workspaceMentionFiles = Array.isArray(ev.files) ? ev.files : []
      const input = document.getElementById('input')
      const activeMention = input && window.WorkspaceMentions
        ? window.WorkspaceMentions.findMentionContext(input.value, input.selectionStart)
        : null
      if (activeMention) updateSuggestions(input.value)
      break
    }
    case 'focus_mentions': {
      focusMentionFiles = Array.isArray(ev.files) ? ev.files : []
      focusRoot = String(ev.root || focusRoot || '')
      renderFocusHeader()
      const input = document.getElementById('input')
      const activeMention = input && window.WorkspaceMentions
        ? window.WorkspaceMentions.findMentionContext(input.value, input.selectionStart)
        : null
      if (activeMention) updateSuggestions(input.value)
      break
    }
    case 'approved_edit_folders':
      applyApprovedEditFolders(ev)
      break
    case 'file_content':
      openModal(ev.path, ev.content)
      break
    case 'file_image':
      openImageModal(ev.path)
      break
    case 'start':
      currentRunId = ev.run_id || null
      cancelPending = false  // fresh turn — clear any leftover stop lock
      streamingActive = false
      currentToolName = ''
      runningTools.clear()
      firstAgentBubbleThisTurn = null  // reset so refs attach to this turn's first bubble, not a stale one
      addActivitySeparator()
      setPhase(normalizePhase('thinking…', ''), true)
      showThinking()
      updateThinkingLabel(ActivityLog.toolStatusLabel([]))
      scheduleWaitingSummary()
      showCancelButton(true)
      break
    case 'phase':
      setPhase(normalizePhase(ev.label, currentToolName), true)
      updateThinkingLabel(normalizePhase(ev.label, currentToolName))
      break
    case 'progress':
      updateThinkingSub(friendlyProgress(currentToolName, ev.msg))
      break
    case 'tool':
      currentToolName = ev.name || ''
      clearWaitingSummary()
      {
        const ui = toolDisplay(ev.name, ev.detail || '')
        addActivity(ev.name, ui.activityDetail || '', ev.call_id || '', ev.arguments || '')
        if (ev.call_id) runningTools.set(ev.call_id, ev.name || '')
        // Status while a tool runs is plain text ("กำลังใช้ bash"), not an animation.
        updateThinkingLabel(ActivityLog.toolStatusLabel(
          ev.call_id ? [...runningTools.values()] : [ev.name]))
        updateThinkingSub(ui.sub || '')
      }
      break
    case 'tool_result':
      finishActivity(ev)
      runningTools.delete(ev.call_id)
      updateThinkingLabel(ActivityLog.toolStatusLabel([...runningTools.values()]))
      break
    case 'plan':
      addPlanBlock(ev.steps || [])
      break
    case 'ctx_update':
      renderCtxBar(ev.tokens, ev.max_tokens, ev.system_tokens, ev.tool_tokens)
      renderCompactPercent(ev.compact_percent)
      if (ev.error) addSystem('⚠ ตั้งจุด compact: ' + ev.error)
      break
    case 'token':
      clearWaitingSummary()
      if (!streamingActive) startStreamingBubble()
      appendStreamToken(ev.text)
      break
    case 'discard_stream':
      discardStreaming()
      break
    case 'awake_command':
      addMessage('user', ev.content || '', 'Awake')
      break
    case 'response':
      clearWaitingSummary()
      currentToolName = ''
      pendingTurnQuery = ''
      if (streamingActive) {
        finalizeStreaming(ev.content)
      } else {
        removeThinking()
        addMessage('agent', ev.content)
      }
      break
    case 'error':
      streamingActive = false
      clearWaitingSummary()
      currentToolName = ''
      pendingTurnQuery = ''
      removeThinking()
      addMessage('error', ev.msg || 'Unknown error')
      setPhase('พร้อม', false)
      setBusy(false)
      showCancelButton(false)
      currentRunId = null
      break
    case 'refs':
      appendWebRefs(ev.refs || [])
      break
    case 'done':
      streamingActive = false
      clearWaitingSummary()
      currentToolName = ''
      pendingTurnQuery = ''
      removeThinking()
      setPhase('พร้อม', false)
      setBusy(false)
      showCancelButton(false)
      currentRunId = null
      break
    case 'cancelled':
      streamingActive = false
      clearWaitingSummary()
      currentToolName = ''
      pendingTurnQuery = ''
      removeThinking()
      addSystem('ยกเลิกการทำงาน')
      setPhase('พร้อม', false)
      setBusy(false)
      showCancelButton(false)
      currentRunId = null
      break
    case 'clear_ok':
      clearMessages()
      addSystem('เคลียร์ context แล้ว — เริ่ม session ใหม่')
      break
    case 'compact_result':
      removeThinking()
      setPhase('พร้อม', false)
      setBusy(false)
      if (ev.error) {
        addSystem('⚠ compact: ' + ev.error)
      } else {
        const fmt = v => v >= 1000 ? (v / 1000).toFixed(1) + 'k' : String(v)
        addSystem(`บีบอัด context: ${fmt(ev.before)} → ${fmt(ev.after)} token (ตัด ${ev.cut} messages)`)
      }
      break
    case 'memory_ok':
      removeThinking()
      setBusy(false)
      addSystem(`โหลด history แล้ว — ${ev.loaded_pairs ?? ev.turns ?? 0}/${ev.total_pairs ?? ev.turns ?? 0} pairs (${(ev.loaded_chars ?? 0).toLocaleString()} chars)\n\nหัวข้อใน history:\n${ev.topics ?? ''}`)
      break
    case 'history_list':
      renderHistory(ev.pairs || [], ev.total || 0)
      break
    case 'skill_change':
      // A handoff frame carries `handoff`/`label`; a skill frame carries `skill`.
      // They are mutually exclusive — entering one clears the other.
      if (ev.handoff) {
        currentHandoffLabel = ev.label || ''
        currentSkill = ''
        updateSkillBadge(currentHandoffLabel)
      } else {
        currentSkill = ev.skill || ''
        currentHandoffLabel = ''
        updateSkillBadge(currentSkill)
      }
      if (ev.msg) {
        if (ev.error) addMessage('error', ev.msg)
        else addSystem(ev.msg)
      }
      buildSkillMenu()
      break
  }
}

// ── Text to Speech ─────────────────────────────────────────────────────────────
// A .txt/.md file is read aloud locally (OmniVoice, own conda env); the job lives in the agent server, this panel
// starts it, polls it, and offers pause / resume / cancel.  Voices are folders the owner fills (see the README).

let ttsState = { jobId: '', status: 'idle', busy: false, outputPath: '', voices: [], engineReady: false, modelConfirmed: false }

const TTS_MODEL_PROMPT = 'Text to Speech จะโหลดโมเดลเสียง OmniVoice เข้า RAM (ประมาณ 4 GB) ตอนเริ่มอ่าน และปล่อยออกเมื่ออ่านเสร็จ\n\n'
  + 'โมเดลหลักของ agent ยังเปิดอยู่ตามเดิม — ถ้า RAM ของเครื่องน้อย ควรปิดงานอื่นก่อน\n\n'
  + 'ต้องการใช้ Text to Speech และโหลดโมเดลเสียงเมื่อเริ่มอ่านหรือไม่?'

// Asked once per session when the TTS tab is opened.  Declining keeps the tab closed and loads nothing; the voice model is
// loaded only when a reading starts and leaves RAM when it ends.
// Not asked yet: ask now and open the panel only if the answer is yes. The caller does nothing meanwhile (returns false).
function ttsPanelMayOpen() {
  if (ttsState.modelConfirmed) return true
  askConfirm(TTS_MODEL_PROMPT).then(yes => {
    if (!yes) return
    ttsState.modelConfirmed = true
    togglePanel('tts')
  })
  return false
}

function _ttsIsActive(status) {
  return ['uploading', 'queued', 'running', 'pausing', 'cancelling'].includes(String(status || ''))
}

function _setTtsControls(status = ttsState.status) {
  const active = _ttsIsActive(status)
  const paused = status === 'paused'
  const start = document.getElementById('tts-start-btn')
  const pause = document.getElementById('tts-pause-btn')
  const resume = document.getElementById('tts-resume-btn')
  const cancel = document.getElementById('tts-cancel-btn')
  if (start) {
    start.disabled = active || paused || !ttsState.engineReady
    start.textContent = active || paused ? 'กำลังอ่าน…' : 'เลือกไฟล์และอ่าน'
  }
  if (pause) pause.disabled = !(status === 'queued' || status === 'running')
  if (resume) resume.disabled = !(paused || status === 'pausing')
  if (cancel) cancel.disabled = !(active || paused)
  ttsState.busy = active || paused
}

function renderTtsState(job, error = '') {
  const statusEl = document.getElementById('tts-status')
  const progressEl = document.getElementById('tts-progress')
  const resultEl = document.getElementById('tts-result')
  const statsEl = document.getElementById('tts-result-stats')
  const pathEl = document.getElementById('tts-result-path')
  const warningEl = document.getElementById('tts-result-warning')
  if (!statusEl || !progressEl || !resultEl || !statsEl || !pathEl || !warningEl) return
  if (error) {
    ttsState.status = 'error'
    statusEl.textContent = error
    statusEl.classList.add('error')
    _setTtsControls('error')
    return
  }
  statusEl.classList.remove('error')
  const value = job || {}
  const status = String(value.status || ttsState.status || 'idle')
  ttsState.status = status
  if (value.job_id) ttsState.jobId = value.job_id
  if (value.output_path) ttsState.outputPath = value.output_path
  statusEl.textContent = value.error && status === 'error' ? `${value.message || 'ไม่สำเร็จ'}: ${value.error}` : (value.message || (status === 'idle' ? 'พร้อม' : status))
  if (status === 'error') statusEl.classList.add('error')
  const done = Number(value.done || 0)
  const total = Number(value.total || 0)
  const eta = Number(value.eta_sec || 0)
  progressEl.textContent = total
    ? `${value.source_name || 'ไฟล์'} · ชิ้น ${Math.min(done, total)}/${total}${eta > 0 && _ttsIsActive(status) ? ` · เหลือราว ${Math.max(1, Math.round(eta / 60))} นาที` : ''}`
    : ''
  _setTtsControls(status)
  if (status !== 'done') {
    resultEl.classList.remove('show')
    return
  }
  const warnings = Array.isArray(value.warnings) ? value.warnings : []
  const minutes = Number(value.duration_sec || 0) / 60
  statsEl.textContent = `${Number(value.total || 0)} ชิ้น · ความยาว ${minutes >= 1 ? minutes.toFixed(1) + ' นาที' : Math.round(Number(value.duration_sec || 0)) + ' วินาที'} · เสียง ${value.voice || '-'}`
  pathEl.textContent = ttsState.outputPath
  warningEl.textContent = warnings.length ? `⚠ ${warnings.join(' · ')}` : ''
  resultEl.classList.add('show')
}

function renderTtsVoices(payload) {
  const select = document.getElementById('tts-voice')
  const note = document.getElementById('tts-voices-note')
  const voices = Array.isArray(payload && payload.voices) ? payload.voices : []
  const engine = (payload && payload.engine) || {}
  ttsState.voices = voices
  ttsState.engineReady = !!engine.ready
  if (select) {
    const previous = select.value
    select.innerHTML = ''
    for (const voice of voices) {
      const option = document.createElement('option')
      option.value = voice.id
      option.textContent = voice.label || voice.id
      select.appendChild(option)
    }
    if (previous && voices.some(v => v.id === previous)) select.value = previous
    select.disabled = !voices.length
  }
  if (note) {
    note.textContent = !engine.ready
      ? `ยังใช้ไม่ได้: ${engine.reason || 'OmniVoice ยังไม่พร้อม'}`
      : (voices.length
        ? ''
        : `ยังไม่มีเสียง: ใส่ ref_voice.wav (โมโน 2–8 วินาที) และ ref_voice.txt (คำพูดในคลิปตรงตัว) ไว้ในโฟลเดอร์ใหม่ใต้ ${payload.voices_dir || 'workspace/text_to_speech/voices'} แล้วกดรีเฟรชเสียง`)
    note.classList.toggle('error', !engine.ready || !voices.length)
  }
  _setTtsControls(ttsState.status)
}

async function refreshTtsVoices() {
  if (!window.electronAPI || !window.electronAPI.ttsVoices) return
  try {
    const response = await window.electronAPI.ttsVoices()
    if (response && response.ok) renderTtsVoices(response)
    else renderTtsState(null, (response && response.error) || 'อ่านรายชื่อเสียงไม่สำเร็จ')
  } catch (err) {
    renderTtsState(null, `อ่านรายชื่อเสียงไม่สำเร็จ: ${err && err.message ? err.message : err}`)
  }
}

let ttsPollPromise = null
function _pollTtsJob() {
  if (!ttsPollPromise) ttsPollPromise = _pollTtsJobLoop().finally(() => { ttsPollPromise = null })
  return ttsPollPromise
}

async function _pollTtsJobLoop() {
  if (!ttsState.jobId || !window.electronAPI || !window.electronAPI.ttsStatus) return
  while (true) {
    await new Promise(resolve => setTimeout(resolve, 500))
    const response = await window.electronAPI.ttsStatus(ttsState.jobId)
    if (!response || !response.ok) throw new Error((response && response.error) || 'อ่านสถานะ Text to Speech ไม่สำเร็จ')
    const job = response.job || {}
    renderTtsState(job)
    if (['done', 'error', 'cancelled'].includes(job.status)) return job
  }
}

async function startTts() {
  if (ttsState.busy) return
  if (!ttsState.modelConfirmed) {
    renderTtsState(null, 'ยังไม่ได้ยืนยันการโหลดโมเดลเสียง — ปิดแล้วเปิดแท็บ TTS ใหม่เพื่อตอบคำถาม')
    return
  }
  if (!window.electronAPI || !window.electronAPI.ttsStart || !window.electronAPI.ttsStatus) {
    renderTtsState(null, 'Text to Speech ใช้งานไม่ได้ใน runtime นี้')
    return
  }
  const voice = (document.getElementById('tts-voice') || {}).value || ''
  const speed = Number((document.getElementById('tts-speed') || {}).value || 1.15)
  if (!voice) {
    renderTtsState(null, 'ยังไม่มีเสียงให้เลือก — ดูวิธีเพิ่มเสียงในข้อความใต้ช่องเสียง')
    return
  }
  ttsState.outputPath = ''
  ttsState.status = 'uploading'
  const resultEl = document.getElementById('tts-result')
  if (resultEl) resultEl.classList.remove('show')
  renderTtsState({ status: 'uploading', message: 'กำลังรับไฟล์…' })
  try {
    const started = await window.electronAPI.ttsStart(voice, speed)
    if (started && started.cancelled) {
      ttsState.status = 'idle'
      renderTtsState({ status: 'idle', message: 'พร้อม' })
      return
    }
    if (!started || !started.ok) throw new Error((started && started.error) || 'เริ่ม Text to Speech ไม่สำเร็จ')
    renderTtsState(started.job || {})
    if (!ttsState.jobId) throw new Error('ไม่ได้รับ Text to Speech job id')
    await _pollTtsJob()
  } catch (err) {
    renderTtsState(null, `Text to Speech ไม่สำเร็จ: ${err && err.message ? err.message : err}`)
  }
}

async function _ttsControl(name) {
  if (!ttsState.jobId || !window.electronAPI || !window.electronAPI[name]) return
  try {
    const response = await window.electronAPI[name](ttsState.jobId)
    if (response && response.job) renderTtsState(response.job)
    else if (response && !response.ok) renderTtsState(null, response.error || 'ส่งคำสั่งไม่สำเร็จ')
    if (ttsState.busy) _pollTtsJob().catch(err => renderTtsState(null, String(err && err.message || err)))
  } catch (err) {
    renderTtsState(null, String(err && err.message || err))
  }
}
const pauseTts = () => _ttsControl('ttsPause')
const resumeTts = () => _ttsControl('ttsResume')
const cancelTts = () => _ttsControl('ttsCancel')

function openTtsOutput() {
  if (!ttsState.outputPath) return
  wsSend({ type: 'open_with_os', path: ttsState.outputPath })
}

function updateTtsSpeedLabel() {
  const slider = document.getElementById('tts-speed')
  const label = document.getElementById('tts-speed-label')
  if (slider && label) label.textContent = `${Number(slider.value || 1.15).toFixed(2)}×`
}
// ── end Text to Speech ─────────────────────────────────────────────────────────

// ── Internet / Offline (Settings) ──────────────────────────────────────────────
// The switch shows the owner's saved choice (status.internet_enabled / internet_state.enabled), which is what
// binds or hides the web tools.  The header dot is separate: status.online, the server's periodic
// reachability check, display only.

const INTERNET_SAVING_TEXT = 'กำลังบันทึก…'
const INTERNET_SAVED_TEXT = 'บันทึกแล้ว ✓'
let internetEnabled = true
let internetPending = null

function renderInternetSwitch(enabled) {
  internetEnabled = !!enabled
  document.querySelectorAll('#internet-switch [data-internet]').forEach(button => {
    const selected = (button.dataset.internet === 'online') === internetEnabled
    button.classList.toggle('is-selected', selected)
    button.setAttribute('aria-checked', selected ? 'true' : 'false')
  })
}

function setInternet(online) {
  const status = document.getElementById('internet-status')
  if (online === internetEnabled && !internetPending) return
  internetPending = online
  if (status) { status.classList.remove('err'); status.textContent = INTERNET_SAVING_TEXT }
  const fail = text => {
    internetPending = null
    if (!status) return
    status.textContent = text
    status.classList.add('err')
  }
  if (!wsSend({ type: 'set_internet', online })) return fail('ส่งคำสั่งไม่สำเร็จ — ยังไม่ได้เชื่อมต่อกับ agent')
  setTimeout(() => { if (internetPending === online) fail('ไม่ได้รับคำตอบจาก agent — ลองใหม่อีกครั้ง') }, 8000)
}

function applyInternetState(ev) {
  const status = document.getElementById('internet-status')
  internetPending = null
  renderInternetSwitch(ev.enabled)
  if (!status) return
  const error = String(ev.error || '')
  if (error) {
    status.textContent = error === 'agent is busy' ? 'agent กำลังทำงาน — รอให้เสร็จก่อนแล้วลองใหม่' : error
    status.classList.add('err')
    return
  }
  status.classList.remove('err')
  status.textContent = INTERNET_SAVED_TEXT
  setTimeout(() => { if (status.textContent === INTERNET_SAVED_TEXT) status.textContent = '' }, 2500)
}

// ── OCR engine (Settings) ──────────────────────────────────────────────────────
// One engine for every OCR the agent does (images, PDFs, PDF -> Markdown, screen reading).  The switch shows the
// saved choice (status.ocr_engine / ocr_engine_state.engine); a button is disabled while its engine cannot run
// (status.ocr_engines[name].available) and says why in its tooltip.  If the saved engine is not the one really in
// use (ocr_effective), the status line says so instead of letting the switch claim it.

const OCR_TITLES = {
  apple: 'Apple Vision (ค่าเริ่มต้น) — อ่านได้ทุกแบบ: ภาพถ่าย สกรีนช็อต ลายมือ ภาษาอังกฤษ',
  openthai: 'OpenThai 2.0 — เร็วกว่า ~5 เท่า ใช้ CPU แม่นกว่ากับเอกสารสแกนไทยแบบตัวพิมพ์ (ลายมือ/ภาพถ่ายอ่อน)',
}
const OCR_LABELS = { apple: 'Apple Vision', openthai: 'OpenThai' }
let ocrEngine = 'apple'
let ocrPending = null
let ocrNotice = ''   // the "saved engine is not the one in use" line this section wrote itself; nothing else may be overwritten

function renderOcrSwitch(engine, engines, effective) {
  ocrEngine = engine === 'openthai' ? 'openthai' : 'apple'
  document.querySelectorAll('#ocr-switch [data-ocr]').forEach(button => {
    const name = button.dataset.ocr
    const selected = name === ocrEngine
    const info = engines && engines[name]
    const usable = !info || info.available
    button.classList.toggle('is-selected', selected)
    button.setAttribute('aria-checked', selected ? 'true' : 'false')
    button.disabled = !usable && !selected
    button.title = usable ? OCR_TITLES[name] : `${OCR_TITLES[name]} — ยังไม่พร้อม: ${info.detail || 'ใช้ไม่ได้'}`
  })
  // Runs on every /status frame: it may only replace an empty line or its own notice, never a refusal or "saved".
  const status = document.getElementById('ocr-status')
  if (status && !ocrPending && (!status.textContent || status.textContent === ocrNotice)) {
    const mismatch = effective && effective !== ocrEngine
    ocrNotice = mismatch ? `${OCR_LABELS[ocrEngine]} ใช้ไม่ได้ตอนนี้ — กำลังใช้ ${OCR_LABELS[effective]} แทน` : ''
    status.textContent = ocrNotice
    status.classList.toggle('err', !!mismatch)
  }
}

function setOcrEngine(engine) {
  const status = document.getElementById('ocr-status')
  if (engine === ocrEngine && !ocrPending) return
  ocrPending = engine
  if (status) { status.classList.remove('err'); status.textContent = INTERNET_SAVING_TEXT }
  const fail = text => {
    ocrPending = null
    if (!status) return
    status.textContent = text
    status.classList.add('err')
  }
  if (!wsSend({ type: 'set_ocr_engine', engine })) return fail('ส่งคำสั่งไม่สำเร็จ — ยังไม่ได้เชื่อมต่อกับ agent')
  setTimeout(() => { if (ocrPending === engine) fail('ไม่ได้รับคำตอบจาก agent — ลองใหม่อีกครั้ง') }, 8000)
}

function applyOcrState(ev) {
  const status = document.getElementById('ocr-status')
  ocrPending = null
  const error = String(ev.error || '')
  renderOcrSwitch(ev.engine, ev.engines, ev.effective)
  if (!status) return
  if (error) {
    status.textContent = error === 'agent is busy' ? 'agent กำลังทำงาน — รอให้เสร็จก่อนแล้วลองใหม่' : error
    status.classList.add('err')
    return
  }
  status.classList.remove('err')
  status.textContent = INTERNET_SAVED_TEXT
  setTimeout(() => { if (status.textContent === INTERNET_SAVED_TEXT) status.textContent = '' }, 2500)
}

// ── Status ─────────────────────────────────────────────────────────────────────

function applyStatus(s) {
  setDot('dot-mlx', 'lbl-mlx', s.server_up, mlxLabel(s.mlx_url))
  setDot('dot-net', 'lbl-net', s.online, 'Internet')
  if (typeof s.internet_enabled === 'boolean' && !internetPending) renderInternetSwitch(s.internet_enabled)
  if (!ocrPending && typeof s.ocr_engine === 'string') renderOcrSwitch(s.ocr_engine, s.ocr_engines, s.ocr_effective)
  setModelLabel(s.model)
  // Restore handoff label first (takes precedence); else fall back to skill.
  currentHandoffLabel = s.handoff_label || ''
  currentSkill = currentHandoffLabel ? '' : (s.skill || '')
  updateSkillBadge(currentHandoffLabel || currentSkill)
  if (s.builtin_cmds) builtinCmds = s.builtin_cmds
  if (s.skills) {
    availableSkills = s.skills
    buildSkillMenu()
  }
}

function setDot(dotId, lblId, up, label) {
  const dot = document.getElementById(dotId)
  dot.className = 'dot ' + (up ? 'green' : 'red')
  document.getElementById(lblId).textContent = label
}

// mlxLabel(url) and shortModelName(model) are defined in lib/format.js (loaded
// as a global via <script> before this file).

// The local model the agent actually calls (config.MODEL, sent in the status payload).
// Show the short name in the header; full id on hover. Empty model → label stays blank
// (CSS hides it).
let backgroundModelStatusTimer = null  // 30 s status check that runs whatever panel is open
let unsupportedServerModel = ''  // set while the shared server runs a model this app does not support
function setModelLabel(model) {
  const el = document.getElementById('lbl-model')
  if (!el) return
  el.classList.toggle('warn', !!unsupportedServerModel)
  if (unsupportedServerModel) {
    const name = unsupportedServerModel.split('/').pop()
    el.textContent = '⚠ ' + shortModelName(unsupportedServerModel)
    el.title = `server ใช้ ${name} ที่ TH ไม่รองรับ`
    return
  }
  if (!model) { el.textContent = ''; el.title = 'local model'; return }
  el.textContent = shortModelName(model)
  el.title = 'local model: ' + model
}

function updateSkillBadge(skill) {
  const b = document.getElementById('skill-badge')
  if (skill) { b.textContent = '/' + skill; b.style.display = 'inline' }
  else b.style.display = 'none'
}

// ── System telemetry / turn phase ──────────────────────────────────────────────

function applySystemTelemetry(ev) {
  const text = document.getElementById('telemetry-text')
  if (text) text.textContent = systemTelemetryText(ev)
  if (Number.isFinite(ev.ctx_tokens) && Number.isFinite(ev.ctx_max_tokens) && ev.ctx_max_tokens > 0) {
    renderCtxBar(ev.ctx_tokens, ev.ctx_max_tokens, ev.ctx_system_tokens, ev.ctx_tool_tokens)
  }
  renderCompactPercent(ev.ctx_compact_percent)
}

function setPhase(_label, active) {
  // Full-mode turn progress already lives inside the thinking bubble. Keep only
  // the cancellation-state guard here; the bar above the composer is reserved
  // for host telemetry so chat progress is never duplicated there.
  if (cancelPending && active) return
  if (!active) cancelPending = false
}

// ── Activity ───────────────────────────────────────────────────────────────────
// Newest turn first, newest call first inside a turn. lib/activity_log.js owns the
// data (ordering, caps, result matching); this only draws it and keeps the reader's
// scroll position steady while new rows arrive above.

const activityModel = ActivityLog.createActivityModel({ maxTurns: 100, maxEntries: MAX_ACTIVITY })
const activityOpen = new Set()   // disclosure keys the user expanded
const runningTools = new Map()   // call_id -> tool name, for the plain-text status line

function clearActivity() {
  activityModel.clear()
  runningTools.clear()
  renderActivity()
}

// actTimestamp(date) is defined in lib/format.js (loaded as a global via <script>
// before this file).
function _actTs() {
  return actTimestamp(new Date())
}

function addActivitySeparator() {
  activityModel.startTurn(_actTs())
  renderActivity()
}

const TOOL_ICONS = {
  web_search: '🔍', browse_url: '🌐', browser_use: '🌐', recall_web: '📋',
  read_file: '📖', edit: '✏️', bash: '⚡',
  python_exec: '🐍', create_plan: '📋', remember: '🧠',
  research_orchestrator: '🔬', plot: '📊', read_image: '🖼', computer: '🖥',
  speak: '🔊', awake: '⏰', mcp_list_tools: '🔌', mcp_call_tool: '🔌',
  mcp_add_server: '🔌', mcp_remove_server: '🔌',
}

function addActivity(name, detail, callId = '', args = '') {
  activityModel.addCall({
    callId: callId || `local-${Date.now()}-${Math.random().toString(16).slice(2)}`,
    name, detail, args, ts: _actTs(),
  })
  renderActivity()
}

function finishActivity(ev) {
  activityModel.finishCall({
    callId: ev.call_id, status: ev.status, preview: ev.preview, truncated: ev.truncated,
  })
  renderActivity()
}

function addPlanBlock(steps) {
  activityModel.addPlan(steps, _actTs())
  renderActivity()
}

const ACTIVITY_STATUS_WORDS = {
  running: 'กำลังทำงาน', returned: 'เสร็จแล้ว', failed: 'ไม่สำเร็จ', blocked: 'ถูกบล็อก',
}

function _activityText(parent, key, value, cls) {
  const d = ActivityLog.describeText(value)
  if (!d.collapsed) {
    const el = document.createElement('div')
    el.className = cls
    el.textContent = d.full
    parent.appendChild(el)
    return
  }
  const details = document.createElement('details')
  details.className = 'act-disclosure'
  if (activityOpen.has(key)) details.open = true
  details.addEventListener('toggle', () => {
    if (details.open) activityOpen.add(key)
    else activityOpen.delete(key)
  })
  const summary = document.createElement('summary')
  const compact = document.createElement('span')
  compact.className = `${cls} act-compact`
  compact.textContent = d.compact
  const more = document.createElement('span')
  more.className = 'act-more'
  more.textContent = 'มีต่อ · แสดงเพิ่มเติม'
  const less = document.createElement('span')
  less.className = 'act-less'
  less.textContent = 'ย่อ'
  summary.append(compact, more, less)
  const full = document.createElement('pre')
  full.className = `${cls} act-full`
  full.textContent = d.full
  details.append(summary, full)
  parent.appendChild(details)
}

function _activityHead(icon, label, ts, status) {
  const head = document.createElement('div')
  head.className = 'act-name'
  head.append(document.createTextNode(`${icon} ${label}`))
  if (status) {
    const badge = document.createElement('span')
    badge.className = `act-status act-status-${status}`
    badge.textContent = ACTIVITY_STATUS_WORDS[status] || status
    head.appendChild(badge)
  }
  const stamp = document.createElement('span')
  stamp.className = 'act-ts'
  stamp.textContent = ts
  head.appendChild(stamp)
  return head
}

function renderActivity() {
  const list = document.getElementById('activity-list')
  if (!list) return
  const wasAtTop = list.scrollTop <= 48
  const prevTop = list.scrollTop
  const prevHeight = list.scrollHeight
  const frag = document.createDocumentFragment()
  for (const turn of activityModel.snapshot()) {
    const card = document.createElement('div')
    card.className = 'act-turn'
    const sep = document.createElement('div')
    sep.className = 'act-sep'
    sep.textContent = `─── ${turn.ts} ───`
    card.appendChild(sep)
    for (const e of turn.entries) {
      const el = document.createElement('div')
      el.className = 'act-item'
      if (e.kind === 'plan') {
        el.appendChild(_activityHead('📋', `แผน · ${e.steps.length} ขั้นตอน`, e.ts, ''))
        e.steps.forEach((step, i) => {
          const row = document.createElement('div')
          row.className = 'act-detail'
          row.textContent = `⎿ ${i + 1}. ${step}`
          el.appendChild(row)
        })
      } else {
        el.appendChild(_activityHead(TOOL_ICONS[e.name] || '⚙', e.name, e.ts, e.status))
        if (e.args) _activityText(el, `${e.id}:args`, e.args, 'act-detail')
        else if (e.detail) _activityText(el, `${e.id}:detail`, `⎿ ${e.detail}`, 'act-detail')
        if (e.preview) _activityText(el, `${e.id}:result`, e.preview, 'act-result')
        if (e.truncated) {
          const note = document.createElement('div')
          note.className = 'act-source-truncated'
          note.textContent = 'ผลลัพธ์ถูกย่อ · แสดงเฉพาะส่วนต้น'
          el.appendChild(note)
        }
      }
      card.appendChild(el)
    }
    frag.appendChild(card)
  }
  list.replaceChildren(frag)
  list.scrollTop = wasAtTop ? 0 : Math.max(0, prevTop + (list.scrollHeight - prevHeight))
}

// ── Messages ───────────────────────────────────────────────────────────────────

function agentLabel() {
  // Handoff persona (e.g. "Agent_Invest") takes precedence over the default
  // 'Agent' / 'Agent|<skill>' label.
  return currentHandoffLabel || (currentSkill ? 'Agent|' + currentSkill : 'Agent')
}

function addMessage(role, content, userLabel = 'You') {
  const box = document.getElementById('messages')
  const labels = { user: userLabel, agent: agentLabel(), error: '⚠ Error' }
  const wrap = document.createElement('div')
  wrap.className = `msg ${role}`
  const body = role === 'agent' ? renderMarkdown(content) : esc(content)
  wrap.innerHTML = `
    <div class="msg-label">${labels[role] || role}</div>
    <div class="msg-bubble">${body}</div>
  `
  box.appendChild(wrap)
  if (role === 'agent') {
    highlightChildren(wrap)  // syntax-highlight fenced code blocks
    if (!firstAgentBubbleThisTurn) firstAgentBubbleThisTurn = wrap.querySelector('.msg-bubble')
  }
  box.scrollTop = box.scrollHeight
}

function renderMarkdown(text) {
  return DOMPurify.sanitize(marked.parse(text))
}

function addSystem(text) {
  const box = document.getElementById('messages')
  const el = document.createElement('div')
  el.className = 'msg system'
  el.innerHTML = `<div class="msg-bubble">— ${esc(text)} —</div>`
  box.appendChild(el)
  box.scrollTop = box.scrollHeight
}

function clearMessages() {
  document.getElementById('messages').innerHTML = ''
  thinkingEl = null
}

// ── Streaming response helpers ─────────────────────────────────────────────────

function startStreamingBubble() {
  if (!thinkingEl) showThinking()
  clearWaitingSummary()
  thinkingEl.classList.add('streaming')
  const bubble = thinkingEl.querySelector('.msg-bubble')
  bubble.className = 'msg-bubble stream-bubble'
  bubble.innerHTML = '<span class="stream-text"></span><span class="stream-cursor">▋</span>'
  streamingActive = true
}

function appendStreamToken(text) {
  if (!thinkingEl) return
  const span = thinkingEl.querySelector('.stream-text')
  if (span) {
    // Skip leading whitespace until real content arrives
    if (!span.textContent && !text.trim()) return
    span.textContent += text
  }
  const box = document.getElementById('messages')
  box.scrollTop = box.scrollHeight
}

function appendWebRefs(refs) {
  if (!refs || refs.length === 0) return
  const messages = document.getElementById('messages')
  // Prefer this turn's first/main answer bubble — a turn can render several
  // bubbles now ('(ต่อ)' continuations), and refs always arrive last, so
  // falling back to the last bubble in the DOM would misattach citations.
  let targetBubble = firstAgentBubbleThisTurn
  if (!targetBubble) {
    const agentMsgs = messages.querySelectorAll('.msg.agent')
    if (!agentMsgs.length) return
    targetBubble = agentMsgs[agentMsgs.length - 1].querySelector('.msg-bubble')
  }
  if (!targetBubble) return
  const items = refs.map(r => `<li><a href="${safeHref(r.url)}" target="_blank">${esc(r.title || r.url)}</a></li>`).join('')
  const block = document.createElement('details')
  block.className = 'web-refs'
  block.innerHTML = `<summary>📎 แหล่งอ้างอิง (${refs.length} ลิงก์)</summary><ul>${items}</ul>`
  targetBubble.appendChild(block)
  messages.scrollTop = messages.scrollHeight
}

function finalizeStreaming(content) {
  if (!thinkingEl) return
  thinkingEl.classList.remove('streaming')
  const bubble = thinkingEl.querySelector('.msg-bubble')
  bubble.className = 'msg-bubble'
  bubble.innerHTML = renderMarkdown(content)
  highlightChildren(bubble)  // syntax-highlight fenced code blocks (full content is in now)
  if (!firstAgentBubbleThisTurn) firstAgentBubbleThisTurn = bubble
  thinkingEl = null  // detach — element stays in DOM as the final message
  streamingActive = false
  document.getElementById('messages').scrollTop = document.getElementById('messages').scrollHeight
}

function discardStreaming() {
  streamingActive = false
  clearWaitingSummary()
  removeThinking()
  showThinking()
}

function showThinking() {
  removeThinking()
  const box = document.getElementById('messages')
  thinkingEl = document.createElement('div')
  thinkingEl.className = 'msg agent'
  thinkingEl.innerHTML = `
    <div class="msg-label">${agentLabel()}</div>
    <div class="msg-bubble thinking-bubble">
      <div class="ts-main">
        <span class="ts-label">กำลังคิด…</span>
      </div>
      <div class="ts-sub" style="display:none">
        <span class="ts-arrow">⎿</span>
        <span class="ts-detail"></span>
      </div>
    </div>
  `
  box.appendChild(thinkingEl)
  box.scrollTop = box.scrollHeight
}

function removeThinking() {
  clearWaitingSummary()
  if (thinkingEl) { thinkingEl.remove(); thinkingEl = null }
}

function scheduleWaitingSummary() {
  clearWaitingSummary()
  const q = pendingTurnQuery
  if (!q) return
  waitingSummaryTimer = setTimeout(() => {
    if (!thinkingEl || streamingActive || currentToolName) return
    updateThinkingSub(summarizeWaitingQuery(q))
  }, THINKING_SUMMARY_DELAY_MS)
}

function clearWaitingSummary() {
  if (waitingSummaryTimer) {
    clearTimeout(waitingSummaryTimer)
    waitingSummaryTimer = null
  }
}

function updateThinkingLabel(label) {
  if (cancelPending || !thinkingEl) return  // keep "stopping…" pinned during cancel drain
  const el = thinkingEl.querySelector('.ts-label')
  if (el) el.textContent = label
}

function updateThinkingSub(msg) {
  if (cancelPending || !thinkingEl) return  // keep "stopping…" pinned during cancel drain
  const el = thinkingEl.querySelector('.ts-detail')
  const sub = thinkingEl.querySelector('.ts-sub')
  if (el) el.textContent = msg || ''
  if (sub) sub.style.display = msg ? '' : 'none'
}

// ── Send ───────────────────────────────────────────────────────────────────────

function sendMessage() {
  const inp = document.getElementById('input')
  const q = inp.value.trim()
  hideSuggestions()
  if ((!q && !attachedFilePath) || !wsConnected || isBusy) return

  // "/skill <instruction>" for a known skill is one turn under that skill (mentions
  // included); a bare "/skill" still toggles the persistent mode below.
  const skillCall = window.WorkspaceMentions
    ? window.WorkspaceMentions.parseSkillInvocation(q, availableSkills.map(s => s.name || s))
    : null
  const queryText = skillCall ? skillCall.instruction : q

  if (q.startsWith('/') && !skillCall) {
    const cmd = q.toLowerCase()
    if (cmd === '/clear') { sendClear(); inp.value = ''; autoResize(inp); return }
    if (cmd === '/exit' || cmd === '/quit') {
      // Progressive back-out: inside a skill OR a handoff persona → leave that
      // mode (backend's toggle_skill('exit') already closes either, see
      // agent_server.py); only quit the app once neither is active.
      if (currentSkill || currentHandoffLabel) {
        addMessage('user', q)
        wsSend({ type: 'command', cmd: '/exit' })
      } else if (window.electronAPI && window.electronAPI.requestExit) {
        window.electronAPI.requestExit()
      }
      inp.value = ''; autoResize(inp); return
    }
    addMessage('user', q)
    wsSend({ type: 'command', cmd: q })
    inp.value = ''; autoResize(inp)
    // Slow blocking commands hold the server's _busy lock — lock the input too, or
    // the user can fire a query that the server rejects with a confusing
    // "agent กำลังทำงานอยู่" while the UI shows no busy state. The matching response
    // events (compact_result / memory_ok) and 'error' all clear it.
    if (cmd === '/compact') { setBusy(true); showThinking(); updateThinkingLabel('กำลังบีบอัด context…') }
    else if (cmd === '/history') { setBusy(true); showThinking(); updateThinkingLabel('กำลังโหลดความจำ…') }
    return
  }

  const mentionFiles = editAccessState.focus_folder ? focusMentionFiles : workspaceMentionFiles
  const mentionPaths = window.WorkspaceMentions
    ? window.WorkspaceMentions.extractMentionPaths(queryText, mentionFiles)
    : []
  const workspaceMentions = editAccessState.focus_folder ? [] : mentionPaths
  const turnAttachment = attachedFilePath
  const turnAttachments = turnAttachment ? [turnAttachment] : []
  const effectiveAttachments = window.PinnedFiles
    ? window.PinnedFiles.withoutPinned(turnAttachments, pinnedFiles)
    : turnAttachments.filter(p => !pinnedFiles.includes(p))
  const currentQuestion = queryText || (turnAttachment ? 'สรุปไฟล์ที่แนบมาให้หน่อย' : '')
  const content = effectiveAttachments.length
    ? (currentQuestion ? `${currentQuestion}\n\n${_fileHint(effectiveAttachments[0])}` : _fileHint(effectiveAttachments[0]))
    : currentQuestion
  const displayContent = turnAttachment
    ? (q ? `${q}  📎 ${turnAttachment.split('/').pop()}` : `📎 ${turnAttachment.split('/').pop()}`)
    : q
  pendingTurnQuery = content
  addMessage('user', displayContent)
  inp.value = ''; autoResize(inp)
  setAttachment(null)
  setBusy(true)
  const payload = {
    type: 'query',
    content,
    user_query: currentQuestion,
    attached_files: turnAttachments,
    pinned_files: pinnedFiles.slice(),
  }
  if (editAccessState.focus_folder) payload.focus_mentions = mentionPaths
  else Object.assign(payload, { workspace_mentions: workspaceMentions })
  if (skillCall) payload.skill_once = skillCall.name
  wsSend(payload)
}

function sendClear() {
  if (!wsConnected) return
  wsSend({ type: 'command', cmd: '/clear' })
}

// ── File attachment ────────────────────────────────────────────────────────────

function setAttachment(filePath) {
  attachedFilePath = filePath
  const badge = document.getElementById('file-badge')
  const name  = document.getElementById('file-badge-name')
  if (filePath) {
    name.textContent = filePath.split('/').pop()
    name.title = filePath
    badge.style.display = 'flex'
  } else {
    badge.style.display = 'none'
    name.textContent = ''
    name.title = ''
  }
}

async function handleUpload() {
  if (!window.electronAPI) return
  const filePath = await window.electronAPI.showOpenDialog()
  if (filePath) setAttachment(filePath)
}

function _renderPinnedChips() {
  const badge = document.getElementById('pin-badge')
  const list = document.getElementById('pin-badge-list')
  const count = document.getElementById('pin-count')
  if (!badge || !list || !count) return
  count.textContent = `${pinnedFiles.length}/${PIN_MAX}`
  if (pinnedFiles.length === 0) {
    badge.style.display = 'none'
    list.replaceChildren()
    return
  }
  badge.style.display = 'flex'
  list.replaceChildren()
  pinnedFiles.forEach((p, i) => {
    const chip = document.createElement('span')
    chip.className = 'pin-chip'
    chip.title = p
    const label = document.createElement('span')
    label.textContent = p.split('/').pop()
    chip.appendChild(label)

    const remove = document.createElement('button')
    remove.className = 'file-chip-remove'
    remove.type = 'button'
    remove.title = 'Unpin ไฟล์นี้'
    remove.dataset.idx = String(i)
    remove.textContent = '✕'
    remove.addEventListener('click', () => removePinnedFile(i))
    chip.appendChild(remove)
    list.appendChild(chip)
  })
}

function addPinnedFiles(filePaths) {
  const merged = window.PinnedFiles
    ? window.PinnedFiles.mergePinned(pinnedFiles, filePaths, PIN_MAX)
    : { files: pinnedFiles.concat((filePaths || []).slice(0, PIN_MAX - pinnedFiles.length)), rejectedCount: 0 }
  pinnedFiles = merged.files
  _renderPinnedChips()
  if (merged.rejectedCount > 0) {
    addSystem(`📌 Pin ได้สูงสุด ${PIN_MAX} ไฟล์ — ไม่ได้ Pin อีก ${merged.rejectedCount} ไฟล์`)
  }
}

function removePinnedFile(index) {
  if (index < 0 || index >= pinnedFiles.length) return
  pinnedFiles.splice(index, 1)
  _renderPinnedChips()
}

function clearPinnedFiles() {
  pinnedFiles = []
  _renderPinnedChips()
}

async function handlePinFiles() {
  if (!window.electronAPI || !window.electronAPI.showPinDialog) return
  const result = await window.electronAPI.showPinDialog()
  const filePaths = result && Array.isArray(result.paths) ? result.paths : []
  if (filePaths.length > 0) addPinnedFiles(filePaths)
  if (result && result.rejected > 0) {
    addSystem(`📌 ข้าม ${result.rejected} ไฟล์ที่เลือกไม่ได้`)
  }
}

function sendCancel() {
  if (!wsConnected || !currentRunId) return
  wsSend({ type: 'command', cmd: 'cancel', run_id: currentRunId })
  // Cancel is not instant — the running turn only stops once it reaches the next
  // checkpoint, which can take a moment (mid token-gen or mid web_search). Without
  // feedback the click feels like nothing happened. Acknowledge it immediately
  // in the thinking bubble and disable the button so a frustrated user can't spam
  // more cancels. The bar above the composer is reserved for host telemetry.
  setPhase('กำลังหยุด… รอสักครู่', true)
  clearWaitingSummary()
  updateThinkingLabel('กำลังหยุด…')
  updateThinkingSub('รอสักครู่ กำลังหยุดการทำงาน')
  cancelPending = true  // set AFTER the calls above so they aren't blocked by their own guard
  const btn = document.getElementById('cancel-btn')
  if (btn) btn.disabled = true
}

function showCancelButton(visible) {
  const btn = document.getElementById('cancel-btn')
  if (!btn) return
  btn.style.display = visible ? '' : 'none'
  // Re-enable on each new turn — a prior cancel leaves it disabled (see sendCancel).
  if (visible) btn.disabled = false
}

function setBusy(busy) {
  isBusy = busy
  document.getElementById('send-btn').disabled = busy
  document.getElementById('input').disabled = busy
}

// ── Files ──────────────────────────────────────────────────────────────────────

const FILE_ICONS = {
  md: '📄', txt: '📄', json: '📋', py: '🐍', js: '📜',
  csv: '📊', png: '🖼', jpg: '🖼', jpeg: '🖼', gif: '🖼',
  webp: '🖼', svg: '🖼', pdf: '📕', sh: '⚡',
}

function fileIcon(entry) {
  if (entry.type === 'dir') return '📂'
  const ext = entry.name.split('.').pop().toLowerCase()
  return FILE_ICONS[ext] || '📄'
}

// A folder that is mostly pictures (or any folder in Preview mode) shows small previews / icons instead of bare names.
function isImageEntry(entry) {
  return !!entry && entry.type !== 'dir' && _ATTACH_IMAGE_EXT.has('.' + String(entry.name || '').split('.').pop().toLowerCase())
}

const FILE_VIEW_MODES = ['auto', 'list', 'preview']
let fileViewMode = 'auto'  // auto: mostly-pictures folders show previews | list: names only | preview: icon view of every entry
try { const saved = localStorage.getItem('endeavor-file-view'); if (FILE_VIEW_MODES.includes(saved)) fileViewMode = saved } catch {}
const lastFileRender = {}  // scope -> last renderFiles arguments, so switching the mode redraws without asking the server

function shouldShowThumbGrid(files, mode = fileViewMode) {
  const plain = (files || []).filter(f => f.type !== 'dir')
  const pictures = plain.filter(isImageEntry).length
  if (mode === 'list') return false
  if (mode === 'preview') return (files || []).length > 0
  return plain.length > 0 && pictures * 2 >= plain.length
}

function setFileViewMode(mode) {
  if (!FILE_VIEW_MODES.includes(mode)) return
  fileViewMode = mode
  try { localStorage.setItem('endeavor-file-view', mode) } catch {}
  syncFileViewButtons()
  for (const args of Object.values(lastFileRender)) renderFiles(...args)
}

function syncFileViewButtons() {
  document.querySelectorAll('.view-mode-btn').forEach(button => {
    const on = button.dataset.viewMode === fileViewMode
    button.classList.toggle('active', on)
    button.setAttribute('aria-pressed', String(on))
  })
}

function buildImageTile(entry, scope) {
  const tile = document.createElement('div')
  tile.className = 'file-tile'
  tile.title = entry.name
  const frame = document.createElement('div')
  frame.className = 'file-tile-frame'
  const isDir = entry.type === 'dir'
  if (isDir || !isImageEntry(entry)) {
    frame.textContent = fileIcon(entry)        // folders and non-pictures: their type icon
  } else {
    const image = document.createElement('img')
    image.alt = entry.name
    image.loading = 'lazy'
    image.decoding = 'async'
    image.addEventListener('error', () => { image.remove(); frame.textContent = '🖼' })  // e.g. HEIC the webview cannot draw
    image.src = localFileUrl(entry.path)
    frame.appendChild(image)
  }
  const name = document.createElement('div')
  name.className = 'file-tile-name'
  name.textContent = entry.name
  const del = document.createElement('button')
  del.className = 'file-tile-del'
  del.type = 'button'
  del.title = 'ลบไฟล์'
  del.textContent = '🗑'
  del.addEventListener('click', (e) => { e.stopPropagation(); deleteWorkspaceFile(entry.path, entry.name, scope) })
  tile.appendChild(frame)
  tile.appendChild(name)
  if (!isDir) tile.appendChild(del)          // folders are never deleted from here
  tile.onclick = () => wsSend({ type: 'open_file', path: entry.path, scope })
  return tile
}

function renderFiles(files, currentPath, root, scope = 'workspace') {
  lastFileRender[scope] = [files, currentPath, root, scope]
  const isFocus = scope === 'focus'
  const list = document.getElementById(isFocus ? 'focus-file-list' : 'file-list')
  list.innerHTML = ''

  // Update breadcrumb
  const crumb = document.getElementById(isFocus ? 'focus-files-path' : 'files-crumb')
  const backBtn = document.getElementById(isFocus ? 'focus-files-back' : 'files-back')
  if (root && currentPath) {
    const rel = currentPath === root ? (isFocus ? 'Active Workspace' : 'workspace') : currentPath.replace(root, '').replace(/^\//, '')
    if (crumb) crumb.textContent = rel || (isFocus ? 'Active Workspace' : 'workspace')
    if (backBtn) backBtn.style.display = currentPath !== root ? 'inline' : 'none'
  } else if (crumb && isFocus) {
    crumb.textContent = 'No Active Workspace'
  }

  if (!files.length) {
    list.innerHTML = `<div class="${isFocus ? 'focus-empty' : 'files-empty'}">${isFocus && !root ? 'ยังไม่ได้ตั้ง Active Workspace' : 'โฟลเดอร์ว่างเปล่า'}</div>`
    return
  }
  const grid = shouldShowThumbGrid(files)
  list.classList.toggle('thumbs', grid)
  let tileBox = null
  for (const f of files) {
    if (grid && (fileViewMode === 'preview' || isImageEntry(f))) {
      if (!tileBox) { tileBox = document.createElement('div'); tileBox.className = 'file-tiles'; list.appendChild(tileBox) }
      tileBox.appendChild(buildImageTile(f, scope))
      continue
    }
    const el = document.createElement('div')
    el.className = 'file-item'
    const sizeStr = f.type === 'dir' ? '' : fmtSize(f.size)
    const actions = f.type === 'dir' ? '' : `
      <span class="file-actions">
        <button class="file-act" data-act="edit" title="แก้ไขด้วยแอปของระบบ">✏️</button>
        <button class="file-act" data-act="del" title="ลบไฟล์">🗑</button>
      </span>`
    el.innerHTML = `
      <span class="file-icon">${fileIcon(f)}</span>
      <span class="file-name" title="${esc(f.path)}">${esc(f.name)}</span>
      ${actions}
      <span class="file-size">${sizeStr}</span>
    `
    el.onclick = () => wsSend({ type: 'open_file', path: f.path, scope })
    // stopPropagation so the action click doesn't also trigger the row's open_file
    const editBtn = el.querySelector('[data-act="edit"]')
    const delBtn = el.querySelector('[data-act="del"]')
    if (editBtn) editBtn.onclick = (e) => { e.stopPropagation(); editWorkspaceFile(f.path, scope) }
    if (delBtn) delBtn.onclick = (e) => { e.stopPropagation(); deleteWorkspaceFile(f.path, f.name, scope) }
    list.appendChild(el)
  }
}

async function editWorkspaceFile(filePath, scope = 'workspace') {
  if (!window.electronAPI || !window.electronAPI.editFile) return
  const err = await window.electronAPI.editFile(filePath)
  if (err) addSystem('เปิดไฟล์เพื่อแก้ไขไม่ได้: ' + err)
}

async function deleteWorkspaceFile(filePath, name, scope = 'workspace') {
  if (!window.electronAPI || !window.electronAPI.deleteFile) return
  const res = await window.electronAPI.deleteFile(filePath)  // native confirm happens in main
  if (res && res.deleted) {
    addSystem('ลบไฟล์แล้ว: ' + name)
    wsSend({
      type: 'get_files',
      path: scope === 'focus' ? (focusDirPath || focusRoot) : (currentDirPath || workspaceRoot),
      scope,
    })  // refresh list from disk
    wsSend({ type: scope === 'focus' ? 'get_focus_mentions' : 'get_workspace_mentions' })
  } else if (res && res.error) {
    addSystem('ลบไม่ได้: ' + res.error)
  }
}

function navigateUp(scope = 'workspace') {
  const current = scope === 'focus' ? focusDirPath : currentDirPath
  const root = scope === 'focus' ? focusRoot : workspaceRoot
  if (!current || current === root) return
  const parent = current.split('/').slice(0, -1).join('/') || root
  const target = parent.startsWith(root) ? parent : root
  wsSend({ type: 'get_files', path: target, scope })
}

// ── File modal ─────────────────────────────────────────────────────────────────

let _modalRaw = null  // original file text — rendered HTML loses the source, so copy uses this

// Extension → highlight.js language. Anything here is syntax-highlighted; .md is
// rendered as markdown (tables/headings); .csv becomes a table; the rest stay plain.
const _CODE_LANG = {
  py:'python', pyw:'python', js:'javascript', mjs:'javascript', cjs:'javascript',
  ts:'typescript', jsx:'javascript', tsx:'typescript', json:'json', jsonl:'json',
  html:'xml', htm:'xml', xml:'xml', svg:'xml', css:'css', scss:'scss', less:'less',
  sh:'bash', bash:'bash', zsh:'bash', yml:'yaml', yaml:'yaml', toml:'ini', ini:'ini',
  cfg:'ini', conf:'ini', env:'ini', sql:'sql', java:'java', c:'c', h:'c', cpp:'cpp',
  cc:'cpp', hpp:'cpp', go:'go', rs:'rust', rb:'ruby', php:'php', swift:'swift',
  kt:'kotlin', r:'r', lua:'lua', pl:'perl', dockerfile:'dockerfile', makefile:'makefile',
}
const _MD_EXT = new Set(['md', 'markdown', 'mdown', 'mkd'])

function highlightChildren(root) {
  if (typeof hljs === 'undefined') return
  root.querySelectorAll('pre code').forEach(el => { try { hljs.highlightElement(el) } catch (e) {} })
}

// Quote-aware CSV parse (handles commas + newlines inside "..." and "" escapes).
function parseCSV(text) {
  const rows = []
  let row = [], field = '', inQ = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (inQ) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++ } else inQ = false }
      else field += c
    } else if (c === '"') inQ = true
    else if (c === ',') { row.push(field); field = '' }
    else if (c === '\n') { row.push(field); rows.push(row); row = []; field = '' }
    else if (c !== '\r') field += c
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row) }
  return rows.filter(r => !(r.length === 1 && r[0] === ''))
}

// Build an HTML table directly (not via markdown) so cell content with | or # is safe.
function csvToTable(text) {
  const rows = parseCSV(text)
  if (!rows.length) return null
  const head = rows[0].map(c => `<th>${esc(c)}</th>`).join('')
  const tbody = rows.slice(1).map(r => `<tr>${r.map(c => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')
  return `<table><thead><tr>${head}</tr></thead><tbody>${tbody}</tbody></table>`
}

function openModal(filePath, content) {
  const name = filePath.split('/').pop()
  const ext = name.includes('.') ? name.split('.').pop().toLowerCase() : name.toLowerCase()
  const lines = content.split('\n').length
  document.getElementById('modal-title').textContent = name
  document.getElementById('modal-lines').textContent = `${lines} lines`
  const body = document.getElementById('modal-body')
  _modalRaw = content
  body.className = ''
  body.style.cssText = ''
  body.innerHTML = ''

  if (_MD_EXT.has(ext)) {
    body.classList.add('md')
    body.innerHTML = renderMarkdown(content)
    highlightChildren(body)  // highlight fenced code blocks inside the markdown
  } else if (ext === 'csv') {
    const table = csvToTable(content)
    if (table) { body.classList.add('md'); body.innerHTML = table }
    else { body.style.whiteSpace = 'pre-wrap'; body.textContent = content }
  } else if (_CODE_LANG[ext]) {
    body.classList.add('code')
    const pre = document.createElement('pre')
    const code = document.createElement('code')
    code.className = 'language-' + _CODE_LANG[ext]
    code.textContent = content  // textContent in → hljs escapes safely on highlight
    pre.appendChild(code)
    body.appendChild(pre)
    try { hljs.highlightElement(code) } catch (e) {}
  } else {
    body.style.whiteSpace = 'pre-wrap'  // unknown type → plain text, as before
    body.textContent = content
  }
  document.getElementById('modal-overlay').classList.add('open')
}

// A native yes/no question. In the Tauri app window.confirm() is replaced by the dialog plugin with an async function whose
// Promise is always truthy, so `if (window.confirm(...))` would answer yes without ever asking: ask through the Rust shell,
// and when it cannot be asked treat the answer as no.
function askConfirm(message) {
  const api = window.electronAPI
  if (api && typeof api.confirm === 'function') return Promise.resolve(api.confirm(message)).then(v => v === true, () => false)
  return Promise.resolve(false)
}

// In the Tauri app local files load through its asset protocol (file:// is not allowed from the app's page)
function localFileUrl(filePath) {
  const tauri = typeof window !== 'undefined' && window.__TAURI__ && window.__TAURI__.core
  if (tauri && typeof tauri.convertFileSrc === 'function') return tauri.convertFileSrc(filePath)
  return 'file://' + filePath
}

function openImageModal(filePath) {
  const name = filePath.split('/').pop()
  _modalRaw = null  // image has no text source to copy
  document.getElementById('modal-title').textContent = name
  document.getElementById('modal-lines').textContent = 'image'
  const body = document.getElementById('modal-body')
  body.className = ''  // clear any code/md class left from a previous file view
  body.style.cssText = 'display:flex;align-items:center;justify-content:center;padding:16px;'
  const img = document.createElement('img')
  img.src = localFileUrl(filePath)
  img.style.cssText = 'max-width:100%;max-height:60vh;border-radius:4px;object-fit:contain;'
  img.addEventListener('error', () => {
    const err = document.createElement('div')
    err.className = 'modal-img-error'
    err.textContent = 'ไม่สามารถโหลดรูปได้: ' + name
    img.replaceWith(err)
  })
  body.innerHTML = ''
  body.appendChild(img)
  document.getElementById('modal-overlay').classList.add('open')
}

function closeModal() {
  document.getElementById('modal-overlay').classList.remove('open')
}

function copyFile() {
  // Copy the original file text, not the rendered HTML's textContent (which would
  // drop markdown syntax / reflow the table).
  const text = _modalRaw != null ? _modalRaw : document.getElementById('modal-body').textContent
  navigator.clipboard.writeText(text).catch(() => {})
}

// ── Autocomplete ───────────────────────────────────────────────────────────────

function getAllCommands() {
  const builtinNames = new Set(builtinCmds.map(c => c.name))
  const skills = availableSkills
    .map(s => ({ name: s.name || s, desc: s.desc || 'skill mode' }))
    .filter(s => !builtinNames.has(s.name))
  return [...skills, ...builtinCmds]
}

function updateSuggestions(val) {
  const suggestList = document.getElementById('suggest-list')
  const inp = document.getElementById('input')
  const caret = inp ? inp.selectionStart : String(val || '').length

  const WM = window.WorkspaceMentions
  // An @ under the caret wins, so "/skill <instruction> @file" can pick a file after
  // the command; otherwise a leading / completes the command word under the caret.
  const mention = WM ? WM.findMentionContext(val, caret) : null
  const command = mention ? null : (WM
    ? WM.findCommandContext(val, caret)
    : (String(val || '').startsWith('/') ? { prefix: String(val), end: String(val).length } : null))
  if (mention) {
    suggestMode = 'mention'
    suggestContext = mention
    const mentionFiles = editAccessState.focus_folder ? focusMentionFiles : workspaceMentionFiles
    suggestItems = WM.buildMentionCandidates(mentionFiles, mention.query, 20)
  } else if (command) {
    suggestMode = 'command'
    suggestContext = command
    const query = command.prefix.slice(1).toLowerCase()
    const all = getAllCommands()
    suggestItems = (query === '' ? all : all.filter(c => c.name.toLowerCase().startsWith(query)))
      .map(c => ({ kind: 'command', name: c.name, desc: c.desc }))
  } else {
    hideSuggestions(); return
  }

  suggestIdx = -1
  if (!suggestItems.length) { hideSuggestions(); return }
  suggestList.innerHTML = ''
  for (let i = 0; i < suggestItems.length; i++) {
    const item = suggestItems[i]
    const el = document.createElement('div')
    el.className = 'suggest-item'
    el.dataset.idx = i
    const token = item.kind === 'mention' ? item.token : `/${item.name}`
    el.innerHTML = `<span class="suggest-cmd">${esc(token)}</span><span class="suggest-desc">${esc(item.desc || '')}</span>`
    el.addEventListener('mousedown', ev => { ev.preventDefault(); applySuggestion(item) })
    suggestList.appendChild(el)
  }
  suggestList.classList.add('open')
}

function hideSuggestions() {
  document.getElementById('suggest-list').classList.remove('open')
  suggestIdx = -1
  suggestItems = []
  suggestMode = ''
  suggestContext = null
}

function applySuggestion(item) {
  const inp = document.getElementById('input')
  if (!item || !inp) return
  if (item.kind === 'mention' && suggestContext && window.WorkspaceMentions) {
    const inserted = window.WorkspaceMentions.insertMention(
      inp.value, suggestContext.start, suggestContext.end, item.token,
    )
    inp.value = inserted.value
    inp.setSelectionRange(inserted.caret, inserted.caret)
  } else if (suggestContext && suggestContext.prefix !== undefined && window.WorkspaceMentions) {
    // Replace only the leading /token; mentions and the instruction typed after it stay.
    const inserted = window.WorkspaceMentions.insertCommand(inp.value, suggestContext.end, item.name)
    inp.value = inserted.value
    inp.setSelectionRange(inserted.caret, inserted.caret)
  } else {
    inp.value = '/' + item.name + ' '
  }
  inp.focus()
  hideSuggestions()
  autoResize(inp)
}

function moveSuggest(dir) {
  if (!suggestItems.length) return
  const items = document.getElementById('suggest-list').querySelectorAll('.suggest-item')
  if (suggestIdx >= 0 && suggestIdx < items.length) items[suggestIdx].classList.remove('selected')
  suggestIdx = (suggestIdx + dir + suggestItems.length) % suggestItems.length
  items[suggestIdx].classList.add('selected')
  items[suggestIdx].scrollIntoView({ block: 'nearest' })
}

// ── Skill menu ─────────────────────────────────────────────────────────────────

function buildSkillMenu() {
  const container = document.getElementById('skill-menu-items')
  container.innerHTML = ''

  for (const s of availableSkills) {
    const sName = s.name || s
    const el = document.createElement('div')
    el.className = 'skill-menu-item' + (sName === currentSkill ? ' active' : '')
    el.textContent = (sName === currentSkill ? '✓ ' : '  ') + sName
    el.onclick = () => {
      wsSend({ type: 'command', cmd: '/' + sName })
      closeSkillMenu()
    }
    container.appendChild(el)
  }

  if (currentSkill || currentHandoffLabel) {
    const sep = document.createElement('div')
    sep.className = 'skill-menu-sep'
    container.appendChild(sep)
    const exit = document.createElement('div')
    exit.className = 'skill-menu-item exit'
    exit.textContent = currentHandoffLabel ? `  ออกจาก ${currentHandoffLabel} mode` : '  ออกจาก skill mode'
    exit.onclick = () => {
      wsSend({ type: 'command', cmd: '/exit' })
      closeSkillMenu()
    }
    container.appendChild(exit)
  }
}

function toggleSkillMenu(e) {
  const menu = document.getElementById('skill-menu')
  if (menu.classList.contains('open')) { closeSkillMenu(); return }
  const rect = e.target.getBoundingClientRect()
  menu.style.top = (rect.bottom + 4) + 'px'
  menu.style.right = (window.innerWidth - rect.right) + 'px'
  menu.classList.add('open')
  buildSkillMenu()
  e.stopPropagation()
}

function closeSkillMenu() {
  document.getElementById('skill-menu').classList.remove('open')
}

// ── Loading screen ─────────────────────────────────────────────────────────────

function hideLabelNotice() {
  // called on first WS connect
}

function hideLoading() {
  const el = document.getElementById('loading')
  el.classList.add('fade-out')
  setTimeout(() => el.classList.add('hidden'), 420)
}

function setLoadingLog(msg) {
  document.getElementById('loading-log').textContent = msg
}

// ── Workspace ──────────────────────────────────────────────────────────────────

// tokens = everything the model carries: system prompt + tool docstrings + conversation (agent: context_budget.py).
// Colours: red = system prompt, orange = tool docstrings, yellow = conversation (messages, tool results, images).
let ctxStatic = [0, 0]   // [system, tools]; kept when a frame carries only the total

function renderCtxBar(tokens, maxTokens, system, tools) {
  if (!maxTokens) return
  if (Number.isFinite(system) && Number.isFinite(tools)) ctxStatic = [system, tools]
  const pct = Math.min(100, tokens / maxTokens * 100)
  const fmt = v => v >= 1000 ? (v / 1000).toFixed(1).replace('.0', '') + 'k' : String(v)

  const pctEl = document.getElementById('ctx-pct')
  const parts = [...ctxStatic, Math.max(0, tokens - ctxStatic[0] - ctxStatic[1])]
  const graph = document.getElementById('ctx-graph')
  parts.forEach((n, i) => { graph.children[i].style.width = `${Math.round(n / maxTokens * 1000) / 10}%` })
  graph.title = `แดง: system prompt ${fmt(parts[0])} · ส้ม: tool docstring ${fmt(parts[1])} · เหลือง: บทสนทนา ${fmt(parts[2])} token`
  document.getElementById('ctx-tokens').textContent = `${fmt(tokens)} / ${fmt(maxTokens)} token`

  pctEl.textContent = `${Math.round(pct)}%`
  pctEl.className = pct >= 90 ? 'danger' : pct >= 70 ? 'warn' : ''
}

// The agent owns the saved value. Not while the list is open: a telemetry frame each second would move the choice.
function renderCompactPercent(percent) {
  const select = document.getElementById('ctx-compact-percent')
  if (Number.isFinite(percent) && select && document.activeElement !== select) select.value = String(percent)
}

function setCompactPercent(select) {
  const percent = Number(select.value)
  select.blur()
  if (!wsSend({ type: 'set_compact_percent', percent })) addSystem('⚠ ตั้งจุด compact ไม่สำเร็จ — ยังไม่ได้เชื่อมต่อกับ agent')
}

function _setPdfBusy(busy) {
  pdfTextState.busy = !!busy
  const btn = document.getElementById('pdf-start-btn')
  const rewrite = document.getElementById('pdf-rewrite-thai')
  if (btn) {
    btn.disabled = !!busy
    btn.textContent = busy ? 'กำลังแปลง…' : 'เลือก PDF และแปลง'
  }
  if (rewrite) rewrite.disabled = !!busy
}

function renderPdfTextState(job, error = '') {
  const statusEl = document.getElementById('pdf-status')
  const resultEl = document.getElementById('pdf-result')
  const statsEl = document.getElementById('pdf-result-stats')
  const pathEl = document.getElementById('pdf-result-path')
  const warningEl = document.getElementById('pdf-result-warning')
  if (!statusEl || !resultEl || !statsEl || !pathEl || !warningEl) return

  if (error) {
    statusEl.textContent = error
    statusEl.classList.add('error')
    return
  }
  statusEl.classList.remove('error')
  statusEl.textContent = (job && job.message) || (pdfTextState.rewriteThai
    ? 'พร้อม · LLM เขียน Markdown ทีละหน้า (ภาพ + ข้อความ) เปิดอยู่'
    : 'พร้อม · LLM ปิดอยู่ (ไม่เรียกโมเดล)')

  if (!job || job.status !== 'done') return
  const stats = job.stats || {}
  const warnings = Array.isArray(job.warnings) ? job.warnings : []
  pdfTextState.outputPath = job.output_path || ''
  statsEl.textContent = `${Number(job.total_pages || 0)} หน้า · native ${Number(stats.native || 0)} · OCR ${Number(stats.ocr || 0)} · table ${Number(stats.tables || 0)} · LLM rewrite ${Number(stats.rewritten || 0)} · fallback ${Number(stats.rewrite_fallback || 0)}`
  pathEl.textContent = pdfTextState.outputPath
  warningEl.textContent = warnings.length ? `⚠ ${warnings.join(' · ')}` : ''
  resultEl.classList.add('show')
}

async function startPdfToText() {
  if (pdfTextState.busy) return
  if (!window.electronAPI || !window.electronAPI.pdfToTextStart || !window.electronAPI.pdfToTextStatus) {
    renderPdfTextState(null, 'PDF to MD ใช้งานไม่ได้ใน runtime นี้')
    return
  }
  const rewrite = document.getElementById('pdf-rewrite-thai')
  pdfTextState.rewriteThai = !!(rewrite && rewrite.checked)
  pdfTextState.outputPath = ''
  const resultEl = document.getElementById('pdf-result')
  if (resultEl) resultEl.classList.remove('show')
  _setPdfBusy(true)
  renderPdfTextState({ message: 'กำลังเลือก PDF…' })

  try {
    const started = await window.electronAPI.pdfToTextStart(pdfTextState.rewriteThai)
    if (started && started.cancelled) {
      renderPdfTextState({ message: pdfTextState.rewriteThai
        ? 'พร้อม · LLM เขียน Markdown ทีละหน้า (ภาพ + ข้อความ) เปิดอยู่'
        : 'พร้อม · LLM ปิดอยู่ (ไม่เรียกโมเดล)' })
      return
    }
    if (!started || !started.ok) throw new Error((started && started.error) || 'เริ่ม PDF to MD ไม่สำเร็จ')
    const first = started.job || {}
    pdfTextState.jobId = first.job_id || ''
    pdfTextState.sourceName = first.source_name || ''
    if (!pdfTextState.jobId) throw new Error('ไม่ได้รับ PDF to MD job id')
    renderPdfTextState(first)

    while (true) {
      await new Promise(resolve => setTimeout(resolve, 400))
      const response = await window.electronAPI.pdfToTextStatus(pdfTextState.jobId)
      if (!response || !response.ok) throw new Error((response && response.error) || 'อ่านสถานะ PDF to MD ไม่สำเร็จ')
      const job = response.job || {}
      renderPdfTextState(job)
      if (job.status === 'done') {
        wsSend({ type: 'get_files', path: workspaceRoot || '' })
        wsSend({ type: 'get_workspace_mentions' })
        break
      }
      if (job.status === 'error') throw new Error(job.error || 'PDF to MD ไม่สำเร็จ')
    }
  } catch (err) {
    renderPdfTextState(null, `PDF to MD ไม่สำเร็จ: ${err && err.message ? err.message : err}`)
  } finally {
    _setPdfBusy(false)
  }
}

function openPdfTextOutput() {
  if (!pdfTextState.outputPath) return
  wsSend({ type: 'open_file', path: pdfTextState.outputPath })
}

function _translateIsActive(status) {
  return ['uploading', 'queued', 'running', 'pausing', 'cancelling'].includes(String(status || ''))
}

function _setTranslateControls(status = translateState.status) {
  const active = _translateIsActive(status)
  const paused = status === 'paused' || status === 'error'
  const start = document.getElementById('translate-start-btn')
  const pause = document.getElementById('translate-pause-btn')
  const resume = document.getElementById('translate-resume-btn')
  const cancel = document.getElementById('translate-cancel-btn')
  if (start) {
    start.disabled = active || paused
    start.textContent = active || paused ? 'กำลังแปล…' : 'เลือกไฟล์และแปล'
  }
  if (pause) pause.disabled = !(status === 'queued' || status === 'running')
  if (resume) resume.disabled = !paused
  if (cancel) cancel.disabled = !(active || paused)
  translateState.busy = active || paused
}

function renderTranslateState(job, error = '') {
  const statusEl = document.getElementById('translate-status')
  const progressEl = document.getElementById('translate-progress')
  const resultEl = document.getElementById('translate-result')
  const statsEl = document.getElementById('translate-result-stats')
  const pathEl = document.getElementById('translate-result-path')
  const warningEl = document.getElementById('translate-result-warning')
  const modelEl = document.getElementById('translate-model-note')
  if (!statusEl || !progressEl || !resultEl || !statsEl || !pathEl || !warningEl || !modelEl) return

  if (error) {
    translateState.status = 'error'
    statusEl.textContent = error
    statusEl.classList.add('error')
    _setTranslateControls('error')
    return
  }
  statusEl.classList.remove('error')
  const value = job || {}
  const status = String(value.status || translateState.status || 'idle')
  translateState.status = status
  if (value.job_id) translateState.jobId = value.job_id
  if (value.source_name) translateState.sourceName = value.source_name
  if (value.output_path) translateState.outputPath = value.output_path
  const model = value.model || ''
  modelEl.textContent = model
    ? `model: ${model} · no-think · target ไทย`
    : 'ใช้ model ปัจจุบัน · no-think · target ไทย'
  statusEl.textContent = value.message || (status === 'idle'
    ? 'พร้อม · แปลเป็นไทยด้วย model ปัจจุบันแบบ no-think'
    : status)
  const page = Number(value.page || 0)
  const total = Number(value.total_pages || 0)
  const stats = value.stats || {}
  const block = Number(stats.block || 0)
  const blocks = Number(stats.blocks || 0)
  progressEl.textContent = page || total || block || blocks
    ? `${translateState.sourceName || 'เอกสาร'} · หน้า ${page}/${total || '?'}${blocks ? ` · block ${block}/${blocks}` : ''}`
    : ''
  _setTranslateControls(status)

  if (!['done', 'error', 'cancelled'].includes(status)) return
  if (status !== 'done') {
    resultEl.classList.remove('show')
    return
  }
  const warnings = Array.isArray(value.warnings) ? value.warnings : []
  const translatedPages = Number(stats.translated_pages || 0)
  const totalBlocks = Number(stats.total_blocks || 0)
  statsEl.textContent = `${Number(value.total_pages || 0)} หน้า · แปลแล้ว ${translatedPages} หน้า · ${totalBlocks} blocks · page basis ${value.page_basis || 'logical_text'}`
  pathEl.textContent = translateState.outputPath
  warningEl.textContent = warnings.length ? `⚠ ${warnings.join(' · ')}` : ''
  resultEl.classList.add('show')
}

let translatePollPromise = null
function _pollTranslateJob() {
  if (!translatePollPromise) {
    translatePollPromise = _pollTranslateJobLoop().finally(() => { translatePollPromise = null })
  }
  return translatePollPromise
}

async function _pollTranslateJobLoop() {
  if (!translateState.jobId || !window.electronAPI || !window.electronAPI.translateStatus) return
  while (true) {
    await new Promise(resolve => setTimeout(resolve, 500))
    const response = await window.electronAPI.translateStatus(translateState.jobId)
    if (!response || !response.ok) throw new Error((response && response.error) || 'อ่านสถานะ Translate ไม่สำเร็จ')
    const job = response.job || {}
    renderTranslateState(job)
    if (['done', 'error', 'cancelled'].includes(job.status)) return job
  }
}

async function startTranslate() {
  if (translateState.busy) return
  if (!window.electronAPI || !window.electronAPI.translateStart || !window.electronAPI.translateStatus) {
    renderTranslateState(null, 'Translate ใช้งานไม่ได้ใน runtime นี้')
    return
  }
  translateState.outputPath = ''
  translateState.status = 'uploading'
  const resultEl = document.getElementById('translate-result')
  if (resultEl) resultEl.classList.remove('show')
  _setTranslateControls('uploading')
  renderTranslateState({ status: 'uploading', message: 'กำลังเลือกไฟล์…' })
  try {
    const started = await window.electronAPI.translateStart()
    if (started && started.cancelled) {
      translateState.status = 'idle'
      renderTranslateState({ status: 'idle' })
      return
    }
    if (!started || !started.ok) throw new Error((started && started.error) || 'เริ่ม Translate ไม่สำเร็จ')
    const first = started.job || {}
    translateState.jobId = first.job_id || ''
    translateState.sourceName = first.source_name || ''
    if (!translateState.jobId) throw new Error('ไม่ได้รับ Translate job id')
    renderTranslateState(first)
    const terminal = await _pollTranslateJob()
    if (terminal && terminal.status === 'done') {
      wsSend({ type: 'get_files', path: workspaceRoot || '' })
    }
    if (terminal && terminal.status === 'error') throw new Error(terminal.error || 'Translate ไม่สำเร็จ')
  } catch (err) {
    renderTranslateState(null, `Translate ไม่สำเร็จ: ${err && err.message ? err.message : err}`)
  } finally {
    _setTranslateControls(translateState.status)
  }
}

async function pauseTranslate() {
  if (!translateState.jobId || !window.electronAPI.translatePause) return
  const response = await window.electronAPI.translatePause(translateState.jobId)
  if (!response || !response.ok) {
    renderTranslateState(null, (response && response.error) || 'พักงานแปลไม่สำเร็จ')
    return
  }
  renderTranslateState(response.job || {})
}

async function resumeTranslate() {
  if (!translateState.jobId || !window.electronAPI.translateResume) return
  const response = await window.electronAPI.translateResume(translateState.jobId)
  if (!response || !response.ok) {
    renderTranslateState(null, (response && response.error) || 'ทำงานแปลต่อไม่สำเร็จ')
    return
  }
  renderTranslateState(response.job || {})
  try {
    const terminal = await _pollTranslateJob()
    if (terminal && terminal.status === 'done') wsSend({ type: 'get_files', path: workspaceRoot || '' })
  } catch (err) {
    renderTranslateState(null, `อ่านสถานะ Translate ไม่สำเร็จ: ${err && err.message ? err.message : err}`)
  }
}

async function cancelTranslate() {
  if (!translateState.jobId || !window.electronAPI.translateCancel) return
  const response = await window.electronAPI.translateCancel(translateState.jobId)
  if (!response || !response.ok) {
    renderTranslateState(null, (response && response.error) || 'ยกเลิกงานแปลไม่สำเร็จ')
    return
  }
  renderTranslateState(response.job || {})
}

function openTranslateOutput() {
  if (!translateState.outputPath) return
  wsSend({ type: 'open_file', path: translateState.outputPath })
}

async function restoreTranslateJob() {
  if (!window.electronAPI || !window.electronAPI.translateStatus || translateState.busy) return
  try {
    const response = await window.electronAPI.translateStatus(translateState.jobId || '')
    if (!response || !response.ok || !response.job || response.job.status === 'idle') return
    renderTranslateState(response.job)
    if (_translateIsActive(response.job.status)) {
      const terminal = await _pollTranslateJob()
      if (terminal && terminal.status === 'done') wsSend({ type: 'get_files', path: workspaceRoot || '' })
    }
  } catch (err) {
    renderTranslateState(null, `อ่านสถานะ Translate ไม่สำเร็จ: ${err && err.message ? err.message : err}`)
  }
}

function openWorkspace() {
  if (window.electronAPI) window.electronAPI.openWorkspace()
}

// Layout: Settings, Model and the Apps (TTS / PDF / Translate) take the whole window;
// Workspace, Active Workspace, History and Activity stay beside the chat so file names stay visible while chatting.
const FULL_PAGE_PANELS = new Set(['settings', 'model', 'tts', 'pdf', 'translate'])
const APP_PANELS = new Set(['tts', 'pdf', 'translate'])
let lastAppPanel = 'pdf'   // not TTS: opening it asks the OmniVoice licence question first

function syncLayout() {
  const main = document.getElementById('main')
  if (main) {
    main.classList.toggle('page-full', !!activePanel && FULL_PAGE_PANELS.has(activePanel))
    main.classList.toggle('page-apps', !!activePanel && APP_PANELS.has(activePanel))
  }
  document.querySelectorAll('.app-card').forEach(c => c.classList.toggle('active', c.id === 'btn-' + activePanel))
  const rail = activePanel ? (APP_PANELS.has(activePanel) ? 'btn-apps' : 'btn-' + activePanel) : 'btn-chat'
  document.querySelectorAll('#icon-bar .icon-btn').forEach(b => b.classList.toggle('active', b.id === rail))
}

function togglePanel(name) {
  // the open app's own card does nothing (only the card: a guard placed after the aliases below made แชต do nothing
  // while an app page was open)
  if (APP_PANELS.has(name) && activePanel === name) return
  // แชต closes whatever is open; แอป opens the last app used (pressing it again on an app closes the page)
  if (name === 'chat') {
    if (!activePanel) return
    name = activePanel
  }
  if (name === 'apps') name = activePanel && APP_PANELS.has(activePanel) ? activePanel : lastAppPanel
  if (name === 'tts' && activePanel !== 'tts' && !ttsPanelMayOpen()) return   // the user said no: nothing opens, nothing loads
  if (APP_PANELS.has(name)) lastAppPanel = name
  const panel = document.getElementById('left-panel')
  if (modelServerStatusTimer) {
    clearInterval(modelServerStatusTimer)
    modelServerStatusTimer = null
  }
  if (activePanel === name) {
    // Same icon clicked again → collapse
    activePanel = null
    panel.classList.remove('open')
    document.querySelectorAll('.icon-btn').forEach(b => b.classList.remove('active'))
  } else {
    activePanel = name
    panel.classList.add('open')
    document.querySelectorAll('.icon-btn').forEach(b => b.classList.remove('active'))
    const btnEl = document.getElementById('btn-' + name)
    if (btnEl) btnEl.classList.add('active')
    document.querySelectorAll('.left-view').forEach(v => v.classList.remove('active'))
    const viewEl = document.getElementById('left-' + name)
    if (viewEl) viewEl.classList.add('active')
    if (name === 'tts') refreshTtsVoices()
    if (name === 'workspace') {
      wsSend({ type: 'get_files', path: workspaceRoot || '' })
      wsSend({ type: 'get_workspace_mentions' })
    }
    if (name === 'focus') {
      wsSend({ type: 'get_approved_edit_folders' })
      wsSend({ type: 'get_focus_mentions' })
      if (editAccessState.focus_folder) {
        wsSend({ type: 'get_files', path: focusDirPath || focusRoot || editAccessState.focus_folder, scope: 'focus' })
      } else {
        renderFocusFiles([], '', '')
      }
    }
    if (name === 'history') {
      wsSend({ type: 'get_history' })
    }
    if (name === 'translate') {
      restoreTranslateJob()
    }
    if (name === 'model' && window.ThModels) {
      window.ThModels.open()
    }
    if (name === 'settings') {
      wsSend({ type: 'get_runtime_settings' })
      wsSend({ type: 'get_model_server_status' })
      wsSend({ type: 'get_approved_edit_folders' })
      modelServerStatusTimer = setInterval(
        () => wsSend({ type: 'get_model_server_status' }),
        5000,
      )
    }
  }
  if (activePanel !== 'model' && window.ThModels) window.ThModels.close()
  syncLayout()
}

function applyApprovedEditFolders(ev) {
  const previousFocus = String(editAccessState.focus_folder || '')
  editAccessState = window.EditAccess
    ? window.EditAccess.normalizeState(ev)
    : {
        folders: Array.isArray(ev.folders) ? ev.folders : [],
        focus_folder: String(ev.focus_folder || ''),
        max_folders: Number(ev.max_folders || 10),
        error: String(ev.error || ''),
      }
  renderApprovedEditFolders()
  renderFocusHeader()
  if (previousFocus !== editAccessState.focus_folder || activePanel === 'focus') {
    if (editAccessState.focus_folder) {
      focusRoot = editAccessState.focus_folder
      focusDirPath = focusRoot
      wsSend({ type: 'get_focus_mentions' })
      if (activePanel === 'focus') wsSend({ type: 'get_files', path: focusRoot, scope: 'focus' })
    } else {
      focusRoot = ''
      focusDirPath = ''
      focusMentionFiles = []
      renderFocusFiles([], '', '')
      if (activePanel !== 'focus') wsSend({ type: 'get_workspace_mentions' })
    }
  }
}

function renderFocusHeader() {
  const pathEl = document.getElementById('focus-files-path')
  const clear = document.getElementById('focus-files-clear')
  const focus = String(editAccessState.focus_folder || focusRoot || '')
  if (pathEl) {
    pathEl.textContent = focus || 'No Active Workspace'
    pathEl.title = focus
  }
  if (clear) clear.disabled = !focus
}

function renderFocusFiles(files, currentPath, root) {
  focusRoot = root || focusRoot
  focusDirPath = currentPath || focusDirPath
  renderFiles(files, currentPath, root, 'focus')
  renderFocusHeader()
}

function renderApprovedEditFolders() {
  const count = document.getElementById('approved-edit-folders-count')
  const list = document.getElementById('approved-edit-folders-list')
  const focusState = document.getElementById('focus-folder-state')
  const focusPath = document.getElementById('focus-folder-path')
  const focusClear = document.getElementById('focus-folder-clear')
  const status = document.getElementById('approved-edit-folders-status')
  const state = editAccessState
  if (count) {
    count.textContent = window.EditAccess
      ? window.EditAccess.folderCount(state)
      : `${state.folders.length} / ${state.max_folders}`
  }
  if (list) {
    list.replaceChildren()
    if (!state.folders.length) {
      const empty = document.createElement('div')
      empty.className = 'approved-folder-empty'
      empty.textContent = 'None'
      list.appendChild(empty)
    } else {
      state.folders.forEach(folder => {
        const row = document.createElement('div')
        row.className = 'approved-folder-item'
        const pathEl = document.createElement('span')
        pathEl.className = 'approved-folder-path'
        pathEl.textContent = folder
        pathEl.title = folder
        const remove = document.createElement('button')
        remove.className = 'btn btn-ghost approved-folder-remove'
        remove.type = 'button'
        remove.textContent = 'Remove'
        remove.addEventListener('click', () => {
          wsSend({ type: 'remove_approved_edit_folder', folder })
        })
        row.append(pathEl, remove)
        list.appendChild(row)
      })
    }
  }
  const focus = String(state.focus_folder || '')
  if (focusState) {
    focusState.textContent = window.EditAccess
      ? window.EditAccess.focusStatus(state)
      : (focus ? 'Temporary' : 'Not set')
  }
  if (focusPath) {
    focusPath.textContent = focus || 'No Active Workspace'
    focusPath.title = focus
  }
  if (focusClear) focusClear.disabled = !focus
  if (status) {
    status.textContent = state.error ? `⚠ ${state.error}` : ''
    status.style.color = state.error ? 'var(--red)' : ''
  }
}

async function addApprovedEditFolders() {
  if (!window.electronAPI || !window.electronAPI.showApprovedEditFolderDialog) return
  const result = await window.electronAPI.showApprovedEditFolderDialog()
  const paths = Array.isArray(result && result.paths) ? result.paths : []
  if (paths.length) wsSend({ type: 'add_approved_edit_folders', folders: paths })
  else if (result && result.rejected) {
    applyApprovedEditFolders({ ...editAccessState, error: 'เลือกโฟลเดอร์ไม่สำเร็จ' })
  }
}

async function setFocusFolder() {
  if (!window.electronAPI || !window.electronAPI.showApprovedEditFolderDialog) return
  const result = await window.electronAPI.showApprovedEditFolderDialog()
  const paths = Array.isArray(result && result.paths) ? result.paths : []
  if (paths.length) wsSend({ type: 'set_focus_folder', folder: paths[0] })
  else if (result && result.rejected) {
    applyApprovedEditFolders({ ...editAccessState, error: 'เลือก Active Workspace ไม่สำเร็จ' })
  }
}

function clearFocusFolder() {
  if (editAccessState.focus_folder) wsSend({ type: 'set_focus_folder', folder: '' })
}

function fmtTs(ts) {
  if (!ts) return ''
  const d = new Date(ts * 1000)
  const now = new Date()
  const diffMs = now - d
  const diffMin = Math.floor(diffMs / 60000)
  const diffH = Math.floor(diffMin / 60)
  const diffD = Math.floor(diffH / 24)
  if (diffMin < 1) return 'เมื่อกี้'
  if (diffMin < 60) return `${diffMin} นาทีที่แล้ว`
  if (diffH < 24) return `${diffH} ชม.ที่แล้ว`
  if (diffD < 7) return `${diffD} วันที่แล้ว`
  const dd = String(d.getDate()).padStart(2, '0')
  const mm = String(d.getMonth() + 1).padStart(2, '0')
  const hh = String(d.getHours()).padStart(2, '0')
  const min = String(d.getMinutes()).padStart(2, '0')
  return `${dd}/${mm} ${hh}:${min}`
}

async function dispatchRuntimeSettings(request) {
  const payload = { ...request }
  delete payload.type
  delete payload._sent
  if (window.electronAPI && window.electronAPI.setRuntimeSettings) {
    pendingRuntimeRequest = { ...request, _sent: true }
    try {
      const response = await window.electronAPI.setRuntimeSettings(payload)
      if (!response || response.type !== 'runtime_settings') {
        throw new Error((response && response.error) || 'runtime settings request failed')
      }
      applyRuntimeSettings(response)
      return
    } catch (error) {
      pendingRuntimeRequest = null
      runtimeSettings.switching = false
      runtimeSettings.switch_state = 'error'
      runtimeSettings.error = String(error && error.message || error)
      applyRuntimeSettings(runtimeSettings)
      return
    }
  }
  const sent = wsSend(request)
  pendingRuntimeRequest = sent ? { ...request, _sent: true } : null
  if (!sent) {
    runtimeSettings.switching = false
    runtimeSettings.switch_state = 'error'
    runtimeSettings.error = 'agent websocket is not connected'
    applyRuntimeSettings(runtimeSettings)
  }
}

function applyRuntimeSettings(ev) {
  const previousPending = pendingRuntimeRequest
  runtimeSettings = {
    ...runtimeSettings,
    model: String(ev.model || runtimeSettings.model || ''),
    // The menu value: a model slot id (model_slots.json) when the agent reports one, else the model repo.
    selected: String(ev.selected || ev.slot_id || ev.model || runtimeSettings.selected || runtimeSettings.model || ''),
    thinking_budget: Number(ev.thinking_budget || runtimeSettings.thinking_budget || 1024),
    server_mode: String(ev.server_mode || runtimeSettings.server_mode || 'standalone'),
    server_port: Number(ev.server_port || runtimeSettings.server_port || 8085),
    shared_server: !!ev.shared_server,
    model_locked: !!ev.model_locked,
    runtime_locked: !!ev.runtime_locked,
    switching: !!ev.switching,
    switch_state: String(ev.switch_state || (ev.switching ? 'switching' : runtimeSettings.switch_state || 'idle')),
    error: String(ev.error || ''),
    // Set only by a model switch (model_label + base_prompt); kept while the state stays 'ready', dropped otherwise.
    switch_notice: ev.base_prompt
      ? { label: String(ev.model_label || ''), base_prompt: ev.base_prompt }
      : (String(ev.switch_state || '') === 'ready' ? (runtimeSettings.switch_notice || null) : null),
    model_options: Array.isArray(ev.model_options) ? ev.model_options : runtimeSettings.model_options,
    thinking_options: Array.isArray(ev.thinking_options) ? ev.thinking_options : runtimeSettings.thinking_options,
    server_mode_options: Array.isArray(ev.server_mode_options) ? ev.server_mode_options : runtimeSettings.server_mode_options,
  }

  if (ev.confirmation_required && previousPending) {
    const ramText = ev.ram_gb ? ` (RAM ประมาณ ${ev.ram_gb}GB)` : ''
    const modelLabel = String(ev.model_label || 'โมเดลนี้')
    const floorText = ev.warning_gib ? `ต่ำกว่า ${ev.warning_gib}GB` : 'ต่ำเกินไป'
    askConfirm(
      `เครื่องนี้มี RAM ${floorText}${ramText}\n\n`
      + `${modelLabel} เป็นโมเดลขนาดใหญ่ การดาวน์โหลด/โหลดโมเดลอาจใช้พื้นที่และ swap สูงมาก\n\n`
      + `ต้องการดาวน์โหลด/ใช้ ${modelLabel} ต่อหรือไม่?`
    ).then(confirmed => {
      if (confirmed) {
        void dispatchRuntimeSettings({ ...previousPending, confirmed_low_ram: true })
      } else {
        pendingRuntimeRequest = null
        wsSend({ type: 'get_runtime_settings' })
      }
    })
    return
  }
  // Only an explicit backend terminal state completes a sent transaction.
  // A stale payload must not manufacture a new pending/loading state.
  if (previousPending && ['ready', 'error', 'failed', 'rollback', 'idle'].includes(runtimeSettings.switch_state)) {
    pendingRuntimeRequest = null
  }
  const preservePendingSelection = !!previousPending
    && previousPending._sent === true
    && runtimeSettings.switch_state === 'switching'

  const mode = document.getElementById('runtime-server-mode')
  const model = document.getElementById('runtime-model')
  const think = document.getElementById('runtime-think')
  const port = document.getElementById('runtime-port')
  const status = document.getElementById('runtime-status')

  if (mode && runtimeSettings.server_mode_options.length) {
    mode.replaceChildren(...runtimeSettings.server_mode_options.map(opt => {
      const item = document.createElement('option')
      item.value = String(opt.value || '')
      item.textContent = String(opt.label || opt.value || '')
      return item
    }))
    mode.value = runtimeSettings.server_mode
  }
  if (model && runtimeSettings.model_options.length) {
    const currentValue = model.value
    const focused = document.activeElement === model
    const downloaded = window.ThModels && window.ThModels.downloadedIds()
    const shownModels = downloaded
      ? runtimeSettings.model_options.filter(opt => downloaded.has(String(opt.model || opt.value || ''))
          || String(opt.value || '') === String(runtimeSettings.selected || ''))
      : runtimeSettings.model_options
    const optionValues = shownModels.map(opt => String(opt.value || ''))
    model.replaceChildren(...shownModels.map(opt => {
      const item = document.createElement('option')
      item.value = String(opt.value || '')
      item.textContent = String(opt.label || opt.value || '')
      return item
    }))
    model.value = preservePendingSelection
      ? selectValueAfterRefresh(currentValue, runtimeSettings.selected, focused, optionValues)
      : runtimeSettings.selected
  }
  if (think && runtimeSettings.thinking_options.length) {
    const currentValue = think.value
    const focused = document.activeElement === think
    const optionValues = runtimeSettings.thinking_options.map(opt => String(Number(opt.value)))
    think.replaceChildren(...runtimeSettings.thinking_options.map(opt => {
      const item = document.createElement('option')
      item.value = String(Number(opt.value))
      item.textContent = opt.named ? String(opt.label || '') : `${String(opt.label || '')} · ${Number(opt.value)}`
      return item
    }))
    think.value = preservePendingSelection
      ? selectValueAfterRefresh(currentValue, String(runtimeSettings.thinking_budget), focused, optionValues)
      : String(runtimeSettings.thinking_budget)
  }
  if (port && document.activeElement !== port) port.value = String(runtimeSettings.server_port)

  const locked = runtimeSettings.switching || runtimeSettings.runtime_locked
  if (mode) mode.disabled = locked
  if (model) {
    model.disabled = locked || runtimeSettings.model_locked
    model.title = runtimeSettings.shared_server
      ? `External server :${runtimeSettings.server_port} — model ถูกกำหนดโดย server ที่เชื่อมต่อ`
      : runtimeSettings.runtime_locked
        ? 'Runtime ถูกล็อกด้วย V2_MODEL + MLX_BASE_URL'
        : 'Model'
  }
  if (think) think.disabled = runtimeSettings.switching
  if (port) port.disabled = locked
  if (status) {
    status.textContent = runtimeStatusText(runtimeSettings.error, runtimeSettings.switch_state, runtimeSettings.switch_notice)
      || (runtimeSettings.shared_server
        ? `external :${runtimeSettings.server_port} · ${runtimeSettings.model}`
        : runtimeSettings.runtime_locked
          ? `env · ${runtimeSettings.model}`
          : `standalone :${runtimeSettings.server_port}`)
  }
  if (runtimeSettings.model) setModelLabel(runtimeSettings.model)
}

function saveRuntimeSettings() {
  if (runtimeSettings.switching) return
  const mode = document.getElementById('runtime-server-mode')
  const model = document.getElementById('runtime-model')
  const think = document.getElementById('runtime-think')
  const port = document.getElementById('runtime-port')
  const status = document.getElementById('runtime-status')
  if (!mode || !model || !think || !port) return
  if (isBusy) {
    if (status) status.textContent = '⚠ รอให้ agent ทำงานจบก่อนเปลี่ยน runtime settings'
    applyRuntimeSettings(runtimeSettings)
    return
  }

  const nextPort = Number(port.value)
  if (!Number.isInteger(nextPort) || nextPort < 1024 || nextPort > 65535) {
    if (status) status.textContent = '⚠ Port ต้องอยู่ระหว่าง 1024–65535'
    return
  }
  const request = {
    type: 'set_runtime_settings',
    model: model.value,
    thinking_budget: Number(think.value),
    server_mode: mode.value,
    server_port: nextPort,
  }
  runtimeSettings.switching = true
  runtimeSettings.switch_state = 'switching'
  if (status) {
    if (mode.value !== runtimeSettings.server_mode) {
      status.textContent = mode.value === 'shared_max'
        ? `⏳ กำลังเชื่อม External server :${nextPort}…`
        : `⏳ กำลังกลับเป็น Standalone :${nextPort}…`
    } else if (model.value !== runtimeSettings.selected) {
      status.textContent = '⏳ กำลังสลับโมเดล…'
    } else if (nextPort !== runtimeSettings.server_port) {
      status.textContent = `⏳ กำลังเปลี่ยน Model Server port เป็น :${nextPort}…`
    } else {
      status.textContent = '⚙ กำลังปรับ Think Budget…'
    }
  }
  void dispatchRuntimeSettings(request)
}

function applyModelServerStatus(ev) {
  modelServerSettings = { ...modelServerSettings, ...ev }
  if (ev.type === 'model_server_status' && 'state' in ev) {
    const bad = ev.unsupported_model ? String(ev.loaded_model || '') : ''
    if (bad !== unsupportedServerModel) {
      unsupportedServerModel = bad
      if (bad) addSystem(`⚠ server ใช้ ${bad.split('/').pop()} ที่ TH ไม่รองรับ — หัวหน้าต่างแสดงชื่อ model ของ server แล้ว; เปลี่ยน model ของ server เป็นตัวที่ TH รองรับก่อนใช้งาน`)
      setModelLabel(runtimeSettings.model)
    }
  }
  const dot = document.getElementById('model-server-status-dot')
  const text = document.getElementById('model-server-status-text')
  const title = document.getElementById('model-server-title')
  const watchdog = document.getElementById('model-server-watchdog')
  const help = document.getElementById('model-server-help')
  const error = document.getElementById('model-server-error')
  const start = document.getElementById('model-server-start-btn')
  const stop = document.getElementById('model-server-stop-btn')
  const reset = document.getElementById('model-server-reset-btn')
  const pending = !!modelServerSettings.action_state
  const shared = modelServerSettings.mode === 'shared_max' || !modelServerSettings.managed_by_th

  if (dot) {
    dot.classList.toggle('on', !!modelServerSettings.healthy)
    dot.classList.toggle('err', ['foreign', 'ambiguous', 'error', 'unhealthy', 'unsupported_model'].includes(String(modelServerSettings.state || '')))
  }
  if (text) text.textContent = modelServerStatusText(modelServerSettings)
  if (title) {
    title.textContent = shared
      ? `External Model Server · :${Number(modelServerSettings.port || runtimeSettings.server_port || 8085)}`
      : `Model Server · :${Number(modelServerSettings.port || runtimeSettings.server_port || 8085)}`
  }
  if (watchdog) {
    watchdog.checked = !!modelServerSettings.watchdog_enabled
    watchdog.disabled = shared || pending
  }
  if (help) {
    help.textContent = shared
      ? 'Read-only: ใช้ model ที่ server ภายนอกกำลังโหลดอยู่ได้ โดยไม่ Start/Stop/Reset/Watchdog หรือเปลี่ยน model ของ server นั้น.'
      : 'Standalone: แอปดูแล model server, port และ Watchdog ภายในเอง.'
  }
  if (error) {
    const problem = String(modelServerSettings.error || '')
    error.textContent = problem
    error.style.display = problem ? '' : 'none'
  }
  const foreign = modelServerSettings.state === 'foreign' || modelServerSettings.state === 'ambiguous'
  if (start) start.disabled = shared || pending || foreign || (!!modelServerSettings.running && !!modelServerSettings.healthy)
  if (stop) stop.disabled = shared || pending || foreign || !modelServerSettings.running || !modelServerSettings.owned
  if (reset) reset.disabled = shared || pending || foreign || !modelServerSettings.owned
}

function setModelServerWatchdog() {
  const watchdog = document.getElementById('model-server-watchdog')
  if (!watchdog || watchdog.disabled) return
  wsSend({ type: 'set_model_server_watchdog', enabled: !!watchdog.checked })
}

function modelServerAction(action) {
  if (modelServerSettings.action_state || !modelServerSettings.managed_by_th) return
  wsSend({ type: 'model_server_action', action })
}

function renderHistory(pairs, total) {
  const list = document.getElementById('history-list')
  const countEl = document.getElementById('history-count')
  if (countEl) countEl.textContent = total ? `${total} รายการ` : ''
  list.innerHTML = ''
  if (!pairs.length) {
    list.innerHTML = '<div class="hist-empty">ยังไม่มีประวัติการสนทนา</div>'
    return
  }
  // Show newest first
  for (let i = pairs.length - 1; i >= 0; i--) {
    const p = pairs[i]
    const el = document.createElement('div')
    el.className = 'hist-item'
    const aPreview = p.a ? p.a.replace(/\n+/g, ' ').slice(0, 80) : '—'
    const tsStr = fmtTs(p.ts)
    el.innerHTML = `
      <div class="hist-idx">#${i + 1}${tsStr ? `<span style="float:right;color:var(--text-faint);font-weight:400">${esc(tsStr)}</span>` : ''}</div>
      <div class="hist-q">${esc(p.q)}</div>
      <div class="hist-a">${esc(aPreview)}</div>
    `
    el.addEventListener('click', () => {
      const shortQ = p.q.length > 60 ? p.q.slice(0, 60) + '…' : p.q
      const content = `**คำถาม**\n\n${p.q}\n\n---\n\n**คำตอบ**\n\n${p.a || '_(ไม่มีคำตอบ)_'}`
      openModal('_history.md', content)
      // Override the auto-generated title/subtitle from the fake filename
      document.getElementById('modal-title').textContent = `#${i + 1} — ${shortQ}`
      document.getElementById('modal-lines').textContent = tsStr || ''
    })
    list.appendChild(el)
  }
}

// ── Utilities ──────────────────────────────────────────────────────────────────

function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;')
}

// safeHref blocks javascript:/data:/vbscript: protocol URLs before they reach an href.
// esc() only HTML-entity-escapes — it does NOT prevent javascript: from executing.
function safeHref(url) {
  const s = String(url || '').trim()
  return /^(javascript|data|vbscript):/i.test(s) ? '#' : esc(s)
}

function fmtSize(n) {
  if (n < 1024) return n + ' B'
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB'
  return (n / 1048576).toFixed(1) + ' MB'
}

function autoResize(el) {
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 120) + 'px'
}

// ── Init ───────────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  const compactPercent = document.getElementById('ctx-compact-percent')
  if (compactPercent) compactPercent.addEventListener('change', () => setCompactPercent(compactPercent))
  applyTheme(document.documentElement.getAttribute('data-theme') || 'light')

  const inp = document.getElementById('input')

  inp.addEventListener('keydown', e => {
    const suggestOpen = document.getElementById('suggest-list').classList.contains('open')
    if (suggestOpen) {
      if (e.key === 'ArrowDown')  { e.preventDefault(); moveSuggest(1); return }
      if (e.key === 'ArrowUp')    { e.preventDefault(); moveSuggest(-1); return }
      if (e.key === 'Escape')     { e.preventDefault(); hideSuggestions(); return }
      if (e.key === 'Tab') {
        e.preventDefault()
        const pick = suggestIdx >= 0 ? suggestItems[suggestIdx] : suggestItems[0]
        if (pick) applySuggestion(pick)
        return
      }
      if (e.key === 'Enter' && suggestIdx >= 0) {
        e.preventDefault()
        applySuggestion(suggestItems[suggestIdx])
        return
      }
    }
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage() }
  })
  inp.addEventListener('input', () => {
    autoResize(inp)
    const ctx = window.WorkspaceMentions
      ? window.WorkspaceMentions.findMentionContext(inp.value, inp.selectionStart)
      : null
    if (ctx && ctx.query === '') {
      wsSend({ type: editAccessState.focus_folder ? 'get_focus_mentions' : 'get_workspace_mentions' })
    }
    updateSuggestions(inp.value)
  })

  // CSP: script-src 'self' (no 'unsafe-inline') — all buttons bound here,
  // never via inline onclick attributes in index.html
  const on = (sel, fn) => document.querySelectorAll(sel).forEach(el => el.addEventListener('click', fn))
  on('#skill-badge', toggleSkillMenu)
  on('#btn-skill', toggleSkillMenu)
  on('#btn-theme', toggleTheme)
  on('#btn-compact', toggleCompact)
  on('#btn-workspace', () => togglePanel('workspace'))
  on('#btn-focus', () => togglePanel('focus'))
  on('#btn-activity', () => togglePanel('activity'))
  on('#btn-translate', () => togglePanel('translate'))
  on('#btn-tts', () => togglePanel('tts'))
  on('#btn-history', () => togglePanel('history'))
  on('#btn-pdf', () => togglePanel('pdf'))
  on('#btn-settings', () => togglePanel('settings'))
  on('#btn-chat', () => togglePanel('chat'))
  on('#btn-apps', () => togglePanel('apps'))
  on('#btn-model', () => togglePanel('model'))
  on('#settings-open-model', () => togglePanel('model'))
  syncLayout()
  const runtimeMode = document.getElementById('runtime-server-mode')
  const runtimeModel = document.getElementById('runtime-model')
  const runtimeThink = document.getElementById('runtime-think')
  const runtimePort = document.getElementById('runtime-port')
  const internetSwitch = document.getElementById('internet-switch')
  if (internetSwitch) internetSwitch.addEventListener('click', e => {
    const button = e.target.closest('[data-internet]')
    if (button && !button.disabled) setInternet(button.dataset.internet === 'online')
  })
  const ocrSwitch = document.getElementById('ocr-switch')
  if (ocrSwitch) ocrSwitch.addEventListener('click', e => {
    const button = e.target.closest('[data-ocr]')
    if (button && !button.disabled) setOcrEngine(button.dataset.ocr)
  })
  if (runtimeMode) runtimeMode.addEventListener('change', saveRuntimeSettings)
  if (runtimeModel) runtimeModel.addEventListener('change', saveRuntimeSettings)
  if (runtimeThink) runtimeThink.addEventListener('change', saveRuntimeSettings)
  if (runtimePort) runtimePort.addEventListener('change', saveRuntimeSettings)
  on('#pdf-start-btn', startPdfToText)
  on('#pdf-open-output-btn', openPdfTextOutput)
  on('#translate-start-btn', startTranslate)
  on('#translate-pause-btn', pauseTranslate)
  on('#translate-resume-btn', resumeTranslate)
  on('#translate-cancel-btn', cancelTranslate)
  on('#translate-open-output-btn', openTranslateOutput)
  on('#tts-start-btn', startTts)
  on('#tts-pause-btn', pauseTts)
  on('#tts-resume-btn', resumeTts)
  on('#tts-cancel-btn', cancelTts)
  on('#tts-open-output-btn', openTtsOutput)
  on('#tts-refresh-btn', refreshTtsVoices)
  const ttsSpeed = document.getElementById('tts-speed')
  if (ttsSpeed) ttsSpeed.addEventListener('input', updateTtsSpeedLabel)
  const pdfRewriteThai = document.getElementById('pdf-rewrite-thai')
  if (pdfRewriteThai) pdfRewriteThai.addEventListener('change', () => {
    pdfTextState.rewriteThai = !!pdfRewriteThai.checked
    if (!pdfTextState.busy) renderPdfTextState(null)
  })
  const modelServerWatchdog = document.getElementById('model-server-watchdog')
  if (modelServerWatchdog) modelServerWatchdog.addEventListener('change', setModelServerWatchdog)
  on('#model-server-start-btn', () => modelServerAction('start'))
  on('#model-server-stop-btn', () => modelServerAction('stop'))
  on('#model-server-reset-btn', () => modelServerAction('reset'))
  on('#approved-edit-folders-add', () => addApprovedEditFolders())
  on('#focus-folder-select', () => setFocusFolder())
  on('#focus-folder-clear', () => clearFocusFolder())
  on('#focus-files-select', () => setFocusFolder())
  on('#focus-files-clear', () => clearFocusFolder())
  on('#send-btn', () => sendMessage())
  on('#cancel-btn', () => sendCancel())
  on('#btn-clear', () => sendClear())
  on('#btn-upload', () => handleUpload())
  on('#btn-pin', () => handlePinFiles())
  on('#pin-badge-remove', () => clearPinnedFiles())
  on('#file-badge-remove', () => setAttachment(null))
  document.querySelectorAll('.view-mode-btn').forEach(button => button.addEventListener('click', () => setFileViewMode(button.dataset.viewMode)))
  syncFileViewButtons()
  on('#files-back', () => navigateUp())
  on('#focus-files-back', () => navigateUp('focus'))
  on('.files-open-btn', () => openWorkspace())
  on('.modal-copy', () => copyFile())
  on('.modal-close', () => closeModal())

  document.getElementById('modal-overlay').addEventListener('click', e => {
    if (e.target === document.getElementById('modal-overlay')) closeModal()
  })

  document.addEventListener('click', e => {
    const menu = document.getElementById('skill-menu')
    if (!menu.contains(e.target)) closeSkillMenu()
  })

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') { closeModal(); closeSkillMenu() }
    // Ctrl+C while agent is running → cancel turn (only when no text is selected,
    // so copy still works normally during streaming)
    if (e.ctrlKey && e.key === 'c' && isBusy && currentRunId) {
      const sel = window.getSelection()
      if (!sel || !sel.toString()) {
        e.preventDefault()
        sendCancel()
      }
    }
  })

  // Electron IPC
  if (window.electronAPI) {
    window.electronAPI.onStartupStatus(({ msg, phase }) => {
      setLoadingLog(msg)
    })
    window.electronAPI.onStartupDone(() => {
      // Server processes started — start connecting WebSocket
      connect()
      // Hide loading once WS connects
      const checkHide = setInterval(() => {
        if (wsConnected) { hideLoading(); clearInterval(checkHide) }
      }, 500)
      setTimeout(() => clearInterval(checkHide), 15000)
    })
  } else {
    // Dev mode: no Electron, connect directly
    connect()
    setTimeout(() => { if (wsConnected) hideLoading() }, 1000)
    const checkHide = setInterval(() => {
      if (wsConnected) { hideLoading(); clearInterval(checkHide) }
    }, 500)
    setTimeout(() => clearInterval(checkHide), 15000)
  }
})
