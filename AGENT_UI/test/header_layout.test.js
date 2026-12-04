const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
const html=fs.readFileSync(path.join(__dirname,'../ui/index.html'),'utf8')
const rule=sel=>{const m=html.match(new RegExp(sel.replace(/[.#]/g,'\\$&')+'\\s*\\{([^}]*)\\}'));return m?m[1]:''}

test('header never wraps: one line, and the long title has a short form',()=>{
  const header=rule('#header')
  assert.match(header,/flex-wrap:\s*nowrap/);assert.match(header,/overflow:\s*hidden/)
  assert.match(rule('.h-title'),/white-space:\s*nowrap/)
  assert.match(html,/<span class="h-title-full">ENDEAVOR LOCAL AGENT TH<\/span><span class="h-title-short">ENDEAVOR<\/span>/)
  assert.match(rule('.h-title-short'),/display:\s*none/)
})

test('narrow windows drop detail in priority order: title, Internet word, MLX word, model chip',()=>{
  const q=w=>(html.match(new RegExp('@media \\(max-width: '+w+'px\\) \\{([^\\n]*)\\}'))||[])[1]||''
  assert.match(q(900),/\.h-title-full\s*\{\s*display:\s*none/);assert.match(q(900),/\.h-title-short\s*\{\s*display:\s*inline/)
  assert.match(q(700),/#lbl-net\s*\{\s*display:\s*none/)
  assert.match(q(600),/#lbl-mlx\s*\{\s*display:\s*none/)
  assert.match(q(520),/#lbl-model\s*\{\s*display:\s*none/)
  assert.ok(Number.parseInt(rule('.h-model').match(/min-width:\s*(\d+)px/)[1],10)>0)   // chip shrinks with an ellipsis before it vanishes
  for(const sel of ['.h-btn, .skill-badge, #header .dot'])assert.match(rule(sel),/flex:\s*0 0 auto/)  // buttons and status dots never squeezed
})

test('the start-up screen names the app in capitals: ENDEAVOR / AGENT TH',()=>{
  assert.match(html,/<div class="loading-logo">ENDEAVOR<\/div>\s*<div class="loading-sub">AGENT TH<\/div>/)
})
