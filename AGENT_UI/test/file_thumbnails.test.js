const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm')
const renderer=fs.readFileSync(path.join(__dirname,'../ui/renderer.js'),'utf8')
class Node{
  setAttribute(k,v){this[k]=v}
  constructor(tag){this.tagName=tag;this.children=[];this.listeners={};this.className='';this.textContent='';this.parentNode=null}
  appendChild(n){n.parentNode=this;this.children.push(n);return n}
  remove(){if(this.parentNode){const p=this.parentNode;p.children.splice(p.children.indexOf(this),1);this.parentNode=null}}
  addEventListener(k,fn){this.listeners[k]=fn}
  fire(k,ev={stopPropagation(){}}){return this.listeners[k]&&this.listeners[k](ev)}
}
const all=(n,p)=>[...(p(n)?[n]:[]),...n.children.flatMap(c=>all(c,p))]
function load(){
  const sent=[],deleted=[],rendered=[],store={},buttons=['auto','list','preview'].map(m=>{const b=new Node('button');b.dataset={viewMode:m};b.classList={toggle:(c,on)=>{b.active=on}};return b})
  const ctx={document:{createElement:t=>new Node(t),querySelectorAll:()=>({forEach:fn=>buttons.forEach(fn)})},
    localStorage:{getItem:k=>store[k]??null,setItem:(k,v)=>{store[k]=v}},renderFiles:(...a)=>rendered.push(a),wsSend:m=>sent.push(m),deleteWorkspaceFile:(...a)=>deleted.push(a),
    _ATTACH_IMAGE_EXT:new Set(['.png','.jpg','.jpeg','.gif','.bmp','.webp','.heic','.heif','.tiff','.tif']),
    fileIcon:e=>e.type==='dir'?'📂':'📄',
    localFileUrl:p=>'file://'+p}
  vm.createContext(ctx)
  const a=renderer.indexOf('function isImageEntry('),b=renderer.indexOf('function renderFiles(')
  vm.runInContext(renderer.slice(a,b),ctx)
  return {ctx,sent,deleted,rendered,store,buttons}
}
const f=(name,type='file')=>({name,type,path:'/tmp/x/'+name,size:1})

test('picture-heavy folders switch to a thumbnail grid; others keep the list',()=>{
  const {ctx}=load()
  assert.equal(ctx.shouldShowThumbGrid([f('a.png'),f('b.JPG'),f('c.txt')]),true)       // 2 of 3
  assert.equal(ctx.shouldShowThumbGrid([f('a.png'),f('b.md'),f('c.txt'),f('d.py')]),false)
  assert.equal(ctx.shouldShowThumbGrid([f('sub','dir'),f('a.webp')]),true)             // folders do not count
  assert.equal(ctx.shouldShowThumbGrid([f('sub','dir')]),false)
  assert.equal(ctx.shouldShowThumbGrid([]),false)
  assert.equal(ctx.isImageEntry(f('README')),false);assert.equal(ctx.isImageEntry(f('pics.png','dir')),false)
})

test('a tile shows the picture, opens it on click, deletes only via its own button, and falls back to an icon',()=>{
  const {ctx,sent,deleted}=load(),e=f('shot.png')
  const tile=ctx.buildImageTile(e,'workspace')
  const img=all(tile,n=>n.tagName==='img')[0]
  assert.equal(img.src,'file:///tmp/x/shot.png');assert.equal(img.loading,'lazy')
  assert.equal(all(tile,n=>n.className==='file-tile-name')[0].textContent,'shot.png')
  tile.onclick();assert.equal(JSON.stringify(sent),JSON.stringify([{type:'open_file',path:e.path,scope:'workspace'}]))
  let stopped=false
  all(tile,n=>n.className==='file-tile-del')[0].fire('click',{stopPropagation(){stopped=true}})
  assert.ok(stopped);assert.equal(JSON.stringify(deleted),JSON.stringify([[e.path,'shot.png','workspace']]));assert.equal(sent.length,1)  // delete did not also open it
  img.fire('error')                                                                  // unreadable picture -> icon, no broken image
  assert.equal(all(tile,n=>n.tagName==='img').length,0);assert.equal(all(tile,n=>n.className==='file-tile-frame')[0].textContent,'🖼')
})

test('thumbnail CSS exists (grid, cover-fit frame, delete shown on hover)',()=>{
  const css=fs.readFileSync(path.join(__dirname,'../ui/index.html'),'utf8')
  assert.match(css,/\.file-tiles\s*\{[^}]*grid-template-columns:\s*repeat\(auto-fill/)
  assert.match(css,/\.file-tile-frame img\s*\{[^}]*object-fit:\s*cover/)
  assert.match(css,/\.file-tile:hover \.file-tile-del\s*\{\s*display:\s*block/)
})

test('Auto / List / Preview: each mode decides the grid, the choice is saved, and switching redraws both panels',()=>{
  const {ctx,rendered,store,buttons}=load()
  const mixed=[f('a.png'),f('b.md'),f('c.txt'),f('d.py')],pics=[f('a.png'),f('b.png')],none=[f('b.md')]
  assert.equal(ctx.shouldShowThumbGrid(mixed,'auto'),false);assert.equal(ctx.shouldShowThumbGrid(pics,'auto'),true)
  assert.equal(ctx.shouldShowThumbGrid(pics,'list'),false)                       // List never shows previews
  assert.equal(ctx.shouldShowThumbGrid(mixed,'preview'),true)                    // Preview = icon view of everything
  assert.equal(ctx.shouldShowThumbGrid(none,'preview'),true)                     // ...even with no pictures at all (the workspace root)
  assert.equal(ctx.shouldShowThumbGrid([f('sub','dir')],'preview'),true)
  assert.equal(ctx.shouldShowThumbGrid([],'preview'),false)                      // an empty folder stays 'empty'
  assert.equal(vm.runInContext('fileViewMode',ctx),'auto')                       // default
  rendered.length=0
  vm.runInContext("lastFileRender.workspace=[[],'/p','/r','workspace'];lastFileRender.focus=[[],'/q','/s','focus']",ctx)
  ctx.setFileViewMode('list')
  assert.equal(vm.runInContext('fileViewMode',ctx),'list');assert.equal(store['endeavor-file-view'],'list')
  assert.deepEqual(buttons.map(b=>b.active),[false,true,false])
  assert.equal(rendered.length,2)                                                // both scopes redrawn from the cache
  ctx.setFileViewMode('nonsense');assert.equal(vm.runInContext('fileViewMode',ctx),'list')         // unknown values ignored
})

test('a saved mode is restored on start; a corrupt saved value falls back to auto; the buttons exist in both headers',()=>{
  const html=fs.readFileSync(path.join(__dirname,'../ui/index.html'),'utf8')
  assert.equal((html.match(/data-view-mode="auto"/g)||[]).length,1)   // one switch (Workspace header); Active Workspace follows it
  assert.equal((html.match(/data-view-mode="preview"/g)||[]).length,1)
  assert.match(html,/\.view-mode-btn\.active\s*\{[^}]*color:\s*var\(--accent\)/)
  const src=renderer.slice(renderer.indexOf('function isImageEntry('),renderer.indexOf('function renderFiles('))
  for(const [saved,want] of [['preview','preview'],['list','list'],['weird','auto'],[null,'auto']]){
    const c={document:{createElement:()=>new Node('x'),querySelectorAll:()=>({forEach(){}})},localStorage:{getItem:()=>saved,setItem(){}},_ATTACH_IMAGE_EXT:new Set(),renderFiles(){}}
    vm.createContext(c);vm.runInContext(src,c);assert.equal(vm.runInContext('fileViewMode',c),want)
  }
})

test('icon view: folders and non-pictures become icon tiles (folders cannot be deleted), pictures keep their preview',()=>{
  const {ctx,sent}=load()
  const dir=ctx.buildImageTile(f('sub','dir'),'workspace'),doc=ctx.buildImageTile(f('notes.md'),'workspace'),pic=ctx.buildImageTile(f('a.png'),'workspace')
  const frame=t=>all(t,n=>n.className==='file-tile-frame')[0]
  assert.equal(frame(dir).textContent,'📂');assert.equal(frame(doc).textContent,'📄')
  assert.equal(all(dir,n=>n.tagName==='img').length+all(doc,n=>n.tagName==='img').length,0)
  assert.equal(all(dir,n=>n.className==='file-tile-del').length,0)               // no delete button on a folder
  assert.equal(all(doc,n=>n.className==='file-tile-del').length,1)
  assert.equal(all(pic,n=>n.tagName==='img').length,1)
  dir.onclick();assert.equal(sent[0].path,'/tmp/x/sub')                          // a folder tile still opens the folder
})

test('renderFiles draws every entry as a tile in preview mode and only pictures in auto',()=>{
  const src=renderer.slice(renderer.indexOf('function renderFiles('),renderer.indexOf('async function editWorkspaceFile('))
  assert.match(src,/grid && \(fileViewMode === 'preview' \|\| isImageEntry\(f\)\)/)
})
