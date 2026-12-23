# ENDEAVOR_LOCAL_AGENT_TH

**Local AI Agent ที่ออกแบบให้รองรับภาษาไทยโดยเฉพาะ ที่รันบนเครื่องของคุณเอง 100%**
ไม่มี API key, ไม่มีค่า token รายเดือน, ไม่มีข้อมูลหลุดออกไปนอกเครื่อง — ค่าเริ่มต้นคือ **Qwen3.5-9B Uncensored (mxfp4)** ที่ใช้ได้บน Mac RAM 16GB มี **Qwen3.6-35B-A3B Uncensored Heretic (MoE)** และ **Qwen4-35B-A3B (MoE, VLM)** สำหรับคุณภาพสูง โดยโมเดล MoE ทั้งสองมีโหมด **SSD Stream** สำหรับเครื่อง RAM น้อย ผ่าน **MLX** (`mlx-vlm` 0.7.10+) บน Apple Silicon และ orchestrate ด้วย **LangGraph ReAct Agent**

เป้าหมายของโปรเจกต์คือทำให้ Local AI Agent ที่ใช้งานได้จริงเข้าถึงคนทั่วไปได้มากขึ้น: fresh install เริ่มด้วย Qwen3.5 9B ซึ่งใช้ได้บนเครื่อง 16GB และเครื่องแรงสามารถเลือก 35B MoE (Qwen3.6 Heretic หรือ Qwen4) เพื่อคุณภาพ reasoning/tool calling สูงสุด ส่วนเครื่องที่ RAM ไม่พอสำหรับ 35B เต็มตัวเลือกโหมด SSD Stream ที่อ่าน expert จาก SSD ทีละส่วนแทนได้

---

## บทนำ

มนุษย์ค้นพบไฟ แล้วทุกอย่างก็เปลี่ยนไป — ไฟให้ความอบอุ่น ปรุงอาหาร และปกป้องเราจากอันตราย AI ก็เช่นกัน มันคือ 'ไฟ' ของยุคนี้ เพียงแต่ไฟเกิดขึ้นเองตามธรรมชาติ ส่วน AI คือสิ่งที่เราต้องหยิบพลังของมันมาจัดสรรและควบคุมด้วยตัวเอง

**รถถังเช่า vs ปืนพกส่วนตัว**

Cloud AI เปรียบเหมือนรถถังที่เราเช่ามาใช้: ทรงพลัง แม่นยำ และยิงได้ไกล แต่เรากำลังยืมจมูกคนอื่นหายใจ วันดีคืนดีเขาอาจจะเปลี่ยนเงื่อนไข ขึ้นราคา หรือปิดระบบไม่ให้เราเช่าเมื่อไหร่ก็ได้ ที่สำคัญ ทุกครั้งที่เราใช้งาน ข้อมูลทั้งหมดต้องถูกส่งกลับไปให้เจ้าของระบบรับรู้เสมอ

Local AI เปรียบเหมือนปืนพกส่วนตัว: เล็กกว่า คล่องตัวกว่า แม้ไม่ได้ทรงพลังเท่ารถถัง แต่สิ่งที่ได้กลับมาคือ ความมั่นคงและอิสรภาพ

**ความจริงของ Local AI**

เราอาจไม่ได้เป็นเจ้าของมัน 100% ในแง่ของลิขสิทธิ์หรือการสร้างขึ้นมาเองตั้งแต่ศูนย์ แต่คุณค่าที่แท้จริงคือ เราสามารถควบคุมและใช้งานมันได้ 100% ในวันที่เราจำเป็นต้องใช้ ต่อให้โลกภายนอกป่วน อินเทอร์เน็ตล่ม หรือระบบคลาวด์ปิดตัว มันจะยังคงทำงานอยู่บนเครื่องของคุณอย่างปลอดภัย โดยไม่มีใครมาแอบดูข้อมูลหรือเรียกเก็บเงินรายเดือนจากคุณ

**สิ่งที่เรากำลังทำ**

โปรเจกต์นี้ไม่ได้พยายามสร้างรถถังไปแข่งกับใคร เพราะเราทำแบบนั้นไม่ได้ สิ่งที่เราทำคือการส่งมอบ "ปืนพกที่ดีพอ" ให้กับคอมพิวเตอร์ส่วนตัวของคุณ

มันเป็นเครื่องมือที่ทำงานอยู่บนเครื่องของคุณโดยตรง แต่ฉลาดเพียงพอที่จะช่วยค้นเว็บ อ่านไฟล์ วิเคราะห์ข้อมูล วาดกราฟ และสื่อสารภาษาไทยได้อย่างทรงประสิทธิภาพ โดยที่คุณเป็นผู้ควบคุมทุกอย่างเองทั้งหมดอย่างแท้จริง และสามารถพัฒนาต่อยอดได้ด้วยตัวคุณเอง

---

## สารบัญ

- [บทนำ](#บทนำ)
- [จุดเด่น: SSD Stream ที่ GPU หาผู้เชี่ยวชาญเอง](#จุดเด่น-ssd-stream-ที่-gpu-หาผู้เชี่ยวชาญเอง)
- [เริ่มใช้งานเร็ว (Quick Start)](#เริ่มใช้งานเร็ว-quick-start)
- [ENDEAVOR Agent ทำอะไรได้บ้าง?](#endeavor-agent-ทำอะไรได้บ้าง)
- [UI ที่มีให้ (2 แบบ)](#ui-ที่มีให้-2-แบบ)
- [หลักการทำงานของ Agent](#หลักการทำงานของ-agent)
- [เทคโนโลยีที่ใช้](#เทคโนโลยีที่ใช้)
- [Security](#security)
- [Tools ที่มีให้ (20 tools)](#tools-ที่มีให้-20-tools)
- [Skill Modes](#skill-modes)
- [Requirements](#requirements)
- [Setup](#setup)
- [Configuration (.env)](#configuration-env)
- [ต่อ Custom Client / Telegram](#ต่อ-custom-client--telegram-agent_serverpy)
- [Commands ใน CLI](#commands-ใน-cli)
- [ต่อยอดได้ยังไง?](#ต่อยอดได้ยังไง)
- [License](#license)
- [ผู้พัฒนา](#ผู้พัฒนา)

---

## จุดเด่น: SSD Stream ที่ GPU หาผู้เชี่ยวชาญเอง

โมเดล MoE 35B มีผู้เชี่ยวชาญ (expert) ชั้นละ 256 ตัว แต่ใช้จริงแค่ 8 ตัวต่อชั้นต่อหนึ่ง token โหมด **SSD Stream** จึงเก็บไว้ใน RAM ชั้นละ 64 ตัว ที่เหลืออยู่บน SSD

วิธีทั่วไปต้องให้ GPU หยุดทุกชั้นเพื่อรอ CPU เปิดตารางว่า expert อยู่ตรงไหน รวม 40 ครั้งต่อหนึ่ง token ใน Agent TH **GPU เปิดตารางเอง** และรอ CPU เฉพาะตอนที่ต้องอ่าน expert จาก SSD จริง ๆ

| โมเดล | SSD Stream เดิม | SSD Stream ตอนนี้ | โหลดทั้งตัว (AR) |
|---|---|---|---|
| Qwen4 35B | 25 tok/s | **36 tok/s, RAM ราว 8 GB** | 41 tok/s, RAM ราว 20 GB |
| Qwen3.6 35B | 34 tok/s | **63 tok/s, RAM ราว 7.5 GB** | 80 tok/s, RAM ราว 19 GB |

- **คำตอบเหมือนเดิมทุกตัวอักษร** (เทียบที่ temperature 0): เปลี่ยนแค่วิธีหา expert ไม่ได้ข้าม expert หรือลดความละเอียดของโมเดล
- **ทดสอบตัวเองทุกครั้งที่เปิดโมเดล** ถ้าเครื่องไม่รองรับจะกลับไปใช้วิธีเดิมเอง
- วัดบน Mac M5 RAM 48 GB ที่ prompt ราว 6,000 token เครื่องอื่นและบทสนทนายาวจะได้ตัวเลขต่างไป

โค้ดอยู่ใน `scripts/qwen4_expert_stream.py` เปิดใช้ด้วย `expert_gpu_resolve` ใน `model_slots.json` แนวคิดตั้งต้นมาจาก [Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0) ส่วนโค้ดสำหรับ MLX เขียนขึ้นใหม่ อ่านหลักการพร้อมภาพที่ [haloendeavor.com](https://haloendeavor.com/docs/local-agent-th/local-agent-th-gpu-expert-lookup/)

---

## เริ่มใช้งานเร็ว (Quick Start)

**ทางลัด — ไม่อยากยุ่งกับ terminal เลย:** ดับเบิลคลิก `agent_start.command` ที่ root ของโปรเจกต์ — เปิดครั้งแรกจะติดตั้งให้อัตโนมัติทั้งหมด (conda env, โมเดลเสริม OCR + เสียง [ถามก่อนโหลดเสียง ~3 GB], แล้ว build desktop app ในเครื่อง — ต้องมี Node.js, Rust และ Xcode Command Line Tools ตัวสคริปต์จะบอกและเสนอติดตั้ง Rust ให้) แล้วเปิด desktop app ให้เลย โดยไม่ต้องเปิด MLX server เองแยกต่างหาก. `agent_server.py` + `model_runtime.py` ดูแล model server, port และ watchdog ของ Agent TH เอง; desktop app เป็น UI host ไม่ใช่ process owner

มีปัญหา/อยากเริ่มใหม่สะอาดๆ → ดับเบิลคลิก `agent_stop.command` — จะหยุดเฉพาะ model server ที่ตรวจยืนยันว่า Agent TH เป็นเจ้าของและหยุด Agent/UI backend. ถ้ากำลังใช้ **Shared MAX test server** สคริปต์จะปล่อย server ของ MAX VLM ไว้ไม่แตะต้อง

หรือทำเองทีละขั้นผ่าน terminal:

```bash
# ขั้นที่ 1: ติดตั้งครั้งเดียว (สร้าง conda env "mlx" + ติดตั้งทุกอย่าง + copy .env)
bash install_library/install.sh

# ขั้นที่ 2: รัน agent — model server จะถูกดูแลให้อัตโนมัติ

# แบบ CLI: activate เอง
conda activate mlx && python endeavor_agent.py

# แบบ CLI: run.sh (ไม่ต้อง activate — สคริปต์จัดการให้)
bash run.sh

# แบบ Desktop app (Tauri 2): build ครั้งแรก แล้วเปิดแอป — แอปเปิด agent_server; Python backend ดูแล MLX lifecycle
cd AGENT_UI && npm install && npm run build
open "src-tauri/target/release/bundle/macos/Agent TH.app"   # หรือใช้ agent_start.command ที่ build + เปิดให้ครบ
```

ค่าเริ่มต้นคือ **Standalone** ที่ port `8085`. ถ้า `:8085` ถูก Agent MAX VLM ครอบครองด้วย patched launcher ที่ตรวจยืนยันได้ Agent TH จะเข้า **Shared MAX test server** แบบ read-only อัตโนมัติ: ใช้ model ที่ MAX โหลดอยู่ได้ แต่ไม่ Start/Stop/Reset/Watchdog หรือเปลี่ยน model ของ MAX. Listener อื่นที่ไม่ใช่ MAX จะไม่ถูก adopt หรือ kill

> การติดตั้ง **ไม่บังคับดาวน์โหลดทุกโมเดล**: fresh install ใช้ `Qwen3.5-9B-Uncensored` (mxfp4) เป็น default และดาวน์โหลดเฉพาะโมเดลที่ถูกเปิดใช้งานจริง. ผู้ใช้สามารถเลือก `Qwen3.6-35B Heretic` หรือ `Qwen4-35B` สำหรับคุณภาพสูงได้ภายหลัง; 35B แบบโหลดเต็ม (AR) บน RAM <24GB จะมีคำเตือนก่อน แต่ผู้ใช้ยังยืนยันทำต่อได้ ส่วนโหมด SSD Stream ไม่เตือนเพราะไม่ได้โหลด expert ทั้งหมดเข้า RAM

> เพิ่งเคย clone ครั้งแรก หรืออยากดูทุกขั้นตอนแบบละเอียด (รวม `git clone`, config, ติดตั้งแบบไม่ใช้สคริปต์) → ดู [Setup](#setup)

---

## ENDEAVOR Agent ทำอะไรได้บ้าง?

พิมพ์ภาษาไทยแล้วมันจัดการเอง — agent วิเคราะห์ query เอง เลือก tool เอง วน loop จนกว่าจะได้คำตอบ

```
คุณ: วิเคราะห์หุ้น PTT กับ CPALL ว่าตัวไหนน่าสนใจกว่า

agent: [ค้นหาข้อมูลทั้งสองบริษัท → เปรียบเทียบ P/E, yield, ราคา → สรุปผล]
```

```
คุณ: อ่านไฟล์ sales.csv แล้ววาดกราฟยอดขายรายเดือน

agent: [อ่านไฟล์ → คำนวณด้วย pandas → render กราฟ matplotlib → เปิดให้ดูเลย]
```

```
คุณ: หาข้อมูล AI agent framework ที่น่าสนใจ 10 ตัวแล้วสรุปให้

agent: [วางแผน → ค้นหาหลายมุม → อ่าน 10 แหล่ง → สรุปเป็นตาราง]
```

ไม่ต้องบอกว่าให้ใช้ tool อะไร — มันตัดสินใจเอง

> **ติดปัญหา หรือไม่รู้จะเริ่มยังไง?** แนะนำให้เปิดไฟล์ `install_library/AI_SETUP.md`
> ด้วย AI assistant ของคุณ (Claude Code, Cursor, ฯลฯ) แล้วถามได้เลย — ไฟล์นี้เขียนไว้
> ให้ AI ช่วย setup และตอบคำถามการใช้งานทั่วไปแทนคุณโดยเฉพาะ

---

## UI ที่มีให้ (2 แบบ)

โปรเจกต์รองรับ **CLI + Desktop app** โดยทั้งสองฝั่งใช้ runtime config กลางเดียวกันสำหรับ Model, Think Budget, **Server Mode** และ **Model Server Port** (`workspace/runtime_settings.json`, override ได้ด้วย `V2_RUNTIME_SETTINGS_PATH`) จึงไม่ต้องตั้งค่าซ้ำคนละ UI. ค่าเริ่มต้นคือ `Standalone :8085`

### 1. CLI (`endeavor_agent.py`)

- รันใน terminal — เบา เร็ว เหมาะกับงานที่ต้องทำซ้ำ ๆ หรือเปิดทิ้งไว้นาน ๆ
- ระหว่าง agent ทำงาน จะเห็น **spinner 2 บรรทัด** ตลอดเวลา พร้อม context status bar แบบ real-time
- แถบ context นับ token จริงและขยับระหว่างเทิร์น: สีแดง = system prompt, สีส้ม = tools, สีเหลือง = บทสนทนา พร้อม tok/s (มีคำว่า "(คิด)" ขณะโมเดลคิด) และจุดย่ออัตโนมัติ
- **Ctrl+C** หยุดเทิร์นหรืองานที่กำลังทำแล้วกลับมาที่ช่องพิมพ์; **Ctrl+D** หรือ `exit` ปิดโปรแกรม
- พิมพ์ `menu` → **Model / Think Budget / Port** เพื่อเลือก model, ระดับ Low 256 / Medium 512 / High 1024 (ค่าเริ่มต้น) / xhigh 2048 / Max 4096 (Qwen4 มีระดับของตัวเอง: Low / High / xhigh) และ Model Server Port จาก config กลางเดียวกับ Desktop app
- CLI ใช้ owner state เดียวกับ Desktop app; ใน `Standalone` Agent TH จะ start/reconcile/restart model server ของตัวเองได้โดยตรงและเคารพ intentional Stop
- ถ้า runtime อยู่ใน `Shared MAX` Model จะถูกล็อกตาม model ที่ MAX VLM โหลดอยู่; Think Budget ของ TH ยังเปลี่ยนได้ แต่ CLI จะไม่เปลี่ยนหรือหยุด process ของ MAX

### 2. AGENT_UI — Desktop App (Tauri 2)

- โฟลเดอร์ `AGENT_UI/` — desktop app แยกหน้าต่างจริง (Rust + Tauri 2, ธีมสว่าง, แถบเมนูซ้าย) พร้อม **Workspace**, **Active Workspace**, **ประวัติ**, **Activity**, streaming chat, file attachment, persistent **Pin File**, **แอป** (Text to Speech / PDF → Markdown / แปลเป็นไทย), **Model** และ **ตั้งค่า**
- **เลย์เอาต์**: Workspace / Active / ประวัติ / Activity แบ่งจอกับแชตเพื่อให้เห็นชื่อไฟล์ระหว่างคุย ส่วน ตั้งค่า, Model และหน้าแอปเต็มจอ; ปุ่ม **แชต** ปิดหน้าเต็มจอกลับมาที่แชต, ปุ่ม **แอป** เปิดแอปที่ใช้ล่าสุด
- หน้า **Model** แสดงโมเดลที่รองรับ 3 ตัว (ขนาดไฟล์ + RAM ที่ใช้เทียบกับ RAM เครื่องนี้ + สถานะ) และดาวน์โหลดทีละตัวได้ พร้อมความเร็วและเวลาที่เหลือโดยประมาณ (ปิดแอปแล้วโหลดต่อจากเดิม, การโหลดที่ค้างจะเริ่มต่อเอง, pin commit ของ Hugging Face); ลบโมเดลหรือไฟล์ที่โหลดไม่จบได้จากหน้านี้ โดยถามยืนยันพร้อมบอกขนาดก่อนเสมอ (ลบโมเดลที่กำลังใช้อยู่ไม่ได้); โมเดลที่ดาวน์โหลดแล้วเท่านั้นที่ขึ้นในรายการเลือกโมเดลของหน้าตั้งค่า. รายการเลือกในหน้าตั้งค่าเป็น **slot** (โมเดล + วิธีรัน) จาก `model_slots.json` คือ AR (โหลดทั้งโมเดลเข้า RAM) หรือ SSD Stream. ตัวเลข RAM เป็นค่าที่วัดจริงเท่านั้น; โมเดลที่ยังไม่ได้วัดจะแสดง "ยังไม่ได้วัด RAM" แทนการเดา. หน้านี้ตรวจรายการ/ขนาดไฟล์เฉพาะตอนเปิดหน้าหรือกด "รีเฟรช" (ไม่มี timer ถามเครือข่าย)
- พิมพ์ `@` ในช่องข้อความเพื่อ tag ไฟล์จาก Workspace ได้โดยตรง เช่น `@world.doc สรุปไฟล์ให้หน่อย`; autocomplete รองรับไฟล์ในโฟลเดอร์ย่อยและชื่อซ้ำจะใช้ relative path เพื่อไม่เดาผิด. Backend ตรวจ canonical path ซ้ำก่อนส่ง grounding ให้ Agent จึงกัน `../`/symlink escape ได้
- `/skill <คำสั่ง>` รันหนึ่ง turn ภายใต้ skill นั้นโดยไม่เปลี่ยนโหมดถาวร และใช้ร่วมกับ `@ไฟล์` ใน Active Workspace ได้ในข้อความเดียว เช่น `/research สรุป @report.pdf`; เมื่อมี `@` อยู่ใต้ caret ระบบเสนอไฟล์ก่อน และการเลือกคำสั่งจะแทนที่เฉพาะ token `/…` ต้นข้อความ ส่วนที่เหลือไม่หาย. `/skill` เปล่า ๆ ยังเป็นการเปิด/ปิดโหมดเหมือนเดิม และ skill ที่มีเครื่องมือเฉพาะต้องเปิดเป็นโหมด
- แผง **Activity** แสดง log ของการทำงานเรียงจาก **ล่าสุดไปเก่าสุด** เป็นการ์ดต่อ turn: ทุก tool call แสดง arguments, สถานะ (กำลังทำงาน/เสร็จแล้ว/ไม่สำเร็จ) และตัวอย่างผลลัพธ์ ข้อความยาวย่อไว้พร้อมปุ่ม "มีต่อ"; ระหว่างเรียก tool แชตแสดงสถานะเป็นข้อความ (`กำลังใช้ bash`) ไม่ใช่แอนิเมชัน. arguments/ผลลัพธ์ผ่านการ redact ความลับ (token, password, private key, URL ที่มี credential, base64) ก่อนเสมอ
- ปุ่ม **📌 Pin File** สร้าง working set ต่อเนื่องได้สูงสุด 10 ไฟล์จากที่ใดก็ได้บนเครื่องต่อรอบการเปิดแอปตราบเท่าที่ path นั้นผ่าน permission เดียวกับ `read_file` (protected system/credential paths ยังคงถูกบล็อก). Pin อยู่ต่อหลัง Send และ `/clear` แต่ไม่ persist ข้ามการปิด/เปิดแอปใหม่. ทุก normal query backend จะเรียก shared read-path guard เดิม, canonicalize/dedupe path และตรวจ existence/readability ใหม่ แล้ว graph จะ **อ่าน Pin ทุกไฟล์ก่อน reasoning**: เอกสารใช้ `read_file` แบบ question-aware และ batch สูงสุด 4 ไฟล์ต่อ call (10 ไฟล์ = 4+4+2), รูปใช้ progressive `read_image(..., detail="overview")` สูงสุด 10 ภาพ; OCR/zoom เป็น follow-up เมื่อจำเป็น. Source เดียวกันเลือกหลายทางจะใช้ลำดับ **Pin > Attach > @mention** และอ่านเพียงครั้งเดียวต่อ turn; ไฟล์ Pin ที่หาย/ย้าย/ถูก guard ปฏิเสธ/อ่านไม่ได้จะรายงาน `อ่านสำเร็จ X/Y` แทนการแกล้งทำว่าอ่านครบ
- tab **PDF to MD** แปลง PDF เป็น Markdown (`.md`) โดยตรงนอก chat graph: PDF ที่มี text layer ใช้ข้อความเดิม, หน้า scan ใช้ OCR (Apple Vision หรือ OpenThai ตามที่เลือกใน Settings) + deterministic Thai formatting cleanup; หัวข้อหน้า/เลขหน้า/เส้นแบ่งหน้าเขียนด้วยโค้ดเสมอ. ตัวเลือก LLM แบบ **no-think** จะส่ง **ภาพของหน้าพร้อมข้อความที่สกัดทีละหน้า** ให้โมเดลเขียนเป็น Markdown (หัวข้อ รายการ ตาราง) และบรรยายภาพ/แผนที่/กราฟในหน้านั้น; หน้าที่ request ล้มเหลว/ว่าง/ถูกตัดจะใช้ข้อความเดิมของหน้านั้น และถ้า model ที่เลือกอ่านภาพไม่ได้ (text-only) จะส่งเฉพาะข้อความ. ไม่ติ๊ก = ไม่เรียกโมเดลเลย (ข้อความที่อาจกลายเป็นไวยากรณ์ Markdown ถูก escape ให้แสดงตามต้นฉบับ). ผลลัพธ์อยู่ที่ `workspace/pdf_to_md/`
- tab **Translate** แปลเอกสาร (PDF ที่มี text layer, PDF scan ด้วย OCR, ไฟล์ข้อความ, Word/Excel) เป็นภาษาไทยโดยตรงนอก chat graph ด้วย model ปัจจุบันแบบ **no-think** แล้วเขียนผลเป็น Markdown พร้อมหัวข้อหน้าและเส้นแบ่งหน้าใน `workspace/translate/`. งานแปลมี checkpoint: **พัก / ทำต่อ / ยกเลิก** ได้ และกู้งานที่ค้างหลัง agent server เริ่มใหม่ได้ (token, URL, ตัวเลข และโค้ดในเอกสารถูกคงไว้ ไม่แปล)
- tab **TTS (Text to Speech)** อ่านไฟล์ `.txt` / `.md` ออกเสียงในเครื่องด้วย **OmniVoice** (k2-fsa) แล้วเขียนเป็น `.m4a` ปรับความดังให้เท่ากัน (-16 LUFS) ที่ `workspace/text_to_speech/`. ข้อความไทยถูกแปลงตัวเลขเป็นคำอ่านไทย ส่วนข้อความอังกฤษคงเดิมและส่งธงภาษาอังกฤษให้โมเดล; Markdown/ลิงก์/code block ถูกตัดก่อนอ่าน; มี **พัก / ทำต่อ / ยกเลิก**. เมื่อกดเข้าแท็บนี้ **จะถามก่อนทุก session ว่าจะใช้และโหลดโมเดลเสียงหรือไม่** (ตอบไม่ = แท็บไม่เปิดและไม่โหลดอะไร; โมเดลถูกโหลดเมื่อเริ่มอ่านและปล่อยเมื่อจบงาน). ต้องติดตั้ง OmniVoice เองและเตรียมเสียงอ้างอิง ดูหัวข้อ [Text to Speech, OCR และ Internet/Offline](#text-to-speech-ocr-และ-internetoffline-ตัวเลือกเสริม)
- **ไม่ได้ bundle แอปที่ build แล้วไว้ในรีโป** — build ในเครื่องเองครั้งเดียว (`agent_start.command` ทำให้อัตโนมัติ และ build ใหม่เมื่อซอร์สเปลี่ยน):
  ```bash
  cd AGENT_UI
  npm install       # build tools + ไลบรารีหน้าจอ (ครั้งเดียว)
  npm run build     # -> src-tauri/target/release/bundle/macos/Agent TH.app (~5 MB; ครั้งแรกใช้เวลา 3-6 นาที)
  npm test          # เทสต์ฝั่งหน้า + สัญญา shell (ไม่บังคับ)
  ```
  ต้องมี Node.js (LTS), Rust (`rustup`) และ Xcode Command Line Tools (`xcode-select --install`). แอปที่ build ใหม่ทุกครั้งเป็นไบนารีใหม่ที่ไม่ได้ sign: macOS จะถามสิทธิ์เข้าถึงโฟลเดอร์ที่รีโปอยู่อีกครั้ง (กด Allow)
- แอปเปิด authenticated `agent_server.py` (port 8765, token สุ่มใหม่ทุกครั้งที่เปิด) เท่านั้น; **Python backend/model_runtime เป็น owner ของ MLX lifecycle** จึงทำงาน standalone ได้แม้ไม่มีตัวจัดการ process อื่น. หน้าไม่มีสิทธิ์ plugin ใด ๆ: ทุกการเปิดไฟล์/ลบไฟล์/เลือกโฟลเดอร์เป็นคำสั่งของแอปเองที่ถาม backend ก่อน (`/edit-access/authorize`, `/edit-access/delete`)
- แถบข้อความ **ใต้กล่องพิมพ์และชิดขอบล่างสุดของ window** แสดง `CPU · GPU · RAM · TOK · NET` แบบ real-time แทนการแสดง phase ซ้ำกับใน chat. Telemetry มาจาก Agent TH เอง ไม่พึ่ง Server Monitor/private repo และไม่ hard-code path/สเปกของเครื่องผู้พัฒนา: CPU/RAM/Network ใช้ `psutil`, GPU ตรวจ capability ของเครื่องที่รันจริง (`ioreg` บน macOS หรือ `nvidia-smi` ถ้ามี) และถ้าอ่านไม่ได้จะแสดง `GPU —` โดยไม่กระทบ Agent. `TOK` คือ token/sec แบบ rolling average 2 วินาทีจาก streaming generation callback จริงของ LLM ที่กำลังทำงาน จึงไม่ fix ชื่อ model และไม่ประมาณจากจำนวนตัวอักษร; ถ้า generation เพิ่งเริ่มและยังไม่ครบ 2 วินาที ระบบจะหารด้วยช่วงเวลาที่สังเกตจริงเพื่อไม่กดค่า token/sec ให้ต่ำผิดจริง และหลัง generation จบ ค่ายังสะท้อน token ที่อยู่ในหน้าต่าง 2 วินาทีล่าสุดก่อนลดเป็น `0.0 t/s` เมื่อ window ว่าง. CPU/GPU/RAM/NET sample ทุก 5 วินาทีตามปกติ แต่ bar publish ทุก 1 วินาทีเพื่อให้ `TOK` ตอบสนองระหว่าง generation โดยไม่เพิ่ม system/GPU polling เป็น 1 Hz. Backend ส่ง event นี้เฉพาะ WebSocket ที่ประกาศ `transport=desktop` เพื่อไม่เพิ่ม unsolicited telemetry ให้ custom client ทั่วไป
- Settings มี `Server Mode`, Model, Think Budget, Model Server Port, Watchdog และปุ่ม Start / Stop / Reset. Port default คือ `8085` และ standalone port เลือกได้ `1024–65535`
- Settings มีสวิตช์ **Internet (Online/Offline)** ที่บันทึกลง `user_settings.json` และเป็นแหล่งเดียวที่ตัดสินว่าเครื่องมือเว็บ (`web_search`, `browse_url`, `browser_use`, `recall_web`) ถูกผูกกับโมเดลหรือไม่ — **ไม่ใช่การ ping ตอนเริ่ม** (การ ping ครั้งเดียวที่พลาดเคยซ่อน `web_search` ทั้ง session); จุดสถานะ Internet บนหัวเป็นการตรวจเครือข่ายแยกต่างหาก (แสดงผลเท่านั้น); CLI อ่านไฟล์เดียวกัน. และสวิตช์ **OCR** เลือก Apple Vision (ค่าเริ่มต้น) หรือ OpenThai 2.0 สำหรับทุกจุดที่ใช้ OCR (`read_image`, PDF to MD, `computer`, ...); ถ้า OpenThai เลือกอยู่แต่ใช้ไม่ได้ จะถอยไป Apple Vision ต่อการเรียกและบอกใน Settings
- `Standalone`: TH ใช้ owner launcher ของตัวเอง, refuse foreign listener, pin `request.model` ให้ตรง owner model และ watchdog จะกู้เฉพาะ server ที่หายขณะที่ desired state=`running`
- `Shared MAX test server`: ตรวจ process signature ของ Agent MAX VLM + `/health` ก่อน attach; Model ถูกล็อกตาม MAX และ Start/Stop/Reset/Watchdog ถูกปิดทั้งหมด. Generic external listener จะไม่ถูก adopt
- ถ้าเปิด TH ขณะที่ MAX VLM ครอบครอง port ที่ TH ตั้งไว้ (default `:8085`) และตรวจยืนยันว่าเป็น MAX จริง TH จะ auto-attach read-only; ถ้า MAX ย้าย port ผู้ใช้ตั้ง Shared MAX port ตามได้
- ลากแถบบนสุดเพื่อย้ายหน้าต่าง ดับเบิลคลิกเพื่อขยาย/คืนขนาด
- ปิดแอป = ปิดเฉพาะ `agent_server.py`; model server standalone ยังคงอยู่ตาม durable owner intent. ใช้ Stop ใน Settings หรือ `agent_stop.command` เมื่อต้องการปิด TH model server
- ทุกโมเดลใน registry ปัจจุบันส่งภาพผ่านเส้นทาง native ของ `mlx-vlm` และความสามารถด้านภาพยังตรวจด้วย capability probe ตอนรัน; ถ้า backend ตอบว่าเป็น text-only `read_image` จะ fallback เป็น full OCR และ `computer` จะ fail closed

`agent_server.py` ยังคงเป็น authenticated WebSocket/REST **backend ของ desktop app และ custom clients** แต่โปรเจกต์ไม่ bundle browser HTML UI แยกอีกต่อไป

---

## หลักการทำงานของ Agent

### ReAct Loop (Reason → Act → Observe)

```
user input
    │
    ▼
┌─────────────────────────────────────────────┐
│  ReAct Agent  (LangGraph create_react_agent) │
│                                               │
│   1. วิเคราะห์ query + ประวัติการสนทนา        │
│   2. งานซับซ้อน? → เรียก create_plan ก่อน     │
│   3. เลือก tool ที่เหมาะสมจาก 20 tools         │
│   4. รัน tool → ได้ผลลัพธ์ (Observation)       │
│   5. คิดต่อ: ทำต่อ tool ถัดไป หรือ ตอบเลย      │
│      ↑_____________________________│         │
│         วน loop จนกว่าจะพอ                     │
└─────────────────────────────────────────────┘
    │
    ▼
final answer (ภาษาไทย)
```

### Single-Node Graph Design

ทั้งระบบ orchestrate ด้วย **LangGraph** ที่มี node เดียว (`graph.py`):

```
START → react (agent คุมเองทั้งหมด) → END
```

ไม่มี `planner_node` / `execute_node` / `synthesize_node` แยกเป็น node ต่าง ๆ
— main agent เห็น **full message history + tool results ทั้งหมด** ภายใน loop เดียว
แล้วตัดสินใจเองว่าจะ "วางแผน → ทำตามแผน → สรุปคำตอบ" หรือ "ตอบตรง ๆ" ลด overhead จากการส่ง state ข้าม node และลดจุดที่ context หลุด

**บังคับด้วยโค้ดและติดตามผลด้วยโค้ด** (`tool_claim_guard.py` + `graph.py`): กฎใน prompt อย่างเดียวไม่พอสำหรับโมเดลในเครื่อง จึงมี 2 ส่วนที่ไม่ใช้โมเดลตัดสิน —
(1) ผู้ใช้ขอกราฟ → โค้ดแปะ `[CHART DIRECTIVE]` ที่หัว turn (ชั่วคราว ไม่บันทึกลงประวัติ) เพื่อให้เรียก `plot`;
(2) ถ้าคำขอต้องใช้เครื่องมือ (กราฟ → `plot`, "หารูปบนเว็บแล้วอธิบาย" → `read_image`) แต่เครื่องมือนั้นไม่เคยรันใน turn นี้ **และ**คำตอบอ้างผลสำเร็จ โค้ดจะถอนร่างคำตอบ (UI ลบข้อความที่สตรีมไปแล้ว) แล้ว resume agent **1 ครั้ง** พร้อมบอกชื่อเครื่องมือ; ถ้ายังไม่เรียกอีก จะต่อท้ายหมายเหตุตรง ๆ ว่าเครื่องมือไม่ได้รัน.
ตารางกฎอยู่ใน `TOOL_CLAIM_RULES` เพิ่มแถวเพื่อครอบคลุมเครื่องมืออื่นได้; แถวใช้เฉพาะเมื่อเครื่องมือนั้นถูกผูกจริงในรอบนั้น

ทุก tool call ผ่าน `ToolNode` guard กลาง: ถ้าเรียก tool เดิมด้วย arguments เดิมติดกันครั้งที่สอง
ระบบจะคืน hint โดยไม่รันซ้ำ และถ้ายังเรียกซ้ำครั้งที่สามจะหยุด turn อย่าง deterministic;
`web_search` จะ normalize ตัวพิมพ์และ whitespace ของ query ก่อนเทียบซ้ำด้วย

### องค์ประกอบหลัก

| ส่วน | ทำหน้าที่ |
|---|---|
| **`react.py`** | สร้าง ReAct agent (ใช้ prompt จาก `system/`) + คำนวณ context stats |
| **`system/`** | system prompt หลักแยกไฟล์ต่อโมเดล (`system/<model>.py`) — เลือกตามโมเดลที่ใช้อยู่ตอนสร้าง graph และโหลดไฟล์ใหม่จากดิสก์เมื่อสลับโมเดล (แก้ prompt ของโมเดลหนึ่งโดยไม่กระทบตัวอื่น) |
| **`planner.py`** | LLM call เดียวจัดหมวด query เป็น simple/complex → ถ้า complex คืน step list ให้ `create_plan` ก่อนเริ่มทำงานจริง |
| **`graph.py`** | ผูก agent เข้ากับ LangGraph state machine, จัดการ retry เมื่อ synthesis ล้มเหลว, deterministic intercept สำหรับ search/research intent |
| **`llm.py`** | สร้าง `ChatOpenAI` client ชี้ไปที่ `mlx_vlm.server` (OpenAI-compatible API) |
| **`translate_documents.py`** | pipeline แปลเอกสารเป็นภาษาไทยแบบมี checkpoint (พัก/ทำต่อ/ยกเลิก) สำหรับ tab Translate |
| **`activity_text.py`** | redact และจำกัดขนาด arguments/ผลลัพธ์ของ tool ก่อนแสดงใน Activity log |
| **`cli_extras.py`** | คำสั่ง CLI ที่เรียกฟังก์ชันเดียวกับ Desktop app — โมเดล, แปลเอกสาร, เสียง, Internet, OCR, Awake |
| **`generation_meter.py`** | ตัววัด tok/s ตัวเดียวที่ CLI และ Desktop app ใช้ร่วมกัน |
| **`runtime_common.py`** | infra ร่วมระหว่าง CLI กับ Desktop app/backend — memory store, liveness check, skill detection (single source of truth ตาม Dual-Path Prohibition) |
| **`context_budget.py`** | นับ token ของ context, เพดานตามโมเดลและ RAM, จุด compact |
| **`awake_engine.py`** | daemon thread คอยเช็ค standing trigger ที่ตั้งไว้ผ่าน `awake` tool (file/every/times/once) — fire แล้วส่ง query เข้า agent เองโดยไม่ต้องมีคนพิมพ์; สถานะเก็บที่ `workspace/_awake/` |

### Context & Memory Management

- **นับ context เป็น token จริง** (`context_budget.py`): รวม system prompt, คำอธิบายเครื่องมือ และบทสนทนา โดยเทียบกับจำนวนที่ model server รายงานกลับมาทุกคำขอ จึงใช้ได้กับ tokenizer ของทุกโมเดล. เพดานคือ `CONTEXT_MAX_TOKENS` (128,000) หรือน้อยกว่านั้นตาม RAM ของเครื่องและโมเดลที่เลือก (ไม่ต่ำกว่า 40,000)
- **แถบ context** ใน Desktop app อัปเดตทุกวินาทีระหว่างตอบ: แดง = system prompt, ส้ม = เครื่องมือ, เหลือง = บทสนทนา. เลือกจุด compact อัตโนมัติได้ที่ 30–80% (ค่าเริ่มต้น 50%); ถ้ายังเกินเพดาน ข้อความเก่าสุดจะถูกตัดออกครั้งเดียวเป็นก้อนใหญ่ เพื่อไม่ให้ prompt cache เสียทุกเทิร์น
- **Prompt คงที่ทุก byte**: วันที่ สถานะ context และคำสั่งเสริมของแต่ละเทิร์นถูกบันทึกติดกับข้อความของเทิร์นนั้น ไม่เขียนใหม่ในเทิร์นถัดไป เทิร์นต่อไปจึงอ่านเฉพาะส่วนที่เพิ่มมา
- **เพดาน RAM** (`scripts/ram_limit.py`): model server + agent ใช้รวมกันไม่เกิน **RAM เครื่อง − 4 GB** (16→12, 32→28 GB; ตั้งเองได้ด้วย `ENDEAVOR_RAM_LIMIT_GB`). เมื่อใกล้เต็มจะคืน buffer ลดช่อง expert และทิ้ง cache เก่าก่อน ถ้ายังเกินจึงหยุดคำขอนั้นพร้อมบอกเหตุผลในแชต
- **Web cache**: ผลลัพธ์จาก `web_search` / `browse_url` / `browser_use` ถูกเก็บ raw ไว้ใน process memory แยกจาก message history — agent เห็นแค่ evidence สั้น ๆ ที่โค้ดคัดจากหน้าเว็บให้ตรงกับคำถาม (ไม่มี LLM สรุปคั่นกลาง) แล้วเรียก `recall_web` ถ้าต้องการเนื้อหาดิบเชิงลึก
- **Persistent memory**: `remember` tool เขียนข้อเท็จจริงสำคัญลง `logs/memory.md` ข้าม session
- **Conversation history**: เก็บผ่าน LangGraph `SqliteSaver` (`logs/history.db`) — `/history` ใน CLI โหลดกลับมาได้

### Generation Tuning

| พารามิเตอร์ | ค่า default | ผลลัพธ์ |
|---|---|---|
| `TEMPERATURE` | 0.1 | คำตอบ deterministic, เหมาะกับ tool calling |
| `THINKING_BUDGET` | 1024 tokens (High) | จำกัดการคิดก่อนตอบ; เลือก Low 256 / Medium 512 / High 1024 / xhigh 2048 / Max 4096 ผ่าน Settings |
| `MAX_TOKENS` | 16384 tokens | เพดานรวมของ thinking และคำตอบ (ไม่ใช่งบคิดเพียงอย่างเดียว) |
| `REPETITION_PENALTY` | 1.05 | กัน thinking loop ซ้ำ ๆ โดยไม่กระทบ JSON ของ tool call |
| `RECURSION_LIMIT` | 60 | จำนวน step สูงสุดต่อ 1 query (รองรับ research 4 ขั้นตอน × ~12 tool calls) |
| `APC_ENABLED` | 1 | เปิด mlx_vlm Automatic Prefix Caching |
| `APC_EXACT_CACHE_ENTRIES` | 2 | เก็บ exact snapshots 2 ช่อง — เหมาะกับบทสนทนาเส้นตรงแบบ guarded prefix |
| `APC_EXACT_PREFIX_GUARD_TOKENS` | 64 | เก็บ reusable checkpoint ก่อน variable tail 64 tokens |

**Thinking Budget:** `llm.py` ส่ง `thinking_budget` เป็น top-level field ในคำขอ OpenAI-compatible ไปยัง local `mlx_vlm.server` ทุก slot สร้างข้อความแบบ native autoregressive. **Qwen4 มีระดับการคิดในตัว** (`reasoning_effort`) TH จึงแสดงเฉพาะระดับที่โมเดลรู้จัก คือ Low / High / xhigh และส่งทั้งชื่อระดับกับเพดาน token; ระดับที่ไม่รองรับซึ่งบันทึกไว้จากโมเดลอื่นจะถูกปรับเป็นระดับที่ใกล้ที่สุด. ชื่อระดับเป็นข้อความต้น prompt ของ Qwen4 การเปลี่ยนระดับจึงต้องเตรียม system prompt ใหม่หนึ่งครั้ง (ครั้งต่อไปโหลดจาก SSD). ค่า Think Budget ที่บันทึกไว้ก่อนปรับ preset จะรักษาระดับเดิม: legacy `1536` (xhigh) → `2048`, legacy `2048` (Max) → `4096` โดย owner file เวอร์ชันใหม่ใช้ `thinking_preset_version=2` เพื่อไม่แปลงซ้ำหลังเลือกค่าใหม่. ในโหมด Shared MAX นั้น TH ยังเป็น client read-only ไม่แก้ไขกระบวนการหรือการตั้งค่าของ MAX.

Native AR APC ของ Agent TH เป็น **registry-driven** ผ่าน `model_registry.json` ไม่ผูก logic กับชื่อ model ใน launcher: model ที่เปิด APC ต้องประกาศ `exact_cache_entries: 2` และ `template_policy` ที่รองรับ (`qwen3_tool_call`, `qwen35_tool_call`, `qwen36_heretic_tool_call`, `qwen4_native`). ดังนั้นการเพิ่ม model ใหม่ที่ใช้ template family เดิมทำได้โดยเพิ่ม metadata ใน registry โดยไม่ต้องเพิ่ม `if model == ...` ใน APC runtime; registry validation จะ fail closed ถ้า capacity/policy ไม่ตรง contract. ถ้า model family ใหม่มี chat-template semantics แบบใหม่จริง ๆ จึงค่อยเพิ่ม template policy ใหม่แทนการ hard-code repo ID.

**System prompt บน SSD:** slot ที่ตั้ง `apc_base_prefix_disk` (Qwen4 และ Qwen3.6 ทั้ง AR และ SSD Stream) เก็บผลประมวลของ system prompt กับคำอธิบายเครื่องมือไว้ที่ `~/.cache/endeavor-agent-th/base-prefix/` แล้วโหลดกลับหลังเปิด server ใหม่ จึงไม่ต้องอ่านราว 20,000 token ซ้ำ (Qwen4 SSD Stream บน M5: คำตอบแรกหลัง restart ลดจากราว 25 เหลือราว 1 วินาที). ไฟล์ละราว 0.5GB สำหรับ Qwen4 เก็บล่าสุด 3 ไฟล์ต่อโมเดล ไฟล์ที่ไม่ได้ใช้ 14 วันถูกลบเอง และลบโฟลเดอร์นี้ทิ้งเองได้ทุกเมื่อ. เปลี่ยนที่เก็บด้วย `ENDEAVOR_TH_BASE_PREFIX_DIR`. ไม่มีบทสนทนาอยู่ในไฟล์นี้ (ดู [หลักการ](#หลักการ))

---

## เทคโนโลยีที่ใช้

| Layer | เทคโนโลยี | หน้าที่ |
|---|---|---|
| **LLM Runtime** | [MLX](https://github.com/ml-explore/mlx) | รัน Qwen แบบ quantized (4-bit) บน Apple Silicon GPU ผ่าน Metal |
| **Model** | `TheCluster/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-MLX-mxfp4` (default), `froggeric/Qwen3.6-35B-A3B-Uncensored-Heretic-MLX-4bit` (MoE) หรือ `mlx-community/Qwen4-35B-A3B-4bit` (MoE, VLM) | 9B เป็นค่าเริ่มต้นและใช้ได้บนเครื่อง 16GB, 35B เป็นตัวเลือกคุณภาพสูง; 35B ทั้งสองตัวมีโหมด SSD Stream |
| **Agent Framework** | [LangGraph](https://github.com/langchain-ai/langgraph) `create_react_agent` | ReAct loop, state graph, checkpointing |
| **LLM Client** | LangChain Core + `langchain-openai` | คุยกับ `mlx_vlm.server` ผ่าน OpenAI-compatible API |
| **Backend Server** | [FastAPI](https://fastapi.tiangolo.com/) + `uvicorn` | authenticated WebSocket/REST backend สำหรับ desktop app และ custom clients |
| **Desktop app** | [Tauri 2](https://tauri.app/) (Rust) + HTML/CSS/JS ใน `AGENT_UI/` | desktop chat UI, workspace/activity/history, Model, runtime Settings |
| **CLI** | `prompt_toolkit` + `rich` | interactive terminal, autocomplete, markdown rendering, runtime Settings |
| **Web Search** | `ddgs` (DuckDuckGo) | ค้นหาข้อมูล real-time ไม่ต้องใช้ API key |
| **Web Scraping** | `trafilatura`, `requests`, Jina Reader | ดึงเนื้อหาเว็บ → clean text |
| **Browser Automation** | `playwright` + `browser-use` | ควบคุม browser จริงสำหรับเว็บ JS-heavy / SPA |
| **Data Processing** | `pandas`, `numpy` | วิเคราะห์ข้อมูล CSV/Excel |
| **Visualization** | `matplotlib` + Pillow | สร้างกราฟ พร้อมรองรับฟอนต์ไทย (Noto Sans Thai / Thonburi) |
| **Document Parsing** | `markitdown[pdf,docx,xlsx,xls]` | แปลง PDF/Word/Excel → markdown ให้ agent อ่านได้ |
| **Vision + OCR assist** | mlx-vlm + Apple Vision Framework (`pyobjc`) | โมเดล vision เห็น pixels โดยตรง; เรียก OCR/table/QR ช่วยอ่านข้อความเมื่อต้องการ — ถ้า backend เป็น text-only `read_image` จะ fallback เป็น full OCR แต่ `computer` จะถูกปิด |
| **Persistence** | SQLite (`langgraph.checkpoint.sqlite`) | เก็บ conversation history แบบ persistent |
| **Config** | `python-dotenv` | โหลด `.env` อัตโนมัติ — ปรับ config ได้โดยไม่แก้ code |
| **Sandboxing** | macOS `sandbox-exec` + shared path guard | Bash mutations use the internal workspace, current Active Workspace, or Approved Edit Folders |

---

## Security

Agent ตัวนี้ออกแบบมาให้ "เขียนได้แค่ใน sandox แต่ดูเห็นได้กว้าง" — เน้นให้ agent ทำงานอัตโนมัติได้เต็มที่ โดยไม่เสี่ยงทำลายหรือหลุดข้อมูลของเครื่อง

### ข้อมูลอยู่ในเครื่องคุณเท่านั้น

โมเดล LLM รันบนเครื่องผ่าน `mlx_vlm.server` (MLX, Apple Silicon GPU) — บทสนทนา, ไฟล์, และ context ทั้งหมดที่ส่งเข้า/ออกจากโมเดล **ไม่ถูกส่งออกไปนอกเครื่อง** ไม่มี API call ไป cloud LLM provider ใด ๆ (OpenAI, Anthropic ฯลฯ) ในการทำงานปกติ

ข้อยกเว้นเดียวคือเมื่อ agent **เลือกเรียกใช้** เครื่องมือที่ต้องคุยกับอินเทอร์เน็ตตามคำสั่งของคุณเอง เช่น `web_search`, `browse_url`, `browser_use` — กรณีนี้เฉพาะ "คำค้น/URL" ที่จำเป็นเท่านั้นจะถูกส่งไปยังบริการนั้น ๆ (เช่น DuckDuckGo, เว็บปลายทาง) ไม่ใช่บทสนทนาทั้งหมด

### หลักการ

- **Cache ของบทสนทนาอยู่ใน memory เท่านั้น** — mlx-vlm 0.7 เปิด disk tier ของ APC เอง (snapshot ~1GB ต่อ turn ยาว สูงสุด 20GB ต่อโมเดล) ซึ่งเก็บ cache ที่มาจากบทสนทนาจริงลงดิสก์ถาวร; Agent TH ปิดและลบ snapshot ที่ค้างอยู่ทุกครั้งที่เปิด server เพื่อให้ข้อมูลบทสนทนาไม่ค้างบนดิสก์โดยผู้ใช้ไม่ได้เลือก. สิ่งเดียวที่เขียนลง SSD คือผลประมวลของ system prompt กับคำอธิบายเครื่องมือ (ส่วนก่อนข้อความแรกของผู้ใช้) ซึ่งรวม `memory.md` ของผู้ใช้เพราะเป็นส่วนหนึ่งของ system prompt; โฟลเดอร์นี้เปิดอ่านได้เฉพาะเจ้าของเครื่อง
- **สิทธิ์เขียนใช้ร่วมกัน** — `edit` และ guarded `bash` เขียนได้ใน internal `workspace/`, Active Workspace ชั่วคราว หรือ Approved Edit Folders ที่ผู้ใช้อนุมัติไว้เท่านั้น. Bash จำกัดสิทธิ์ของแต่ละ call ให้แคบลงตามไฟล์หรือ tree ที่ร้องขอ. `bash_bg` และ `python_exec` คง sandbox ปกติและไม่ได้รับสิทธิ์แก้ artifact ที่ผู้ใช้ร้องขอ
- **อ่านก่อนแก้ไฟล์เดิม** — การแก้ไฟล์เดิมผ่านเครื่องมือ agent ต้องมี `read_file` ที่สำเร็จใน turn ปัจจุบันก่อน. `edit` รองรับ atomic `create`, `replace`, `line`, `batch`; create จะไม่เขียนทับไฟล์เดิม
- **Bash mutation ต้องมีหลักฐานจาก disk** — exit code หรือ stdout ไม่ถือว่าเขียนไฟล์สำเร็จ. Host ตรวจ delta แบบจำกัดขนาดและแนบ path/type/SHA-256 เฉพาะเมื่อพบการเปลี่ยนแปลงจริง
- **อ่านไฟล์ได้กว้างกว่า แต่ไม่ใช่ทุกที่** — `read_file`/`read_image` อ่านไฟล์นอก `workspace/` ได้ (เช่นให้ agent ช่วยอ่านโค้ดในโปรเจคอื่น หรือเอกสารบนเครื่อง); ค้นหาหลายไฟล์ใช้ guarded `bash` กับ `rg`. Path ที่เข้าข่าย "ระบบ/credentials" จะถูก block เสมอ ไม่ว่าจะตั้ง flag ใดก็ตาม
- **Path ที่ block ทั้งอ่านและเขียนเสมอ** — `/etc`, `/usr`, `/bin`, `/sbin`, `/lib`, `/System`, `/Library`, `/Applications`, `~/.ssh`, `~/.aws`, `~/.gnupg`
- **กัน symlink/`../` traversal** — ทุก path ผ่าน `os.path.realpath()` ก่อนเช็ค ป้องกัน trick เช่น สร้าง symlink ใน workspace ชี้ออกไป `~/.ssh` หรือใช้ `../../etc/passwd`

### การควบคุม `bash` / `python_exec` (process-level sandbox)

Tool ที่ spawn process จริง (`bash`, `bash_bg`, `python_exec`) ถูกครอบด้วย **macOS `sandbox-exec`** (Seatbelt) เพิ่มอีกชั้น แยกจาก path-guard ข้างบน:

- `(deny file-write*)` ครอบ `/etc`, `/usr`, `/bin`, `/sbin`, `/System`, `/Library`, `/Applications`, และโฟลเดอร์ผู้ใช้ที่สำคัญ — `~/Desktop`, `~/Documents`, `~/Downloads`, `~/Movies`, `~/Music`, `~/Pictures`, `~/Library`, `~/.ssh`, `~/.aws`, `~/.config`, `~/.gnupg`
- `(deny file-read*)` ครอบ `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.claude`, `~/.config`, และไฟล์เฉพาะที่ทุก process อ่านได้ตามสิทธิ์ระบบแต่มีความเสี่ยง — `/etc/passwd`, `/etc/group` (world-readable ตาม design ของ Unix, ไม่ใช่ credential แต่ enumerate user account ได้), `/etc/master.passwd`, `/etc/shadow`, `/etc/sudoers` — **ไม่ block ทั้งโฟลเดอร์ `/etc`** เพราะ deny ทั้งพาธจะพัง `/etc/ssl` (TLS trust store ที่ curl/git ต้องใช้) โดยไม่มีทางเปิด exception กลับมาได้ — sandbox-exec ให้ deny ชนะ allow เสมอเมื่อ path ซ้อนกัน ไม่ว่าจะเขียนก่อนหรือหลังใน profile ก็ตาม จึงต้อง block เฉพาะไฟล์ (`literal`) แทนที่จะ block ทั้งโฟลเดอร์ (`subpath`)
- คำสั่งปกติเปิดเขียนเฉพาะ `workspace/` และ `/private/tmp`; สำหรับ guarded Bash mutation host สร้าง sandbox ชั่วคราวที่เริ่มจาก deny-all แล้วเปิดเฉพาะ shared authorized roots และ `/private/tmp`. Protected paths ยังคงถูก deny
- ทุก process มี **timeout** (`bash` default 30s, `python_exec` ปรับตาม workload) — กัน infinite loop ค้าง resource; งานที่ต้องรันนานกว่านั้นใช้ `bash_bg` แทน (register-then-poll, ไม่บล็อก)

### สรุป

| สิ่งที่ทำได้ | สิ่งที่ทำไม่ได้ |
|---|---|
| อ่านไฟล์/โค้ด/เอกสารทั่วเครื่อง (นอก system paths) | อ่าน/เขียน `~/.ssh`, `~/.aws`, `~/.gnupg`, `/etc`, `/System` ฯลฯ |
| เขียน/แก้ไฟล์ใน `workspace/`, Active Workspace หรือ Approved Edit Folders | เขียนนอกสามขอบเขตนั้น หรือผ่าน symlink ไปยังที่อื่น |
| รัน shell command / python script ผ่าน sandbox | escape sandbox ด้วย symlink หรือ `../` traversal |

ผลคือ agent ทำงานอัตโนมัติ (รัน loop, เรียก tool ต่อเนื่อง) ได้เต็มที่โดยไม่ต้องกังวลว่าจะไปลบ/แก้ไฟล์สำคัญของเครื่อง หรือหลุดอ่าน credentials โดยไม่ตั้งใจ

---

## Tools ที่มีให้ (20 tools)

Agent เลือก tool เองตาม docstring ของแต่ละ tool — ไม่มี tool alias ที่ซ้ำหน้าที่กัน

### 🌐 Web & Research

| Tool | คำอธิบาย |
|---|---|
| `web_search` | ค้นข้อมูลภายนอกและข้อมูลล่าสุดผ่าน DuckDuckGo พร้อม source URLs; คืนข้อความจริงจากหน้าเว็บที่โค้ดคัด (ไม่มี LLM สรุป) และรับ `query` เป็นรายการ 2-4 คำค้นเพื่อค้นพร้อมกันใน tool call เดียว |
| `browse_url` | อ่าน URL เดียวหรือ `urls=[...]` (สูงสุด 8 URL ดึงพร้อมกันใน call เดียว) แล้วคืน evidence ที่โค้ดคัดตาม `user_query` โดยไม่มี LLM สรุป; ใช้ `mode="sitemap"` เพื่อสำรวจ sitemap; normal read แนบ numeric Markdown table evidence ที่พบ และ `table_index=-1` ใช้แสดงตาราง JS-rendered ก่อนเลือกตารางด้วย index |
| `browser_use` | ควบคุม browser สำหรับ login, forms, clicks, และ navigation ที่ต้องโต้ตอบ; ไม่ใช้แทนการอ่านหน้าปกติ |
| `recall_web` | ดึงเนื้อหาดิบเชิงลึกจาก web cache หลัง browse โดยไม่ fetch ซ้ำ (ใส่ `query` เพื่อโฟกัสหน้ายาว) |

`browse_url(mode="sitemap", url=..., filter_keyword=...)` คืนรายการ URL แบบจำกัด; เลือกหน้าที่เกี่ยวข้องแล้วส่งให้ `browse_url(urls=[...], user_query=...)` อ่านต่อ. `table_index` คืน CSV แบบจำกัดโดยไม่เขียนไฟล์ลง workspace.

### 📁 File & Code

| Tool | คำอธิบาย |
|---|---|
| `read_file` | อ่าน text/code, PDF, Word, Excel; รองรับหลายไฟล์แบบ path list หรือ per-file `requests` สูงสุด 4 รายการต่อ call รวมถึง `regex` และ filter อื่น ๆ |
| `edit` | สร้างไฟล์ใหม่ด้วย `mode="create"` หรือแก้ไฟล์เดิมด้วย `replace` / `line` / `batch`; ต้องอ่าน target เดิมก่อนแก้ และใช้ shared Active Workspace / Approved Edit Folder / protected-path guards |
| `bash` | คำสั่ง shell, tests และ builds; เริ่มทำงานใน Active Workspace เมื่อเลือกไว้ (ฐานเดียวกับ path สัมพัทธ์ของ `read_file`/`read_image`/`edit`) ไม่เช่นนั้นใน `workspace/`; file discovery/search ใช้ `rg`, `rg --files` หรือ `find`; requested file mutations ยังคงผ่าน guarded Bash scope และ host-observed delta |
| `bash_bg` | เริ่มและจัดการ shell job ที่ใช้เวลานาน ภายใต้ sandbox เดียวกับ `bash` และเริ่มในโฟลเดอร์ตั้งต้นเดียวกัน |
| `python_exec` | วิเคราะห์ข้อมูลด้วย Python (`pandas`, `numpy`, `matplotlib`) โดยทำงานใน `workspace/` เสมอ; ไม่ใช้แทน edit access guard สำหรับการแก้ไฟล์ |
| `plot` | สร้างกราฟด้วย matplotlib จาก Python code |

### 🗺️ Planning

| Tool | คำอธิบาย |
|---|---|
| `create_plan` | วางแผนงานหลายขั้นตอนสำหรับ query ที่ซับซ้อน |

### 🖼️ Vision & Computer Use

| Tool | คำอธิบาย |
|---|---|
| `read_image` | อ่านภาพ local, URL หรือ `screen`; คงพฤติกรรม direct vision / OCR fallback ให้ตรง capability ของ local model |
| `computer` | guarded screen action ทีละขั้น; ตรวจ vision capability ก่อนเริ่ม และ text-only model จะ fail closed โดยไม่แตะ desktop |

### 🧠 Memory, Audio & Automation

| Tool | คำอธิบาย |
|---|---|
| `remember` | บันทึกข้อมูลผู้ใช้ลง local `memory.md` เมื่อเหมาะสม |
| `speak` | อ่านข้อความออกเสียงผ่าน macOS `say` ตามคำขอ |
| `awake` | ตั้ง standing trigger ที่ทำงานใน future turn ขณะ agent process ยังรัน; ใส่ `max_runs` เพื่อทำงานเดิมต่อเป็นรอบ ๆ แล้วหยุดเองเมื่อครบ. เมื่อถึงเวลา แชตจะแสดงคำสั่งที่ agent สั่งตัวเองเป็นข้อความชื่อ "Awake" ก่อนคำตอบ และบอกชัดเจนถ้ารอบนั้นทำไม่สำเร็จ |

### 🔌 MCP (Model Context Protocol)

| Tool | คำอธิบาย |
|---|---|
| `mcp_list_tools` | ดู catalog หรือ schema ของ tools จาก MCP server ที่ตั้งค่าไว้ |
| `mcp_call_tool` | เรียก tool ที่เลือกจาก MCP server ผ่าน Streamable HTTP หรือ local stdio |
| `mcp_add_server` | ลงทะเบียน MCP server ที่ผู้ใช้ระบุ: HTTP ใช้ URL/headers; stdio ใช้ executable/args และ `cwd` ใน workspace |
| `mcp_remove_server` | ถอดเฉพาะ server ที่เพิ่มผ่าน `mcp_add_server`; server ที่กำหนดโดย developer ลบผ่าน tool นี้ไม่ได้ |

RAG และ knowledge-base retrieval ใช้ generic MCP เท่านั้น: ลงทะเบียนหรือกำหนด server อย่างชัดเจน, ตรวจรายการด้วย `mcp_list_tools`, แล้วเรียก retrieval tool ที่เลือกด้วย `mcp_call_tool`. `MCP_SERVERS` ใน public config ว่าง และ repo นี้ไม่ bundle หรือกำหนด RAG server เริ่มต้นให้ จึงไม่ต้องมี sibling RAG repository.

MCP stdio ถูก spawn โดยไม่ผ่าน shell และอยู่ใต้ macOS sandbox เดียวกับ `bash`: เขียนได้เฉพาะ `workspace/` และ `/tmp` และยังติด sensitive-path read guards เดิม ส่วน registry อยู่ที่ `workspace/tool_mcp/servers.json` แบบ atomic และ permission `0600` เพื่อเก็บค่า config/HTTP headers ในเครื่อง

PDF to MD, TTS และ Translate ยังคงเป็น UI/runtime capability แยกจาก agent tools ปกติ. การยุบ tools นี้ไม่ได้เพิ่ม `send_file`, `computer_sequence`, `extract_pdf_text`, `translate_pdf` หรือ Goal tools.

---

## Skill Modes

Skill mode คือ system prompt + tool set เฉพาะทาง เปิด/ปิดได้ด้วยคำสั่งใน CLI รุ่นที่เผยแพร่ไม่ติด skill มาให้ — เพิ่มเองได้ตามหัวข้อ "เพิ่ม Skill Mode" ด้านล่าง ส่วนการแปลง PDF เป็น Markdown ใช้ `/pdf_text` (CLI) หรือแผง PDF to MD ใน desktop app

เปิด skill ซ้ำ = toggle ปิด, หรือใช้ `/exit` ออกจาก skill mode ปัจจุบัน

---

## Requirements

- macOS Apple Silicon (M1/M2/M3/M4/M5)
- **Qwen3.5-9B Uncensored mxfp4 (default):** ใช้งาน Agent TH ได้บน unified memory **16GB**
- **Qwen3.6-35B-A3B Uncensored Heretic 4-bit (MoE):** slot AR โหลดเต็มและเตือนบนเครื่อง RAM <24GB; slot **SSD Stream** ไม่เตือน
- **Qwen4-35B-A3B 4-bit (MoE, VLM):** ต้องใช้ `mlx-vlm` **0.8.4** ใน env แยก (ดูด้านล่าง); slot AR เตือนบนเครื่อง RAM <24GB, slot **SSD Stream** ไม่เตือน
- **SSD Stream:** เก็บ expert ของ MoE ไว้บน SSD แล้วอ่านเฉพาะ expert ที่ถูกเลือกเข้ามาทีละ layer; ช้ากว่าโหลดเต็มแต่ใช้ RAM น้อยกว่ามาก. GPU เลือก expert ที่อยู่ใน RAM แล้วเอง (`expert_gpu_resolve`) และตอนอ่าน prompt ใช้ expert ที่อยู่ใน RAM ซ้ำแทนการอ่านจาก SSD ใหม่ (`expert_prefill_reuse`); คำตอบเหมือนเดิมทุกตัวอักษร วัดบน M5: Qwen4 25 → 36 token/วินาที, Qwen3.6 34 → 63 token/วินาที. ตัวอ่านไฟล์ native (`scripts/qwen4_qio.c`) ถูก compile ด้วย `clang` ตอนใช้ครั้งแรก ถ้าไม่มี clang จะใช้ Python `os.preadv` แทน (ติดตั้ง clang ด้วย `xcode-select --install`). ดัดแปลงจาก AiiStream Q4 (Apache-2.0). เมื่อไม่ได้ใช้ 30 นาทีจะลดช่อง expert ใน RAM เหลือ 8 ต่อ layer แล้วขยายกลับเองเมื่อมีคำถามใหม่
- ปริมาณ RAM ที่ใช้จริงขึ้นกับ context length, KV cache, tools และโปรแกรมอื่นที่เปิดพร้อมกัน ตัวเลขข้างต้นจึงเป็นแนวทางสำหรับการใช้งาน Agent ไม่ใช่เพียงการโหลด weights ให้สำเร็จ
- Python 3.11 via conda (`mlx` env)
- `mlx-vlm` **0.7.10 ขึ้นไป** (ปักไว้ใน `install_library/requirements.txt`) — launcher ของ Agent TH ปฏิเสธการเปิด server ถ้าเวอร์ชันเก่ากว่านี้ หาก env ของ agent มี mlx-vlm เก่ากว่า ให้ตั้ง `V2_MODEL_SERVER_PYTHON` ชี้ไปยัง Python ของ env ที่มี 0.7.10+ (agent ยังรันใน env เดิมได้)
- (เฉพาะ Qwen4-35B) env แยกที่มี `mlx-vlm` **0.8.4** — ค่าเริ่มต้นคือ conda env ชื่อ `mlx_vlm084` ข้าง ๆ env ของ agent หรือตั้ง `V2_MLX_VLM084_SERVER_PYTHON` เป็น absolute path ของ Python ใน env นั้น
- (optional) `computer` direct screenshot vision works without extra setup; System Settings → Privacy & Security → **Accessibility** access for the process running the agent adds richer element data — the tool tells you in its own output (`ax=permission_required`) if this is off, no crash either way

> **หมายเหตุเรื่องโมเดล:** ค่า default ของโปรเจกต์คือ **Qwen3.5-9B Uncensored** ซึ่งใช้งานได้บน Mac unified memory **16GB**. โมเดล 35B (Qwen3.6 Heretic และ Qwen4) ให้ headroom ด้าน reasoning/planning/tool calling มากกว่า; ถ้าเครื่องมี RAM ต่ำกว่า 24GB Desktop app/CLI จะเตือนก่อน download/load slot AR เท่านั้น ไม่ได้บล็อก หรือเลือก slot SSD Stream แทน
>
> ถ้าโมเดลตอบกลับว่างเปล่าหลังใช้เครื่องมือ Agent TH จะลองถามซ้ำหนึ่งครั้งโดยเปิด thinking แบบจำกัด (256 token) ก่อนยอมแสดงข้อความว่าง และเมื่อบทสนทนายาวถึงจุดที่เลือกไว้ (ค่าเริ่มต้น 50% ของ context) จะ compact ประวัติเก่าให้อัตโนมัติ
>
> CLI `menu` และ Settings ของ Desktop app ใช้ owner config เดียวกันสำหรับ **Model / Think Budget / Model Server Port**; เปลี่ยน Port จากฝั่งใดอีกฝั่งจะอ่านค่าต่อได้ทันที. Settings ของ Desktop app ยังมี **Server Mode / Watchdog / Start / Stop / Reset** เพิ่มเติม. `Standalone` เป็นค่า default, ส่วน `Shared MAX` ใช้ server ทดสอบของ Agent MAX VLM แบบ read-only. env var `V2_MODEL` + `MLX_BASE_URL` ยังเป็น advanced override ที่ล็อก runtime (ดูหัวข้อ [Configuration](#configuration-env))

---

## Setup

```bash
# 1. clone
git clone https://github.com/halochamp/ENDEAVOR_LOCAL_AGENT_TH
cd ENDEAVOR_LOCAL_AGENT_TH

# 2. ติดตั้ง dependencies ทั้งหมด (สร้าง conda env "mlx" + copy .env ให้อัตโนมัติ)
bash install_library/install.sh

# 3. (optional) แก้ค่า config — ค่า default ใช้งานได้เลย ไม่ต้องแก้ถ้าไม่มีความจำเป็น
#    nano .env

# 4. รัน agent — model server จะถูก Agent TH ดูแลให้อัตโนมัติ

# CLI (activate เอง)
conda activate mlx
python endeavor_agent.py

# CLI (ไม่ต้อง activate — run.sh จัดการให้)
bash run.sh

# Desktop app (จัดการ agent_server ให้เอง) — build ครั้งแรก/เมื่อซอร์สเปลี่ยน
cd AGENT_UI
npm install && npm run build
open "src-tauri/target/release/bundle/macos/Agent TH.app"   # หรือ bash agent_start.command
```

> ติดตั้งเอง (ไม่ใช้สคริปต์): `pip install -r install_library/requirements.txt && playwright install chromium`

---

## Configuration (.env)

ทุกค่าตั้งค่าผ่าน environment variable — `config.py` โหลด `.env` อัตโนมัติด้วย `python-dotenv` ค่า default ใช้งานได้เลยโดยไม่ต้องแก้อะไร

```bash
cp .env.example .env   # ทำให้อัตโนมัติโดย install.sh แล้ว
```

หมวดหมู่หลักใน `.env.example`:

| หมวด | ตัวแปรตัวอย่าง | ใช้ทำอะไร |
|---|---|---|
| LLM Backend | `MLX_BASE_URL`, `V2_MODEL`, `MLX_API_KEY` | เปลี่ยน server/โมเดล |
| Generation | `V2_TEMPERATURE`, `V2_THINKING_BUDGET`, `V2_REPETITION_PENALTY`, `V2_RECURSION_LIMIT` | tuning การตอบ |
| Model Server Python | `V2_MODEL_SERVER_PYTHON` | absolute path ของ Python ที่ใช้เปิด model server (ค่าเริ่มต้น: Python เดียวกับ agent) — ใช้เมื่อ server ต้องอยู่ใน env ที่มี `mlx-vlm` 0.7.10+ |
| Qwen4 Server Python | `V2_MLX_VLM084_SERVER_PYTHON` | absolute path ของ Python ใน env ที่มี `mlx-vlm` 0.8.4 สำหรับ slot ของ Qwen4 (ค่าเริ่มต้น: conda env `mlx_vlm084` ข้าง env ของ agent) |
| Runtime UI State | `V2_RUNTIME_SETTINGS_PATH` | optional path override สำหรับ Model/Think Budget/Server Mode/Model Server Port config กลางของ CLI + Desktop app |
| MLX Prefix Cache | `APC_ENABLED`, `APC_EXACT_CACHE_ENTRIES`, `APC_EXACT_PREFIX_GUARD_TOKENS` | ลด prefill/TTFT ของ prefix ที่ซ้ำกัน; cache อยู่ใน memory เท่านั้น — launcher ปิด disk tier ของ mlx-vlm (`APC_DISK_ENABLED=0`) และลบ snapshot เก่าใน `~/.cache/mlx-vlm/apc` ทุกครั้งที่เปิด server |
| Context Window | `V2_CONTEXT_MAX_TOKENS` | เพดาน context เป็น token (ค่าเริ่มต้น 128000; ลดลงเองตาม RAM และโมเดล) |
| Message Size | `V2_MESSAGE_MAX_CHARS` | ความยาวสูงสุดของข้อความเดียว (ค่าเริ่มต้น 200000 ตัวอักษร) |
| RAM Limit | `ENDEAVOR_RAM_LIMIT_GB` | เพดาน RAM ของ model server + agent (ค่าเริ่มต้น: RAM เครื่อง − 4 GB) |
| Agent Server | `AGENT_SERVER_PORT`, `AGENT_SERVER_TOKEN`, `AGENT_AUTH_DISABLED` | ตั้งค่า authenticated backend สำหรับ Desktop app/custom clients |
| Workspace & Logs | `V2_WORKSPACE`, `V2_LOG_DIR`, `V2_LOG_MAX_ENTRIES` | path สำหรับไฟล์งานและ log |
| File & Vision Batch | `V2_READ_FILE_BATCH_MAX_FILES`, `V2_READ_FILE_BATCH_MAX_CHARS` | จำกัดจำนวนไฟล์และขนาดผลรวมของ parallel `read_file` batch; `read_image` จำกัด 10 ภาพต่อ batch ตาม vision turn budget |
| Web Tool Limits | `V2_WEB_SEARCH_MAX_RESULTS`, `V2_BROWSE_URL_MAX_CHARS`, `V2_WEB_EVIDENCE_MAX_CHARS`, `V2_BATCH_BROWSE_EVIDENCE_MAX_CHARS`, ฯลฯ | จำกัดขนาดผลลัพธ์จาก web tools |
| Web Cache | `V2_WEB_CACHE_MAX_ENTRIES`, `V2_WEB_CACHE_MAX_BYTES`, `V2_WEB_LIVE_CACHE_TTL_SECONDS` | จัดการ cache เนื้อหาเว็บ (ข้อมูลสด เช่น ราคา ใช้ TTL สั้น) |
| Summarization | `V2_SUMMARY_MAX_CHARS`, `V2_SUMMARY_SKIP_LLM_BELOW` | ควบคุมการสรุปผลลัพธ์ก่อนเข้า context |
| Settings ที่บันทึกไว้ | `V2_USER_SETTINGS_PATH` | ไฟล์ `user_settings.json` (Internet/Offline, OCR engine); ค่าเริ่มต้นอยู่ในโฟลเดอร์โปรเจกต์ และไม่ถูก commit |
| OCR (OpenThai) | `V2_OPENTHAI_OCR_DIR` | โฟลเดอร์ไฟล์โมเดล OpenThai (ค่าเริ่มต้น `~/Models/OpenThai2.1-OCR-Text`) |
| PDF to MD | `V2_PDF_VISION_MAX_SIDE`, `V2_PDF_LLM_TIMEOUT`, `V2_PDF_OCR_DPI` | ขนาดภาพหน้าที่ส่งให้โมเดล, เวลารอต่อหน้า, ความละเอียด OCR |
| Text to Speech | `V2_TTS_OMNIVOICE_PYTHON`, `V2_TTS_OMNIVOICE_DIR`, `V2_TTS_MAX_BYTES` | Python ของ env `omnivoice`, โฟลเดอร์ไฟล์โมเดล OmniVoice, ขนาดไฟล์สูงสุด |

ดูรายละเอียดทั้งหมดพร้อม comment อธิบายในไฟล์ `.env.example`

---

## Text to Speech, OCR และ Internet/Offline (ตัวเลือกเสริม)

โมเดลเสริมทั้งสอง (OCR และเสียง) **ถูกดาวน์โหลดโดยตัวช่วยติดตั้ง** (`agent_start.command` เรียก `install_library/install_models.sh` ให้ หรือรันเองได้ทุกเมื่อ: `bash install_library/install_models.sh`) และไม่ทำให้ agent หลักพึ่งสิ่งใดเพิ่ม: ถ้าไม่ได้ติดตั้ง แท็บ/สวิตช์จะบอกว่ายังใช้ไม่ได้ และ agent ทำงานตามปกติ. สคริปต์ข้ามสิ่งที่มีอยู่แล้ว, ข้าม OCR/เสียงได้ด้วย `AGENT_TH_SKIP_OCR=1` / `AGENT_TH_SKIP_VOICE=1`, และ **ถามก่อนโหลดเสียง** (~3 GB, CC-BY-NC)

**Internet / Offline** — ไม่ต้องติดตั้งอะไร: Settings → Internet. ค่าเริ่มต้น Online; เลือก Offline เพื่อซ่อนเครื่องมือเว็บจาก agent (สลับได้เมื่อ agent ว่างเท่านั้น)

**OCR แบบ OpenThai 2.0** (Apache-2.0, ONNX, CPU, น้ำหนักรวม ~4 MB):
```bash
# ตัวช่วยติดตั้งทำสองอย่างนี้ให้แล้ว (รันเองได้):
python scripts/install_openthai_ocr.py     # ดาวน์โหลดไฟล์โมเดล + ตรวจ SHA-256 ลง ~/Models/OpenThai2.1-OCR-Text
pip install pyclipper                       # แพ็กเกจเสริมที่ runtime ต้องใช้ (numpy / opencv / onnxruntime มีอยู่แล้ว)
```
จากนั้นเลือก OpenThai ที่ Settings → OCR. ไฟล์ runtime ที่ vendor ไว้ใน `tools/_openthai_ocr/` เป็นสำเนา byte-for-byte ของต้นฉบับ (ดู `NOTICE` และ SHA-256 ที่ pin ไว้ในเทสต์). ที่เป็นข้อจำกัดที่วัดไว้: อ่านเอกสารไทยที่สแกนสะอาดได้เร็วและตัวเลขยาว (เลขบัตร/เลขที่) ผิดน้อยกว่า Apple Vision แต่ภาษาอังกฤษ/ลายมือ/ภาพถ่ายยังต้องใช้ Apple Vision เป็นหลัก

**Text to Speech (OmniVoice)** — น้ำหนักโมเดลเป็น **CC-BY-NC: ใช้ส่วนตัว/ไม่ใช้เชิงพาณิชย์เท่านั้น**
1. **ตัวช่วยติดตั้งทำให้** (หลังถามยืนยัน): สร้าง conda env `omnivoice` (Python 3.11 + แพ็กเกจที่ pin ไว้ใน `install_library/requirements_voice.txt`) และดาวน์โหลดโมเดล `k2-fsa/OmniVoice` (commit ที่ทดสอบ, `model.safetensors` + `audio_tokenizer/`) ไป `~/Models/OmniVoice`; ถ้าติดตั้งไว้ที่อื่นให้ชี้ด้วย `V2_TTS_OMNIVOICE_PYTHON` / `V2_TTS_OMNIVOICE_DIR`. เสียงอ่านมีเฉพาะ OmniVoice เท่านั้น
2. เสียง: **มีเสียงมาตรฐาน "เสียงมาตรฐาน (VOX)" มากับรีโปแล้ว** (`voices_builtin/default/` เป็นคลิปสังเคราะห์ที่เจ้าของโปรเจกต์สร้างเอง ไม่ใช่เสียงคนจริง) แท็บ TTS เลือกให้เป็นอันดับแรก ไม่ต้องเตรียมอะไร อยากเพิ่มเสียงของตัวเอง: สร้างโฟลเดอร์ `workspace/text_to_speech/voices/<id>/` ที่มี `ref_voice.wav` (โมโน 16-bit ยาว 2–8 วินาที) และ `ref_voice.txt` (คำพูดในคลิปตรงตัว) และ `voice.json` (`{"label": "ชื่อที่แสดง"}` ไม่บังคับ) ถ้าตั้งชื่อโฟลเดอร์ว่า `default` จะใช้แทนเสียงมาตรฐาน **เสียงที่เพิ่มเองให้ใช้เฉพาะเสียงที่คุณมีสิทธิ์ใช้เท่านั้น** ความเร็วเริ่มต้นของการอ่านคือ 1.15 เท่า (ปรับได้ 0.8–1.2 ที่แถบเลื่อน) วิธีเตรียมข้อความให้ OmniVoice อ่านดี: `OMNIVOICE_TEXT_PREP.md`
3. เปิดแท็บ TTS → เลือกเสียง → เลือกไฟล์ `.txt`/`.md`

---

## ต่อ Custom Client / Telegram (`agent_server.py`)

ปกติ `python endeavor_agent.py` คือ CLI ล้วน — ไม่เปิด port อะไร ส่วน Desktop app จะเปิด `agent_server.py` ให้เอง

ถ้าต้องการต่อ **custom client หรือ Telegram bot ของตัวเอง** สามารถรัน `agent_server.py` เป็น FastAPI backend แยก processได้:

```bash
python agent_server.py   # เปิด WebSocket + REST บน http://127.0.0.1:8765
```

| Endpoint | ใช้ทำอะไร |
|---|---|
| `ws://localhost:8765/ws` | real-time chat พร้อม token streaming (Desktop app/custom client) |
| `POST /chat` | sync request/response (สำหรับ Telegram bot ฯลฯ) |
| `POST /upload` | อัปโหลดไฟล์เข้า `workspace/uploads/` แล้วคืน hint text สำหรับ Desktop app/custom client |
| `GET /status`, `/files`, `/file` | health check / อ่านไฟล์ workspace |

**Auth (สำคัญ):** ทุก request ต้องมี token —
- ครั้งแรกที่รัน `agent_server.py` มันจะ **gen token ให้อัตโนมัติ** แล้วเก็บไว้ที่ `.agent_token` (chmod 0600, ไม่ขึ้น git)
- เอาค่าจาก `.agent_token` ไปใส่:
  - REST: header `X-Auth-Token: <token>`
  - WebSocket: `Sec-WebSocket-Protocol` header หรือ query param `ws://localhost:8765/ws?token=<token>`
- ไม่มี token → 401 / connection ปิดทันที (กัน drive-by browser เรียก agent ของคุณโดยไม่รู้ตัว)
- dev only: `AGENT_AUTH_DISABLED=1 python agent_server.py` ปิด auth ชั่วคราว (อย่ารันค้างคู่กับเบราว์เซอร์ทั่วไป)

---

## Commands ใน CLI

```
menu          เปิด mode menu
/help         แสดง direct commands และ skills ที่ใช้ได้
/runtime      ดู model, Think Budget, server mode/owner/status แบบ read-only
/attach list  ดูไฟล์ที่รอแนบใน turn ถัดไป
/attach add "<path>"   แนบไฟล์ 1 ไฟล์ให้ turn ถัดไป
/attach clear ล้างไฟล์ Attach ที่รออยู่
/pin list     ดูไฟล์ Pin ของ CLI session
/pin add "<path>" [...]  Pin ไฟล์ให้อ่านก่อน reasoning (สูงสุด 10 ไฟล์)
/pin remove <index|path>  เอาไฟล์ออกจาก Pin
/pin clear    ล้าง Pin ทั้งหมด
/pdf_text "<path>" [--rewrite-thai]  แปลง PDF ผ่าน pipeline เดียวกับ Desktop app
/translate "<path>"    แปลเอกสารเป็นภาษาไทย (Ctrl+C = พัก; สั่งไฟล์เดิมเพื่อทำต่อ)
/tts "<path>" [--speed 0.8-1.2] [--voice <id>]  อ่านไฟล์ .txt/.md เป็นไฟล์เสียง (/tts voices ดูรายชื่อเสียง)
/models       ดูโมเดลที่ใช้ได้ พร้อมสถานะและพื้นที่ดิสก์
/models download <เลข>  ดาวน์โหลด พร้อมความเร็วและเวลาที่เหลือ (Ctrl+C = กลับไปคุยต่อ การโหลดไม่หยุด)
/models cancel <เลข>    หยุดดาวน์โหลด (เก็บส่วนที่ได้แล้วไว้โหลดต่อ)
/models delete <เลข>    ลบโมเดลหรือไฟล์ที่โหลดค้าง (แสดงโฟลเดอร์และถามยืนยันก่อน)
/internet [on|off]      เปิด/ปิดเครื่องมือเว็บ (ค่าเดียวกับ Settings ของ Desktop app)
/ocr [apple|openthai]   ดูหรือเลือกตัวอ่านข้อความในภาพ
/awake [list | stop <id|all>]  ดูหรือหยุดงานตั้งเวลา (งานจะทำงานเมื่อ Desktop app เปิดอยู่)
/history      โหลด conversation history เดิม
/compact      บีบอัด context ตอนนี้
/compact 70   ตั้งจุดย่ออัตโนมัติ (30, 40, 50, 60, 70 หรือ 80%)
/clear        เริ่ม session ใหม่
/exit         ออกจาก skill mode
exit / ออก   ปิดโปรแกรม
```

`Attach` ใช้กับ turn ถัดไปครั้งเดียว; `Pin` คงอยู่จนกว่าจะสั่ง `/pin clear` และใช้กฎอ่านไฟล์เดียวกับ backend/Desktop app. ครอบ path ที่มีช่องว่างด้วย quote. `/pdf_text` ใช้ตัวแปลง PDF เดียวกับ desktop app; เปิด LLM rewrite เฉพาะเมื่อใส่ `--rewrite-thai`.

---

## ต่อยอดได้ยังไง?

### เพิ่ม Tool ใหม่

สร้างไฟล์ใน `tools/` แค่นั้นเลย:

```python
# tools/my_tool.py
from langchain_core.tools import tool

@tool
def my_tool(query: str) -> str:
    """อธิบาย tool นี้ให้ agent เข้าใจ"""
    return "ผลลัพธ์"
```

จากนั้น import เพิ่มใน `tools/__init__.py` → agent ใช้ได้เลย

### เพิ่ม Skill Mode

สร้างไฟล์ `skills/<name>.md` พร้อม:

```markdown
## Role
## Workflow
## Tools allowed
## Output format
```

พิมพ์ `/<name>` ใน agent → เข้า skill mode ทันที

### ใช้โมเดลอื่น

default runtime model คือ **Qwen3.5-9B Uncensored**. ถ้าต้องการคุณภาพ reasoning สูงขึ้นสามารถเลือก **Qwen3.6-35B-A3B Heretic** หรือ **Qwen4-35B-A3B** (AR หรือ SSD Stream); เครื่องที่มี RAM ต่ำกว่า 24GB จะได้รับคำเตือนก่อน download/load เฉพาะ 35B แบบ AR แต่ยังยืนยันใช้ได้

วิธีปกติคือเลือกจาก **Settings ของ Desktop app** หรือ CLI `menu` โดยใช้ `workspace/runtime_settings.json` ร่วมกัน. ใน `Standalone` Agent TH เป็น owner ของ model server และสามารถ restart model/ย้าย port ของตัวเองได้; Settings มี Watchdog + Start/Stop/Reset. ใน `Shared MAX` TH เป็น client read-only: Model ล็อกตาม MAX VLM, Think Budget ยังเป็นของ TH และ lifecycle controls ถูกปิด. เมื่อกลับจาก Shared MAX ระบบคืน **standalone model เดิมของ TH** ไม่เอา model ของ MAX มาทับค่าที่เคยเลือกไว้

สำหรับ custom backend/port ให้ใช้ advanced override ซึ่งต้องตั้งคู่กันและจะล็อก Model ใน UI:

```bash
export V2_MODEL="TheCluster/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-MLX-mxfp4"
export MLX_BASE_URL="http://localhost:8081/v1"
python endeavor_agent.py
```

---

## License

MIT License + Commons Clause

ใช้ส่วนตัวและเพื่อการเรียนรู้ได้อย่างอิสระ
ห้ามนำไปใช้เชิงพาณิชย์โดยไม่ได้รับอนุญาตจากผู้พัฒนา

---

## ผู้พัฒนา

**HaloChamp**

- Website: [poomwat.com](https://www.poomwat.com)
- GitHub: [github.com/halochamp](https://github.com/halochamp)
- Email: [champoomwat@gmail.com](mailto:champoomwat@gmail.com)

มีคำถาม, แจ้งบั๊ก, หรืออยากต่อยอด — ติดต่อได้ตามช่องทางด้านบน

---

*สร้างโดย [HaloChamp](https://github.com/halochamp)*
