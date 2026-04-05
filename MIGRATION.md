# 🚚 ขั้นตอนย้าย autosub ไปเครื่องใหม่

## เครื่องเก่า — เตรียมไฟล์

```powershell
# Export dependency ทั้งหมด
.venv\Scripts\pip freeze > requirements.txt
```

---

## คัดลอกไฟล์ไปเครื่องใหม่

เอาเฉพาะไฟล์เหล่านี้:

```
autosub/
├── app.py
├── test_whisper.py
├── transcribe_simple.py
└── requirements.txt
```

> ❌ **ไม่ต้องเอา:** `.venv/`, `chunks/`, ไฟล์ `.srt` ต่างๆ

---

## เครื่องใหม่ — ติดตั้ง

### 1. ติดตั้ง Python (3.10 หรือ 3.11)

👉 https://www.python.org/downloads/

### 2. ติดตั้ง FFmpeg

👉 https://ffmpeg.org/download.html

> อย่าลืมเพิ่ม FFmpeg ใน **PATH** ด้วย

### 3. ตั้งค่าโปรเจกต์

```powershell
# สร้าง virtual environment
python -m venv .venv

# Activate
.venv\Scripts\activate

# ติดตั้ง dependency
pip install -r requirements.txt
```

### 4. (ถ้าต้องการใช้แบบ Offline) — ย้ายโมเดล Whisper

คัดลอกโฟลเดอร์นี้จากเครื่องเก่าไปเครื่องใหม่ในตำแหน่งเดิม:

```
C:\Users\<username>\.cache\huggingface\
```

> ถ้าข้ามขั้นนี้ โมเดลจะ **download อัตโนมัติ** ครั้งแรกที่รัน (ต้องใช้อินเตอร์เน็ต)

### 5. รันโปรแกรม

```powershell
.venv\Scripts\activate
python app.py
```

---

## ⚡ สรุปเร็ว

| ขั้นตอน | คำสั่ง |
|---|---|
| สร้าง venv | `python -m venv .venv` |
| Activate | `.venv\Scripts\activate` |
| ติดตั้ง packages | `pip install -r requirements.txt` |
| รัน | `python app.py` |
