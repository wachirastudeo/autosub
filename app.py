import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading, queue, os, warnings

# ซ่อนคำเตือนที่น่ารำคาญ
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)

import whisper
import torch
from pydub import AudioSegment

q = queue.Queue()
model = None
tokenizer_obj = None
current_model_name = ""
is_thonburian = False

THONBURIAN_MODELS = {
    "Thonburian (Medium + Timestamp)": "biodatlab/whisper-th-medium-timestamp",
    "Thonburian (Small)": "biodatlab/whisper-th-small-combined",
}

# ===== PRELOAD =====
def preload_model(model_name="base"):
    global model, tokenizer_obj, current_model_name, is_thonburian
    if model_name == current_model_name:
        return
    try:
        q.put(("status", f"กำลังโหลด {model_name}... (ครั้งแรกดาวน์โหลดนาน)"))

        if model_name in THONBURIAN_MODELS:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            hf_id = THONBURIAN_MODELS[model_name]
            q.put(("status", f"ดาวน์โหลดโมเดล {model_name}..."))
            proc = WhisperProcessor.from_pretrained(hf_id)
            mdl = WhisperForConditionalGeneration.from_pretrained(hf_id)
            mdl.eval()
            model = (mdl, proc)
            is_thonburian = True
        else:
            model = whisper.load_model(model_name, device="cpu")
            is_thonburian = False

        current_model_name = model_name
        q.put(("status", f"พร้อมใช้งาน ({model_name}) ✓"))
    except Exception as e:
        q.put(("error", f"โหลดโมเดลล้มเหลว: {e}"))


# ===== FORMAT TIME =====
def format_time(seconds):
    if seconds is None:
        seconds = 0
    ms = int((seconds % 1) * 1000)
    s = int(seconds)
    h = s // 3600
    m = (s % 3600) // 60
    s = s % 60
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


# ===== PROCESS THONBURIAN =====
def make_fixed_chunks(audio_array, sample_rate, chunk_sec=15):
    """แบ่งเสียงแบบ fixed window ทุก chunk_sec วินาที"""
    import numpy as np
    chunk_size = int(chunk_sec * sample_rate)
    total = len(audio_array)
    chunks = []
    for i in range(0, total, chunk_size):
        start_samp = i
        end_samp = min(i + chunk_size, total)
        start_s = start_samp / sample_rate
        end_s = end_samp / sample_rate
        chunks.append((start_s, end_s, audio_array[start_samp:end_samp]))
    return chunks


def transcribe_thonburian(file_path, total_duration_ms):
    mdl, proc = model
    import librosa
    import numpy as np

    SAMPLE_RATE = 16000

    q.put(("status", "กำลังโหลดไฟล์เสียง..."))
    audio_array, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)

    q.put(("status", "กำลังแบ่ง chunk ทุก 3 วินาที..."))
    chunks = make_fixed_chunks(audio_array, SAMPLE_RATE, chunk_sec=3)

    num_chunks = len(chunks)
    forced_ids = proc.get_decoder_prompt_ids(language="th", task="transcribe")

    srt_output = ""
    index = 1

    for i, (chunk_start_sec, chunk_end_sec, chunk_audio) in enumerate(chunks):
        percent = int(((i + 1) / num_chunks) * 99)
        q.put(("progress", percent))
        q.put(("status", f"กำลังถอดความ... {i+1}/{num_chunks} ({percent}%)"))

        # pad ถ้า chunk สั้นเกิน
        MIN_SAMPLES = SAMPLE_RATE  # อย่างน้อย 1 วินาที
        if len(chunk_audio) < MIN_SAMPLES:
            chunk_audio = np.pad(chunk_audio, (0, MIN_SAMPLES - len(chunk_audio)))

        inputs = proc(chunk_audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        input_features = inputs.input_features

        with torch.no_grad():
            predicted_ids = mdl.generate(
                input_features,
                forced_decoder_ids=forced_ids,
            )

        text = proc.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
        # ลบช่องว่างระหว่างตัวอักษรไทย (โมเดลเว้นวรรคทุก token)
        import re
        text = re.sub(r'(?<=[\u0e00-\u0e7f]) (?=[\u0e00-\u0e7f])', '', text)

        if text:
            srt_output += f"{index}\n"
            srt_output += f"{format_time(chunk_start_sec)} --> {format_time(chunk_end_sec)}\n"
            srt_output += f"{text}\n\n"
            index += 1

    return srt_output


# ===== PROCESS AUDIO =====
def process_audio(file_path):
    global model, is_thonburian
    if model is None:
        messagebox.showwarning("คำเตือน", "กรุณารอให้ระบบโหลด AI เสร็จก่อน")
        return
    try:
        q.put(("status", "กำลังเปิดไฟล์เสียง..."))
        audio = AudioSegment.from_file(file_path)
        total_duration_ms = len(audio)

        q.put(("progress_max", 100))
        q.put(("mode", "determinate"))
        q.put(("progress", 0))

        if is_thonburian:
            srt_output = transcribe_thonburian(file_path, total_duration_ms)
        else:
            q.put(("status", "AI กำลังประมวลผล... (แถบจะค้างแล้วก้าวกระโดดทีเดียว)"))
            q.put(("mode", "indeterminate"))
            q.put(("start", ""))

            result = model.transcribe(file_path, language="th", fp16=False, verbose=False)

            q.put(("stop", ""))
            q.put(("mode", "determinate"))

            segments = result.get("segments", [])
            srt_output = ""
            index = 1
            for seg in segments:
                start, end, text = seg["start"], seg["end"], seg["text"].strip()
                if not text:
                    continue
                srt_output += f"{index}\n"
                srt_output += f"{format_time(start)} --> {format_time(end)}\n"
                srt_output += f"{text}\n\n"
                index += 1
                percent = int((end * 1000 / total_duration_ms) * 100)
                if percent > 100: percent = 100
                q.put(("progress", percent))

        # บันทึกไฟล์
        filename = os.path.basename(file_path)
        output_name = os.path.splitext(filename)[0] + ".srt"
        output_path = os.path.join(os.getcwd(), output_name)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(srt_output)

        q.put(("progress", 100))
        q.put(("done", f"เสร็จแล้ว! ไฟล์อยู่ที่:\n{output_path}"))

    except Exception as e:
        q.put(("stop", ""))
        q.put(("error", str(e)))


# ===== UI BUTTONS =====
def open_folder():
    os.startfile(os.getcwd())

def change_model(event):
    selected = model_choice.get()
    threading.Thread(target=preload_model, args=(selected,), daemon=True).start()

def start_process():
    file_path = filedialog.askopenfilename(
        filetypes=[("Audio/Video files", "*.wav *.mp3 *.m4a *.flac *.mp4 *.mkv")]
    )
    if not file_path:
        return
    threading.Thread(target=process_audio, args=(file_path,), daemon=True).start()


# ===== UI UPDATE LOOP =====
def update_ui():
    try:
        while True:
            msg = q.get_nowait()
            if msg[0] == "status":
                status_var.set(msg[1])
            elif msg[0] == "progress":
                progress_bar["value"] = msg[1]
            elif msg[0] == "progress_max":
                progress_bar["maximum"] = msg[1]
            elif msg[0] == "mode":
                progress_bar["mode"] = msg[1]
            elif msg[0] == "start":
                progress_bar.start(8)
            elif msg[0] == "stop":
                progress_bar.stop()
            elif msg[0] == "done":
                status_var.set(msg[1])
                messagebox.showinfo("เสร็จแล้ว", msg[1])
            elif msg[0] == "error":
                messagebox.showerror("เกิดข้อผิดพลาด", str(msg[1]))
    except queue.Empty:
        pass
    root.after(100, update_ui)


# ===== BUILD UI =====
root = tk.Tk()
root.title("Thai Subtitle Generator (Thonburian)")
root.geometry("520x400")
root.resizable(False, False)

status_var = tk.StringVar(value="กำลังเริ่มต้น...")

tk.Label(root, text="เลือกโมเดล AI (Thonburian แม่นกว่าสำหรับภาษาไทย):", font=("Arial", 10)).pack(pady=(14, 2))

model_choice = ttk.Combobox(root, width=36, state="readonly", values=[
    "Thonburian (Medium + Timestamp)",
    "Thonburian (Small)",
    "base",
    "small",
    "medium",
])
model_choice.set("base")
model_choice.pack()
model_choice.bind("<<ComboboxSelected>>", change_model)

tk.Button(
    root, text="📂  เลือกไฟล์เสียง / วิดีโอ", command=start_process,
    height=2, width=30, bg="#1976D2", fg="white", font=("Arial", 11, "bold")
).pack(pady=18)

progress_bar = ttk.Progressbar(root, orient="horizontal", length=460, mode="determinate")
progress_bar.pack(pady=4)

tk.Label(root, textvariable=status_var, wraplength=480, justify="center", font=("Arial", 9)).pack(pady=6)

tk.Button(root, text="📁  เปิดโฟลเดอร์ที่เก็บไฟล์", command=open_folder,
          bg="#607D8B", fg="white").pack(pady=8)

# โหลดโมเดล base เป็นค่าเริ่มต้น
threading.Thread(target=preload_model, args=("base",), daemon=True).start()

update_ui()
root.mainloop()