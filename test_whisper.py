import whisper
import os
import wave
import struct

def create_silent_wav(path, duration_sec=1):
    sample_rate = 16000
    num_samples = int(sample_rate * duration_sec)
    with wave.open(path, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        for _ in range(num_samples):
            f.writeframesraw(struct.pack('<h', 0))

test_wav = "test_silent.wav"
create_silent_wav(test_wav)

try:
    print("Loading model...")
    model = whisper.load_model("tiny", device="cpu")
    print("Transcribing (fp16=False)...")
    # This should not throw the FP16 warning or hang
    result = model.transcribe(test_wav, fp16=False)
    print("Transcription successful!")
    print(f"Result: {result['text']}")
finally:
    if os.path.exists(test_wav):
        os.remove(test_wav)
