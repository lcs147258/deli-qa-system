import sys, time
from faster_whisper import WhisperModel

t0 = time.time()
model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
segments, info = model.transcribe(
    "/workspace/interview.wav",
    language="zh",
    beam_size=2,
    vad_filter=True,
    vad_parameters=dict(min_silence_duration_ms=500),
    initial_prompt="以下是普通话面试对话，请使用简体中文并加上标点符号。",
    condition_on_previous_text=False,
)
with open("/workspace/transcript_raw.txt", "w", encoding="utf-8") as f:
    for s in segments:
        line = f"[{int(s.start//60):02d}:{int(s.start%60):02d}] {s.text.strip()}"
        f.write(line + "\n")
        f.flush()
        print(line, flush=True)
print("DONE", time.time() - t0, flush=True)
