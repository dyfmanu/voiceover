#!/usr/bin/env python3
import subprocess
import tempfile
import os
from pynput import keyboard
import time

recording = False
audio_file = None

def on_release(key):
    global recording, audio_file
    try:
        if key == keyboard.Key.pause:
            if not recording:
                print("🎤 Recording... (Press PAUSE/BREAK again to stop)")
                recording = True
                audio_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
                subprocess.Popen([
                    "ffmpeg", "-f", "pulse", "-i", "default",
                    "-t", "30", audio_file, "-y"
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                print("⏹️  Transcribing...")
                recording = False
                time.sleep(1)
                subprocess.run([
                    "whisper", audio_file, "--model", "tiny",
                    "--device", "cpu", "--output_format", "txt",
                    "--output_dir", "/tmp"
                ], capture_output=True, text=True)
                txt_file = audio_file.replace(".wav", ".txt")
                if os.path.exists(txt_file):
                    with open(txt_file) as f:
                        text = f.read().strip()
                        subprocess.run(["xdotool", "type", text])
                    os.remove(txt_file)
                if os.path.exists(audio_file):
                    os.remove(audio_file)
                print("✅ Typed!")
    except Exception as e:
        print(f"Error: {e}")

print("🚀 Voice Dictation Ready!")
print("Press PAUSE/BREAK key to start/stop recording")
print("Press Ctrl+C to exit\n")

with keyboard.Listener(on_release=on_release) as listener:
    listener.join()
