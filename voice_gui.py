#!/usr/bin/env python3
import tkinter as tk
from tkinter import messagebox, scrolledtext
import subprocess
import tempfile
import os
import threading
import time

MICROPHONE = "alsa_input.pci-0000_00_1f.3-platform-skl_hda_dsp_generic.HiFi__hw_sofhdadsp_6__source"

class VoiceToTypeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎤 Voice to Type")
        self.root.geometry("600x400")
        self.root.resizable(False, False)

        self.recording = False
        self.audio_file = None
        self.process = None

        # Status label
        self.status_label = tk.Label(
            root, text="Ready", font=("Arial", 12), fg="green"
        )
        self.status_label.pack(pady=10)

        # Transcript display
        tk.Label(root, text="Transcribed Text:", font=("Arial", 10, "bold")).pack(anchor="w", padx=10)
        self.transcript_text = scrolledtext.ScrolledText(
            root, height=8, width=70, font=("Courier", 9)
        )
        self.transcript_text.pack(padx=10, pady=5, fill="both", expand=True)

        # Button frame
        button_frame = tk.Frame(root)
        button_frame.pack(pady=10)

        # Record button
        self.record_btn = tk.Button(
            button_frame, text="🎤 Record", command=self.start_recording,
            font=("Arial", 12), width=12, bg="lightblue"
        )
        self.record_btn.grid(row=0, column=0, padx=5)

        # Stop button
        self.stop_btn = tk.Button(
            button_frame, text="⏹️  Stop", command=self.stop_recording,
            font=("Arial", 12), width=12, bg="lightcoral", state="disabled"
        )
        self.stop_btn.grid(row=0, column=1, padx=5)

        # Type button
        self.type_btn = tk.Button(
            button_frame, text="⌨️  Type to Notepad", command=self.type_text,
            font=("Arial", 12), width=15, bg="lightgreen"
        )
        self.type_btn.grid(row=0, column=2, padx=5)

        # Instructions
        instructions = tk.Label(
            root,
            text="1. Click Record → Say something → Click Stop\n2. Transcription appears above\n3. Click Type to send text to notepad (ensure notepad is focused)",
            font=("Arial", 9), justify="left", fg="gray"
        )
        instructions.pack(anchor="w", padx=10, pady=5)

    def start_recording(self):
        self.recording = True
        self.audio_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        self.status_label.config(text="🎤 Recording...", fg="red")
        self.record_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.transcript_text.delete("1.0", "end")

        self.process = subprocess.Popen(
            ["ffmpeg", "-f", "pulse", "-i", MICROPHONE, "-t", "120", self.audio_file, "-y"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    def stop_recording(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()

        self.recording = False
        self.status_label.config(text="⏳ Transcribing...", fg="orange")
        self.stop_btn.config(state="disabled")

        threading.Thread(target=self._transcribe, daemon=True).start()

    def _transcribe(self):
        try:
            time.sleep(1)
            subprocess.run(
                ["whisper", self.audio_file, "--model", "tiny",
                 "--device", "cpu", "--output_format", "txt", "--output_dir", "/tmp"],
                capture_output=True, text=True, timeout=60
            )

            txt_file = self.audio_file.replace(".wav", ".txt")
            if os.path.exists(txt_file):
                with open(txt_file) as f:
                    text = f.read().strip()
                self.transcript_text.delete("1.0", "end")
                self.transcript_text.insert("1.0", text)
                os.remove(txt_file)

            if os.path.exists(self.audio_file):
                os.remove(self.audio_file)

            self.status_label.config(text="✅ Ready", fg="green")
            self.record_btn.config(state="normal")

        except Exception as e:
            self.status_label.config(text=f"❌ Error: {str(e)[:30]}", fg="red")
            self.record_btn.config(state="normal")

    def type_text(self):
        text = self.transcript_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("No Text", "No transcribed text to type!")
            return

        messagebox.showinfo(
            "Ready to Type",
            "Click OK when notepad is focused.\nText will be typed automatically."
        )
        time.sleep(0.5)
        subprocess.run(["xdotool", "type", text])
        messagebox.showinfo("Done", "Text typed!")

if __name__ == "__main__":
    root = tk.Tk()
    app = VoiceToTypeApp(root)
    root.mainloop()
