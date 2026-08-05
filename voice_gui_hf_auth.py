#!/usr/bin/env python3
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
import subprocess
import tempfile
import os
import threading
import time
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from huggingface_hub import login, get_session

MICROPHONE = "alsa_input.pci-0000_00_1f.3-platform-skl_hda_dsp_generic.HiFi__hw_sofhdadsp_6__source"

# Lightweight models from HF
MODELS = {
    "Distil-Whisper Small (fastest)": "distil-whisper/distil-small.en",
    "Distil-Whisper Medium": "distil-whisper/distil-medium.en",
    "Whisper Tiny (CPU friendly)": "openai/whisper-tiny.en",
}

class VoiceToTypeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎤 Voice to Type (HF Auth)")
        self.root.geometry("800x600")
        self.root.resizable(False, False)

        self.recording = False
        self.audio_file = None
        self.process = None
        self.pipe = None
        self.selected_model = "Distil-Whisper Small (fastest)"

        # Status label
        self.status_label = tk.Label(
            root, text="Checking HF login...", font=("Arial", 12), fg="orange"
        )
        self.status_label.pack(pady=10)

        # Model info label
        self.model_info = tk.Label(
            root, text="", font=("Arial", 9), fg="blue"
        )
        self.model_info.pack()

        # Model selection frame
        model_frame = tk.Frame(root)
        model_frame.pack(pady=10)
        tk.Label(model_frame, text="Model:", font=("Arial", 10)).pack(side="left", padx=5)

        self.model_combo = ttk.Combobox(
            model_frame, values=list(MODELS.keys()), state="readonly", width=40
        )
        self.model_combo.set(self.selected_model)
        self.model_combo.pack(side="left", padx=5)
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_change)

        # Transcript display
        tk.Label(root, text="Transcribed Text:", font=("Arial", 10, "bold")).pack(anchor="w", padx=10)
        self.transcript_text = scrolledtext.ScrolledText(
            root, height=12, width=90, font=("Courier", 9)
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

        # Load model in background
        threading.Thread(target=self._load_model, daemon=True).start()

    def _on_model_change(self, event):
        self.selected_model = self.model_combo.get()
        self.pipe = None
        self.status_label.config(text="Loading model...", fg="orange")
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        try:
            model_name = self.selected_model
            model_id = MODELS[model_name]

            self.status_label.config(text=f"Loading {model_name}...", fg="orange")
            self.root.update()

            device = "cuda" if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            model = model.to(device)

            processor = AutoProcessor.from_pretrained(model_id)

            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                torch_dtype=torch_dtype,
                device=device,
            )

            self.model_info.config(text=f"✅ {model_name} | Device: {device}")
            self.status_label.config(text="✅ Ready", fg="green")
            self.record_btn.config(state="normal")

        except Exception as e:
            self.status_label.config(text=f"❌ Error: {str(e)[:50]}", fg="red")
            self.model_info.config(text="Failed to load model")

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
            if not self.pipe:
                self.status_label.config(text="❌ Model not loaded", fg="red")
                self.record_btn.config(state="normal")
                return

            result = self.pipe(self.audio_file)
            text = result["text"].strip()

            self.transcript_text.delete("1.0", "end")
            self.transcript_text.insert("1.0", text)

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
