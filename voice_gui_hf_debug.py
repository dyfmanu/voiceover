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

MICROPHONE = "alsa_input.pci-0000_00_1f.3-platform-skl_hda_dsp_generic.HiFi__hw_sofhdadsp_6__source"

class VoiceToTypeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎤 Voice to Type (Debug)")
        self.root.geometry("900x700")
        self.root.resizable(False, False)

        self.recording = False
        self.audio_file = None
        self.process = None
        self.pipe = None

        # Status label
        self.status_label = tk.Label(
            root, text="Starting...", font=("Arial", 12, "bold"), fg="orange"
        )
        self.status_label.pack(pady=10)

        # Debug output
        tk.Label(root, text="Debug Output:", font=("Arial", 10, "bold")).pack(anchor="w", padx=10)
        self.debug_text = scrolledtext.ScrolledText(
            root, height=8, width=100, font=("Courier", 8)
        )
        self.debug_text.pack(padx=10, pady=5, fill="both", expand=True)

        # Transcript display
        tk.Label(root, text="Transcribed Text:", font=("Arial", 10, "bold")).pack(anchor="w", padx=10)
        self.transcript_text = scrolledtext.ScrolledText(
            root, height=6, width=100, font=("Courier", 9)
        )
        self.transcript_text.pack(padx=10, pady=5, fill="both", expand=True)

        # Button frame
        button_frame = tk.Frame(root)
        button_frame.pack(pady=10)

        self.record_btn = tk.Button(
            button_frame, text="🎤 Record", command=self.start_recording,
            font=("Arial", 12), width=12, bg="lightblue"
        )
        self.record_btn.grid(row=0, column=0, padx=5)

        self.stop_btn = tk.Button(
            button_frame, text="⏹️  Stop", command=self.stop_recording,
            font=("Arial", 12), width=12, bg="lightcoral", state="disabled"
        )
        self.stop_btn.grid(row=0, column=1, padx=5)

        self.type_btn = tk.Button(
            button_frame, text="⌨️  Type to Notepad", command=self.type_text,
            font=("Arial", 12), width=15, bg="lightgreen"
        )
        self.type_btn.grid(row=0, column=2, padx=5)

        # Load model in background
        threading.Thread(target=self._load_model, daemon=True).start()

    def _log(self, msg):
        print(msg)
        self.debug_text.insert("end", msg + "\n")
        self.debug_text.see("end")
        self.root.update()

    def _load_model(self):
        try:
            self._log("=" * 80)
            self._log("MODEL LOADING STARTED")
            self._log("=" * 80)

            self._log(f"PyTorch version: {torch.__version__}")
            self._log(f"CUDA available: {torch.cuda.is_available()}")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._log(f"Device: {device}")

            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self._log(f"Torch dtype: {torch_dtype}")

            model_id = "distil-whisper/distil-small.en"
            self._log(f"\nDownloading model: {model_id}")
            self._log("This may take 2-5 minutes on first run...")

            self._log("\n[1/3] Loading model...")
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            self._log("✅ Model loaded")

            self._log("\n[2/3] Moving to device...")
            model = model.to(device)
            self._log(f"✅ Model moved to {device}")

            self._log("\n[3/3] Loading processor...")
            processor = AutoProcessor.from_pretrained(model_id)
            self._log("✅ Processor loaded")

            self._log("\nCreating pipeline...")
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                torch_dtype=torch_dtype,
                device=device,
            )
            self._log("✅ Pipeline created")

            self._log("\n" + "=" * 80)
            self._log("✅ MODEL READY!")
            self._log("=" * 80)
            self.status_label.config(text="✅ Ready to Record", fg="green")
            self.record_btn.config(state="normal")

        except Exception as e:
            self._log(f"\n❌ ERROR: {type(e).__name__}")
            self._log(f"Message: {str(e)}")
            import traceback
            self._log("\nFull traceback:")
            self._log(traceback.format_exc())
            self.status_label.config(text="❌ Model Load Failed", fg="red")

    def start_recording(self):
        self.recording = True
        self.audio_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        self._log(f"\n🎤 Recording to: {self.audio_file}")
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

        self._log("⏹️  Recording stopped")
        self.recording = False
        self.status_label.config(text="⏳ Transcribing...", fg="orange")
        self.stop_btn.config(state="disabled")

        threading.Thread(target=self._transcribe, daemon=True).start()

    def _transcribe(self):
        try:
            if not self.pipe:
                self._log("❌ Model not loaded!")
                self.status_label.config(text="❌ Model not loaded", fg="red")
                self.record_btn.config(state="normal")
                return

            self._log(f"\nTranscribing file: {self.audio_file}")
            result = self.pipe(self.audio_file)
            text = result["text"].strip()

            self._log(f"✅ Transcribed: {text}")
            self.transcript_text.delete("1.0", "end")
            self.transcript_text.insert("1.0", text)

            if os.path.exists(self.audio_file):
                os.remove(self.audio_file)

            self.status_label.config(text="✅ Ready", fg="green")
            self.record_btn.config(state="normal")

        except Exception as e:
            self._log(f"❌ Transcription Error: {str(e)}")
            import traceback
            self._log(traceback.format_exc())
            self.status_label.config(text="❌ Transcription Failed", fg="red")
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
