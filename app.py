import sys

import gradio as gr
from voxcpm import VoxCPM

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)


def clone(voice, text, consent):
    if not consent:
        raise gr.Error("Please confirm you have permission to use this voice.")
    if not voice:
        raise gr.Error("Upload or record a voice sample.")
    if not text.strip():
        raise gr.Error("Type some text.")
    wav = model.generate(
        text=text.strip(),
        reference_wav_path=voice,
        cfg_value=2.0,
        inference_timesteps=10,
    )
    return model.tts_model.sample_rate, wav


demo = gr.Interface(
    fn=clone,
    inputs=[
        gr.Audio(type="filepath", label="Voice sample (5-15 sec, clear)"),
        gr.Textbox(lines=5, label="Text (Hindi, English, etc.)"),
        gr.Checkbox(label="This is my voice, or I have permission to use it"),
    ],
    outputs=gr.Audio(label="Cloned voice"),
    title="Free Voice Cloning",
)

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
