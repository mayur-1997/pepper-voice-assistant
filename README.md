# Pepper Voice Assistant: Offline Conversational AI on Jetson AGX Orin

A fully **offline** voice assistant for the **Pepper humanoid robot**, built for research on personal robots that support older adults aging at home. Speech recognition, sentiment classification and response generation all run locally on an **NVIDIA Jetson AGX Orin**: no cloud services, so conversations never leave the device.

Pepper asks a question, listens to the answer, understands how the person feels about it, and replies with a short, warm, context-aware response while gesturing, then moves on to the next question.

![System overview](docs/system_overview.png)

---

## How it works

![Pipeline](docs/pipeline.png)

| Step | Where | What happens |
|---|---|---|
| 1. Ask | Jetson → Pepper (SSH) | Jetson picks the next question; Pepper speaks it with gestures (`ALAnimatedSpeech`) |
| 2. Listen | Jetson (USB mic) | WebRTC voice activity detection waits for confirmed speech, records the answer and stops after 2 s of silence |
| 3. Transcribe | Jetson (GPU) | Whisper (`tiny.en`) turns the recording into text |
| 4. Classify | Jetson | An LLM (Phi-3.5 via Ollama) labels the answer **positive**, **negative** or **unclear**; a keyword heuristic is included as a fast alternative |
| 5. Reply | Jetson → Pepper (SSH) | The LLM rewrites the matching reference reply into 3 warm, natural sentences based on what the person said; Pepper speaks it sentence by sentence |
| 6. Repeat | Jetson | Unclear or empty answers prompt Pepper to ask again; otherwise it moves to the next question and rests at the end |

### Example exchange

> **Pepper:** To begin, what do you enjoy most about being a part of NC State?
>
> **Person:** *(talks about the campus culture, research environment and collaboration)*
>
> **Jetson:** sentiment classified as **positive** → reference reply: "That sounds wonderful; NC State truly feels vibrant with so much happening."
>
> **Pepper:** It's heartwarming to hear about your positive experiences here. The energy of innovation and collaboration must make every day a rewarding journey for you. Living at this nexus where academia thrives is truly an honor, one I believe resonates deeply with many in our community as well.

---

## Latency

Measured on the Jetson AGX Orin, from the end of the person's answer to Pepper's reply being ready:

| Answer length | Whisper | LLM | Total |
|---|---|---|---|
| 30 s | 2 s | 2 s | **4 s** |
| 45 s | 2 s | 2 s | **4 s** |
| 60 s | 3 s | 3 s | **6 s** |

---

## Hardware and software

**Hardware**
- SoftBank Robotics **Pepper** (NAOqi), reachable over the network by SSH
- **NVIDIA Jetson AGX Orin**
- External **USB microphone** connected to the Jetson

**Software (on the Jetson)**
- Python 3 with the packages in `requirements.txt` (Whisper, PyTorch, sounddevice, webrtcvad)
- [Ollama](https://ollama.com) serving the LLM locally

---

## Setup

```bash
# 1. Install the Python packages
pip install -r requirements.txt

# 2. Install Ollama and pull the model
ollama pull phi3.5

# 3. Find your USB microphone's device index
python -m sounddevice

# 4. Configure (or edit the defaults at the top of the script)
export PEPPER_IP=192.168.1.10          # Pepper's IP address
export PEPPER_SSH_KEY=~/.ssh/id_rsa    # SSH key authorized on Pepper
export MIC_DEVICE_INDEX=24             # from step 3
export OLLAMA_MODEL=phi3.5             # optional: any Ollama model tag

# 5. Run
python pepper_assistant.py
```

Pepper runs an older SSH server, so the script enables `ssh-rsa` for compatibility. To change the conversation, edit `QUESTIONS_AND_REPLIES` in the script: each entry has a question plus a reference reply for positive and negative answers.

---

## Design notes

- **Privacy by design:** audio, transcripts and model inference stay on the Jetson. Recorded `.wav` files are excluded from Git.
- **Robust listening:** speech must be detected in 5 consecutive 30 ms frames before recording starts, which filters out short noises; recording stops after 2 s of silence.
- **Grounded replies:** the LLM rewrites a reference reply instead of answering freely, which keeps responses on topic and appropriate for older adults.
- **Model warm-up:** the LLM is preloaded on the GPU at start-up so the first reply is not delayed.

---

## Author

**Mayur Sanap**, Ph.D. candidate, Electrical and Computer Engineering, NC State University · [GitHub](https://github.com/mayur-1997) · [LinkedIn](https://www.linkedin.com/in/mayur-sanap/)
