# Premanand Ji Maharaj's SLM — Hindi QLoRA Fine-Tuning Experiment

An end-to-end, zero-budget experiment exploring how to build a local Hindi Small Language Model (SLM) inspired by the conversational tone, philosophy, and phrasing of Shri Premanand Maharaj Ji's public *pravachan* transcripts.

Trained using **Unsloth + QLoRA (4-bit)** on the **Google Colab Free Tier (Tesla T4, ~14.5 GB VRAM)**, with **Ollama** as the intended local inference target.

---

## 🎯 Project Goal
- Build a clean, custom Hindi Q&A dataset from public YouTube transcripts.
- Fine-tune `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` using QLoRA within free T4 VRAM limits.
- Evaluate generation quality on unseen Hindi spiritual questions before exporting to `GGUF (q4_k_m)` for local Ollama deployment.

---

## 🛠️ Tech Stack & Infrastructure
- **Base Model:** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`
- **Fine-Tuning:** Unsloth, PEFT (LoRA), TRL (`SFTTrainer`), `adamw_8bit`
- **Training Infra:** Google Colab Free Tier — Tesla T4 (`fp16=True`, `bf16=False`)
- **Data Extraction & Cleaning:** `yt-dlp` + custom transcript cleaning into JSONL chat format
- **Local Target:** ThinkPad + Ollama

---

## 📂 Data Pipeline
1. Extracted YouTube transcripts from multiple *pravachan* videos using `yt-dlp`.
2. Cleaned ASR spelling errors, removed filler repetitions, and skipped cut-off greetings.
3. Structured **113 Q&A pairs** into `dataset.jsonl` using the standard chat schema:
   ```json
   {"messages": [{"role": "user", "content": "<devotee question>"}, {"role": "assistant", "content": "<Maharaj Ji response style>"}]}
