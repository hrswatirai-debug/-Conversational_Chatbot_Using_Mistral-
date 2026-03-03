# 🤖 Mistral 7B Conversational Chatbot

A production-ready conversational AI chatbot built on **Mistral 7B Instruct v0.2**, designed to run on a free Google Colab T4 GPU using 4-bit NF4 quantization. Features rolling conversation memory, guardrail filters, and a clean interactive chat loop.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Configuration](#configuration)
- [Guardrail System](#guardrail-system)
- [Known Limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Overview

This project demonstrates how to deploy a 7-billion-parameter large language model as a fully functional chatbot inside a Google Colab notebook — for free. By applying **4-bit NF4 quantization** via `bitsandbytes`, the model is compressed from ~14 GB down to ~4 GB, fitting entirely within the 15 GB VRAM of a Colab T4 GPU. No paid cloud GPU or local hardware required.

The notebook is structured as a step-by-step guide: install dependencies, authenticate, verify hardware, load the model, and start chatting — all in under 10 cells.

---

## Features

- **4-bit NF4 Quantization** — Compresses Mistral 7B to fit on a free T4 GPU with no CPU/disk offloading
- **Official Chat Template** — Uses `apply_chat_template` with `return_dict=True` for correct `input_ids` and `attention_mask` handling
- **Rolling Conversation Memory** — Maintains context across turns with automatic trimming to stay within the 4096-token limit
- **Guardrail Filter** — Post-generation scan that flags over-confident or unverified claims and appends a disclaimer
- **System Prompt** — Instructs the model to be factual, avoid hallucination, and ask clarifying questions
- **Graceful Chat Loop** — Supports `quit` and `reset` commands, handles `KeyboardInterrupt` cleanly
- **Debug Mode** — Optional token count logging per turn via `chat(user_input, debug=True)`

---

## Requirements

| Requirement | Details |
|---|---|
| Platform | Google Colab (free tier) |
| Runtime | T4 GPU (15 GB VRAM) |
| Python | 3.10+ |
| Hugging Face Account | Required — model is gated |
| HF Token | Read access token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

### Python Packages

```
transformers
accelerate
huggingface_hub
torch
bitsandbytes
sentencepiece
```

All installed automatically in Cell 1.

---

## Quick Start

### 1. Open in Google Colab

Upload `Mistral_Chatbot_Colab.ipynb` to [colab.research.google.com](https://colab.research.google.com) or open it directly from this repository.

### 2. Set Runtime to T4 GPU

```
Runtime → Change runtime type → Hardware accelerator → T4 GPU
```

### 3. Add Your Hugging Face Token

1. Click the **lock icon** (🔑) in the Colab left sidebar
2. Click **Add new secret**
3. Name: `HF_TOKEN`
4. Value: your token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

> You must also accept the model license at [huggingface.co/mistralai/Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) before downloading.

### 4. Run All Cells

```
Runtime → Run all
```

After Cell 1 installs packages, **restart the runtime** when prompted, then run all cells again from Cell 2 onward.

### 5. Start Chatting

When Cell 9 runs, you will see:

```
============================================================
  Mistral 7B Chatbot
  Type your message and press Enter.
  Commands:  quit = exit   |   reset = clear history
============================================================

You: 
```

---

## Project Structure

```
mistral-chatbot/
├── Mistral_Chatbot_Colab.ipynb   # Main notebook (run this in Colab)
└── README.md                     # This file
```

### Notebook Cell Summary

| Cell | Purpose |
|------|---------|
| 1 | Install all required packages |
| 2 | Authenticate with Hugging Face |
| 3 | Verify GPU availability and VRAM |
| 4 | Load Mistral 7B with 4-bit NF4 quantization |
| 5 | Verify device map (all layers should show `cuda:0`) |
| 6 | Define system prompt and guardrail filter |
| 7 | Set up rolling conversation memory with context trimming |
| 8 | Define the `chat()` inference function |
| 9 | Run the interactive chat loop |

---

## How It Works

### Model Loading

The model is loaded with `BitsAndBytesConfig` using NF4 (Normal Float 4) quantization with double quantization enabled. This reduces memory from ~14 GB to ~4 GB while preserving most of the model's quality.

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)
```

### Chat Template

Mistral uses a specific instruction format. The `apply_chat_template` method handles this automatically, including proper `[INST]` / `[/INST]` tags and BOS tokens. Using `return_dict=True` is critical — without it, the method returns a raw tensor with no `attention_mask`.

### Context Management

Every call to `chat()` passes the last `MAX_HISTORY_TURNS * 2` messages (default: 20 messages = 10 exchanges) plus the system prompt. The total input is hard-capped at 3800 tokens to stay safely below the model's 4096-token limit.

### Token Decoding

Only the newly generated tokens are decoded — not the full output sequence. This avoids duplicating the prompt in the response:

```python
new_tokens = output_ids[0][input_len:]
reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
```

---

## Configuration

The following variables can be adjusted in their respective cells:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `mistralai/Mistral-7B-Instruct-v0.2` | Hugging Face model ID |
| `MAX_HISTORY_TURNS` | `10` | Number of conversation exchanges to keep in context |
| `max_new_tokens` | `512` | Maximum tokens the model generates per reply |
| `temperature` | `0.2` | Lower = more focused, higher = more creative |
| `top_p` | `0.9` | Nucleus sampling threshold |
| `repetition_penalty` | `1.15` | Reduces repetitive outputs |
| `max_length` | `3800` | Hard token cap on the input prompt |

---

## Guardrail System

The guardrail filter runs after every generation. If the model's response contains any phrase from the `RISKY_PHRASES` list, a verification disclaimer is appended:

```
Note: Please verify the above with reliable sources.
```

**Monitored phrases:**

- `studies prove`
- `100% certain`
- `guaranteed`
- `always true`
- `scientifically proven`

To extend the list, add entries to `RISKY_PHRASES` in Cell 6.

The system prompt also acts as a pre-generation guardrail, instructing the model to acknowledge uncertainty, avoid fabricating sources or URLs, and ask for clarification when needed.

---

## Known Limitations

- **Speed** — On a free T4, generation takes roughly 5–20 seconds per response depending on output length.
- **Context window** — Mistral 7B Instruct v0.2 has a 4096-token limit. Very long conversations will have older turns trimmed automatically.
- **Quantization quality** — 4-bit quantization slightly reduces output quality compared to full-precision inference. For higher quality, use a paid A100 runtime and remove `bnb_config`.
- **Single-user** — Designed for single-user interactive use. Not a multi-user server.
- **No streaming** — Responses are returned all at once after generation completes. Streaming is possible with `TextStreamer` from `transformers` but is not implemented here.

---

## Troubleshooting

**`HF_TOKEN not found` error**  
Make sure you added the token under the exact name `HF_TOKEN` in the Colab Secrets panel (lock icon), not as a regular variable.

**Model access denied / 403 error**  
Accept the Mistral license on Hugging Face before downloading. Visit [huggingface.co/mistralai/Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) and click **Agree**.

**Layers showing `cpu` or `disk` in the device map**  
`bitsandbytes` may not have installed correctly, or the runtime does not have a GPU. Restart the runtime, confirm T4 is selected, and re-run from Cell 1.

**`ImportError: bitsandbytes` or CUDA errors**  
Restart the runtime after Cell 1's `pip install` completes before running any other cell.

**Out of memory (CUDA OOM)**  
Reduce `max_new_tokens` to `256` or lower `MAX_HISTORY_TURNS` to `5`.

**Empty or truncated responses**  
Check that `tokenizer.pad_token` was set before the model was loaded (Cell 4). If in doubt, re-run from Cell 4.

---

## License

This project is released under the [MIT License](LICENSE).

The Mistral 7B model itself is subject to the [Mistral AI Research License](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2). Review the terms before any commercial use.

---

## Acknowledgements

- [Mistral AI](https://mistral.ai) for the Mistral 7B Instruct model
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for model loading and chat template utilities
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes) for 4-bit quantization support
- [Google Colab](https://colab.research.google.com) for free GPU access
