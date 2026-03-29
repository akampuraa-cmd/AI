"""Gradio chat GUI for MicroGPT.

Launches a browser-based interface to chat with a trained model,
adjust generation parameters, and upload new training data.

Automatically detects whether the loaded model is instruction-tuned
and formats prompts accordingly.

Usage:
    python app.py
"""

import logging
import os
import shutil
from typing import Dict, List, Optional, Tuple

import torch

from config import Config, ModelConfig
from generate import generate
from model import MicroGPT
from tokenizer import BPETokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
MODEL: Optional[MicroGPT] = None
TOKENIZER: Optional[BPETokenizer] = None
DEVICE: torch.device = torch.device("cpu")
CONFIG: Config = Config.small()
IS_INSTRUCT: bool = False
INSTRUCT_TOKENS: Dict[str, str] = {
    "user_token": "<|user|>",
    "assistant_token": "<|assistant|>",
    "end_turn_token": "<|end|>",
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model() -> Tuple[bool, str]:
    """Attempt to load the latest trained model and tokenizer.

    Prefers instruction-tuned model if available, falls back to base model.
    """
    global MODEL, TOKENIZER, DEVICE, CONFIG, IS_INSTRUCT, INSTRUCT_TOKENS

    DEVICE = get_device()
    logger.info("Device: %s", DEVICE)

    # Load tokenizer
    tok_path = CONFIG.paths.tokenizer_path
    if not os.path.exists(tok_path):
        return False, (
            "No tokenizer found. Please run:\n"
            "  1. Place .txt files in ./data/\n"
            "  2. python ingest.py --source ./data/\n"
            "  3. python train.py --size small\n"
            "Then restart this app."
        )

    TOKENIZER = BPETokenizer()
    TOKENIZER.load(tok_path)

    # Find model checkpoint (prefer instruct > best > final)
    model_path = None
    for candidate in [
        CONFIG.paths.instruct_model_path,
        CONFIG.paths.best_model_path,
        CONFIG.paths.final_model_path,
    ]:
        if os.path.exists(candidate):
            model_path = candidate
            break

    if model_path is None:
        return False, (
            "Tokenizer loaded but no trained model found.\n"
            "Please run: python train.py --size small\n"
            "Then restart this app."
        )

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model_cfg_dict = checkpoint["model_config"]

    # Handle older checkpoints that don't have RoPE fields
    if "use_rope" not in model_cfg_dict:
        model_cfg_dict["use_rope"] = False
        model_cfg_dict["rope_theta"] = 10000.0

    model_cfg = ModelConfig(**model_cfg_dict)
    CONFIG.model = model_cfg

    MODEL = MicroGPT(model_cfg).to(DEVICE)
    MODEL.load_state_dict(checkpoint["model_state_dict"])
    MODEL.eval()

    # Check if instruction-tuned
    IS_INSTRUCT = checkpoint.get("is_instruct", False)
    if IS_INSTRUCT and "instruct_config" in checkpoint:
        INSTRUCT_TOKENS = checkpoint["instruct_config"]

    param_count = MODEL.count_parameters(verbose=False)
    model_type = "Instruction-Tuned" if IS_INSTRUCT else "Base (text continuation)"
    rope_status = "RoPE" if model_cfg.use_rope else "Learned"
    info = (
        f"Model loaded successfully!\n"
        f"  Type: {model_type}\n"
        f"  Parameters: {param_count}\n"
        f"  Vocab size: {TOKENIZER.vocab_size}\n"
        f"  Context length: {model_cfg.context_length}\n"
        f"  Position encoding: {rope_status}\n"
        f"  Device: {DEVICE}\n"
        f"  Checkpoint: {model_path}\n"
        f"  Training loss: {checkpoint.get('train_loss', 'N/A')}\n"
        f"  Val loss: {checkpoint.get('val_loss', 'N/A')}"
    )
    logger.info(info)
    return True, info


def _build_instruct_prompt(
    message: str,
    history: List[List[str]],
) -> str:
    """Build a chat-template prompt for instruction-tuned models."""
    ut = INSTRUCT_TOKENS["user_token"]
    at = INSTRUCT_TOKENS["assistant_token"]
    et = INSTRUCT_TOKENS["end_turn_token"]

    parts = []
    # Include recent history for context
    for user_msg, bot_msg in history[-3:]:
        parts.append(f"{ut} {user_msg} {et}\n{at} {bot_msg} {et}\n")
    # Current turn
    parts.append(f"{ut} {message} {et}\n{at} ")
    return "".join(parts)


def _build_base_prompt(
    message: str,
    history: List[List[str]],
) -> str:
    """Build a simple continuation prompt for base models."""
    context_parts = []
    for user_msg, bot_msg in history[-3:]:
        context_parts.append(user_msg)
        if bot_msg:
            context_parts.append(bot_msg)
    context_parts.append(message)
    return " ".join(context_parts)


def chat_respond(
    message: str,
    history: List[List[str]],
    temperature: float,
    top_k: int,
    top_p: float,
    max_tokens: int,
    rep_penalty: float,
) -> str:
    """Generate a response to the user message."""
    if MODEL is None or TOKENIZER is None:
        return (
            "No model is loaded. Please ingest data and train first.\n\n"
            "Steps:\n"
            "1. Place .txt files in ./data/\n"
            "2. Run: python ingest.py --source ./data/\n"
            "3. Run: python train.py --size small\n"
            "4. (Optional) Run: python instruction_tune.py --data ./data/instructions.json\n"
            "5. Restart this app."
        )

    # Build prompt based on model type
    if IS_INSTRUCT:
        prompt = _build_instruct_prompt(message, history)
    else:
        prompt = _build_base_prompt(message, history)

    try:
        response = generate(
            model=MODEL,
            tokenizer=TOKENIZER,
            prompt=prompt,
            max_new_tokens=int(max_tokens),
            temperature=temperature,
            top_k=int(top_k),
            top_p=top_p,
            repetition_penalty=rep_penalty,
            device=DEVICE,
        )

        # For instruct models, clean up the response
        if IS_INSTRUCT:
            et = INSTRUCT_TOKENS["end_turn_token"]
            ut = INSTRUCT_TOKENS["user_token"]
            # Stop at end-of-turn or next user token
            for stop_token in [et, ut]:
                if stop_token in response:
                    response = response[: response.index(stop_token)]

        return response.strip() if response.strip() else "(empty response - try adjusting parameters)"
    except Exception as exc:
        logger.error("Generation error: %s", exc)
        return f"Error during generation: {exc}"


def upload_and_ingest(files) -> str:
    """Handle file upload: copy to data dir and re-run ingestion."""
    if not files:
        return "No files uploaded."

    CONFIG.paths.ensure_dirs()
    uploaded = []

    for file_obj in files:
        fname = os.path.basename(file_obj.name)
        dest = os.path.join(CONFIG.paths.data_dir, fname)
        shutil.copy2(file_obj.name, dest)
        uploaded.append(fname)

    # Run ingestion
    from dataset import clean_text, read_txt_files

    try:
        raw = read_txt_files(CONFIG.paths.data_dir)
        corpus = clean_text(raw)
        with open(CONFIG.paths.corpus_path, "w", encoding="utf-8") as f:
            f.write(corpus)

        tokenizer = BPETokenizer()
        tokenizer.train(corpus, vocab_size=4096)
        tokenizer.save(CONFIG.paths.tokenizer_path)

        encoded = tokenizer.encode(corpus, add_special=False)
        return (
            f"Uploaded {len(uploaded)} file(s): {', '.join(uploaded)}\n"
            f"Corpus: {len(corpus):,} chars, {len(encoded):,} tokens\n"
            f"Vocab size: {tokenizer.vocab_size}\n\n"
            f"Tokenizer retrained. Now run:\n"
            f"  python train.py --size small\n"
            f"  python instruction_tune.py --data ./data/instructions.json  (optional)\n"
            f"Then restart this app to use the new model."
        )
    except Exception as exc:
        return f"Ingestion error: {exc}"


def clear_knowledge_base() -> str:
    """Delete all trained models and tokenizer."""
    removed = []
    for path in [
        CONFIG.paths.tokenizer_path,
        CONFIG.paths.corpus_path,
        CONFIG.paths.best_model_path,
        CONFIG.paths.final_model_path,
        CONFIG.paths.instruct_model_path,
    ]:
        if os.path.exists(path):
            os.remove(path)
            removed.append(os.path.basename(path))

    # Remove epoch checkpoints
    if os.path.isdir(CONFIG.paths.model_dir):
        for f in os.listdir(CONFIG.paths.model_dir):
            if f.startswith("model_") and f.endswith(".pt"):
                os.remove(os.path.join(CONFIG.paths.model_dir, f))
                removed.append(f)

    global MODEL, TOKENIZER, IS_INSTRUCT
    MODEL = None
    TOKENIZER = None
    IS_INSTRUCT = False

    if removed:
        return f"Cleared: {', '.join(removed)}"
    return "Knowledge base was already empty."


def get_stats() -> str:
    """Return current system stats."""
    lines = []

    # Data files
    if os.path.isdir(CONFIG.paths.data_dir):
        txt_files = [
            f for f in os.listdir(CONFIG.paths.data_dir)
            if f.lower().endswith(".txt")
        ]
        json_files = [
            f for f in os.listdir(CONFIG.paths.data_dir)
            if f.lower().endswith(".json")
        ]
        lines.append(f"Training files: {len(txt_files)} .txt, {len(json_files)} .json")
    else:
        lines.append("Data files: 0 (./data/ not found)")

    # Tokenizer
    if TOKENIZER is not None:
        lines.append(f"Vocab size: {TOKENIZER.vocab_size}")
        lines.append(
            f"Tokenizer type: {'char-level' if TOKENIZER.is_char_level else 'BPE'}"
        )
    else:
        lines.append("Tokenizer: not loaded")

    # Model
    if MODEL is not None:
        lines.append(f"Model params: {MODEL.count_parameters(verbose=False)}")
        lines.append(f"Context length: {MODEL.cfg.context_length}")
        rope_status = "RoPE" if MODEL.cfg.use_rope else "Learned"
        lines.append(f"Position encoding: {rope_status}")
        model_type = "Instruction-Tuned" if IS_INSTRUCT else "Base"
        lines.append(f"Model type: {model_type}")
        lines.append(f"Device: {DEVICE}")
    else:
        lines.append("Model: not loaded")

    return "\n".join(lines)


def build_ui():
    """Build and return the Gradio app."""
    import gradio as gr

    # Try loading model on startup
    loaded, load_msg = load_model()

    with gr.Blocks(
        title="MicroGPT Chat",
        theme=gr.themes.Soft(),
    ) as app:
        gr.Markdown("# MicroGPT Chat")
        gr.Markdown(
            "A GPT-style language model built from scratch. "
            "Train it on your .txt files and chat with it."
        )

        with gr.Tabs():
            # ---- Chat Tab ----
            with gr.Tab("Chat"):
                if not loaded:
                    gr.Markdown(
                        f"**Model not loaded.**\n\n{load_msg}"
                    )
                else:
                    mode = "instruction-following" if IS_INSTRUCT else "text continuation"
                    gr.Markdown(f"*Model loaded in **{mode}** mode.*")

                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            height=450,
                            label="Conversation",
                            type="messages",
                        )
                        msg_input = gr.Textbox(
                            placeholder="Type your message...",
                            label="Message",
                            lines=2,
                        )
                        with gr.Row():
                            send_btn = gr.Button("Send", variant="primary")
                            clear_btn = gr.Button("Clear Chat")

                    with gr.Column(scale=1):
                        gr.Markdown("#### Generation Settings")
                        temperature = gr.Slider(
                            0.1, 2.0, value=0.8, step=0.1, label="Temperature"
                        )
                        top_k = gr.Slider(
                            1, 100, value=40, step=1, label="Top-K"
                        )
                        top_p = gr.Slider(
                            0.1, 1.0, value=0.9, step=0.05, label="Top-P"
                        )
                        max_tokens = gr.Slider(
                            50, 500, value=200, step=10, label="Max Tokens"
                        )
                        rep_penalty = gr.Slider(
                            1.0, 2.0, value=1.1, step=0.05,
                            label="Repetition Penalty",
                        )
                        stats_box = gr.Textbox(
                            value=get_stats(),
                            label="System Info",
                            interactive=False,
                            lines=8,
                        )
                        refresh_btn = gr.Button("Refresh Stats")

                # Chat logic using the messages format
                def respond(message, chat_history, temp, tk, tp, mt, rp):
                    if not message.strip():
                        return "", chat_history
                    # Convert messages format to legacy format for generate
                    legacy_history = []
                    i = 0
                    while i < len(chat_history):
                        if i + 1 < len(chat_history):
                            user_msg = chat_history[i].get("content", "")
                            bot_msg = chat_history[i + 1].get("content", "")
                            legacy_history.append([user_msg, bot_msg])
                            i += 2
                        else:
                            i += 1

                    bot_response = chat_respond(
                        message, legacy_history, temp, tk, tp, mt, rp
                    )
                    chat_history.append({"role": "user", "content": message})
                    chat_history.append({"role": "assistant", "content": bot_response})
                    return "", chat_history

                send_btn.click(
                    respond,
                    [msg_input, chatbot, temperature, top_k, top_p,
                     max_tokens, rep_penalty],
                    [msg_input, chatbot],
                )
                msg_input.submit(
                    respond,
                    [msg_input, chatbot, temperature, top_k, top_p,
                     max_tokens, rep_penalty],
                    [msg_input, chatbot],
                )
                clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg_input])
                refresh_btn.click(get_stats, outputs=[stats_box])

            # ---- Data Management Tab ----
            with gr.Tab("Data & Training"):
                gr.Markdown("#### Upload Training Data")
                gr.Markdown(
                    "Upload .txt files to add to the training corpus. "
                    "After uploading, you'll need to retrain the model."
                )
                file_upload = gr.File(
                    label="Upload .txt files",
                    file_count="multiple",
                    file_types=[".txt"],
                )
                upload_btn = gr.Button("Upload & Ingest", variant="primary")
                upload_output = gr.Textbox(
                    label="Ingestion Output", lines=8, interactive=False
                )
                upload_btn.click(
                    upload_and_ingest, [file_upload], [upload_output]
                )

                gr.Markdown("---")
                gr.Markdown("#### Instruction Tuning")
                gr.Markdown(
                    "To enable Q&A-style responses, create a JSON file with "
                    "instruction/response pairs and run:\n\n"
                    "```\npython instruction_tune.py --data ./data/instructions.json\n```\n\n"
                    "See `data/instructions_example.json` for the expected format."
                )

                gr.Markdown("---")
                gr.Markdown("#### Clear Knowledge Base")
                gr.Markdown(
                    "Remove all trained models and tokenizer data."
                )
                clear_kb_btn = gr.Button(
                    "Clear Knowledge Base", variant="stop"
                )
                clear_output = gr.Textbox(
                    label="Result", lines=2, interactive=False
                )
                clear_kb_btn.click(
                    clear_knowledge_base, outputs=[clear_output]
                )

    return app


def main() -> None:
    app = build_ui()
    app.launch(
        server_name=CONFIG.host,
        server_port=CONFIG.port,
        share=False,
    )


if __name__ == "__main__":
    main()
