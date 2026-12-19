"""Stage 4 deliverable: Gradio bilingual (Urdu–English) chat demo.

    python -m bilingual.demo.app --model runs/sft-cpt70/merged          # local checkpoint
    python -m bilingual.demo.app --model <user>/qwen2.5-0.5b-urdu-chat  # from the Hub
    python -m bilingual.demo.app --share                                # public gradio.live link
"""

import argparse
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from bilingual.config import RUNS, SYSTEM_PROMPT
from bilingual.evaluation.generate import STOP_TOKENS

DEFAULT_MODEL = str(RUNS / "sft-cpt70" / "merged")
EXAMPLES = [
    "پاکستان کے شمالی علاقوں کی سیر کے لیے تین مشورے دیں۔",
    "Translate into Urdu: Education is the key to a better future.",
    "درج ذیل جملے کا انگریزی میں ترجمہ کریں: آج بہت گرمی ہے۔",
    "Explain in two sentences what photosynthesis is.",
]


def load(name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    return model, AutoTokenizer.from_pretrained(name)


def as_messages(message, history):
    turns = [{"role": turn["role"], "content": turn["content"]} for turn in history]
    return [{"role": "system", "content": SYSTEM_PROMPT}, *turns, {"role": "user", "content": message}]


def build_app(model, tokenizer):
    stop_ids = tokenizer.convert_tokens_to_ids(STOP_TOKENS)

    def respond(message, history, temperature, max_new_tokens):
        text = tokenizer.apply_chat_template(as_messages(message, history), tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature > 0 else {"do_sample": False}
        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=int(max_new_tokens),
            repetition_penalty=1.1,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id,
            **sampling,
        )
        Thread(target=model.generate, kwargs=kwargs).start()
        reply = ""
        for piece in streamer:
            reply += piece
            yield reply

    return gr.ChatInterface(
        respond,
        type="messages",
        title="Urdu–English Chat (Qwen2.5-0.5B + CPT + SFT)",
        description="A 0.5B bilingual assistant. Ask in Urdu or English; it replies in the same language unless you ask for a translation.",
        examples=[[example, 0.0, 256] for example in EXAMPLES],
        additional_inputs=[
            gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="Temperature (0 = greedy)"),
            gr.Slider(32, 512, value=256, step=32, label="Max new tokens"),
        ],
        rtl=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    build_app(*load(args.model)).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
