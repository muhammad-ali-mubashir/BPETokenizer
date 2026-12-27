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
from bilingual.demo.theme import FOOTER, HEADER, PLACEHOLDER, THEME, css
from bilingual.evaluation.generate import STOP_TOKENS

LOCAL_MODEL = RUNS / "sft-cpt70" / "merged"
# Use the checkpoint trained here if there is one, else the published copy.
DEFAULT_MODEL = str(LOCAL_MODEL) if LOCAL_MODEL.exists() else "bowserrx/qwen2.5-0.5b-urdu-english"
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


def text_of(content):
    """Gradio passes past turns as a list of typed parts; the chat template needs plain text."""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content)


def as_messages(message, history):
    turns = [{"role": turn["role"], "content": text_of(turn["content"])} for turn in history]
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

    return build_ui(respond)


def build_ui(respond):
    with gr.Blocks(title="Urdu–English Chat", fill_width=False) as app:
        gr.HTML(HEADER)
        textbox = gr.Textbox(
            placeholder="یہاں لکھیں  ·  Write here in Urdu or English", show_label=False, submit_btn=True, render=False
        )
        gr.ChatInterface(
            respond,
            chatbot=gr.Chatbot(
                elem_id="chat", show_label=False, height=520, placeholder=PLACEHOLDER,
            ),
            textbox=textbox,
            additional_inputs=[
                gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="Temperature (0 gives the same answer every time)", render=False),
                gr.Slider(32, 512, value=256, step=32, label="Longest reply, in tokens", render=False),
            ],
            additional_inputs_accordion=gr.Accordion("Reply settings", open=False, render=False),
        )
        with gr.Row(elem_id="examples", equal_height=True):
            for example in EXAMPLES:
                gr.Button(example, min_width=300).click(lambda text=example: text, outputs=textbox)
        gr.HTML(FOOTER)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    app = build_app(*load(args.model))
    app.launch(server_port=args.port, share=args.share, theme=THEME, css=css())


if __name__ == "__main__":
    main()
