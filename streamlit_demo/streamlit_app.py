"""Streamlit version of the Urdu-English chat demo, made to run on a free CPU host.

    streamlit run streamlit_demo/streamlit_app.py
"""

import base64
import html
import sys
from pathlib import Path
from threading import Lock, Thread

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bilingual.config import SYSTEM_PROMPT  # noqa: E402

MODEL = "bowserrx/qwen2.5-0.5b-urdu-english"
STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]
EXAMPLES = [
    "پاکستان کے شمالی علاقوں کی سیر کے لیے تین مشورے دیں۔",
    "Translate into Urdu: Education is the key to a better future.",
    "Explain in two sentences what photosynthesis is.",
]


@st.cache_resource(show_spinner="Loading the model (the first visit takes a minute or two)")
def load():
    # bfloat16 halves the memory needed, which matters on a free host.
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
    return model, AutoTokenizer.from_pretrained(MODEL), Lock()


def stream(messages, max_new_tokens):
    model, tokenizer, lock = load()
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300)
    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.1,
        eos_token_id=tokenizer.convert_tokens_to_ids(STOP_TOKENS),
        pad_token_id=tokenizer.pad_token_id,
    )

    def generate():
        with lock:  # one reply at a time keeps memory flat
            model.generate(**kwargs)

    Thread(target=generate, daemon=True).start()
    yield from streamer


def font(family, file, weight):
    data = base64.b64encode((ROOT / "bilingual" / "demo" / "fonts" / file).read_bytes()).decode()
    urdu = "unicode-range:U+0600-06FF,U+0750-077F,U+FB50-FDFF,U+FE70-FEFF;" if "arabic" in file else ""
    return (
        f"@font-face{{font-family:'{family}';font-weight:{weight};{urdu}"
        f"src:url(data:font/woff2;base64,{data}) format('woff2')}}"
    )


def style():
    fonts = (
        font("Chat", "figtree-latin-400-normal.woff2", 400)
        + font("Chat", "noto-nastaliq-urdu-arabic-400-normal.woff2", 400)
        + font("Title", "fraunces-latin-600-normal.woff2", 600)
    )
    st.markdown(
        f"""<style>{fonts}
        [data-testid="stChatMessage"] p, textarea, .stButton button p {{font-family:'Chat',sans-serif;
            unicode-bidi:plaintext; text-align:start; line-height:2; padding-inline:4px}}
        [data-testid="stChatMessage"] {{background:#eaf1f6; border-radius:14px}}
        .hero {{background:#14285c; border-radius:18px; padding:26px 30px; color:#fff; border-bottom:8px double #19a3a0}}
        .hero h1 {{font-family:'Title',serif; color:#fff; margin:0; padding:0; font-size:2.1rem}}
        .hero p {{color:#c7d6f2; margin:.4rem 0 0}}
        .team {{color:#5b6b8c; font-size:.85rem; text-align:center; margin-top:2rem}}
        </style>""",
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Urdu-English Chat", page_icon="💬")
    style()
    st.markdown(
        '<div class="hero"><h1>Urdu–English Chat</h1><p>'
        + html.escape(
            "A compact bilingual assistant: Qwen2.5-0.5B, continually pre-trained on Urdu and then tuned "
            "to follow instructions. It is small, so check any fact it gives you."
        )
        + "</p></div>",
        unsafe_allow_html=True,
    )
    history = st.session_state.setdefault("history", [])
    with st.sidebar:
        length = st.slider("Longest reply, in tokens", 32, 384, 160, 32)
        if st.button("Clear chat"):
            history.clear()

    picked = None
    if not history:
        st.caption("Write in Urdu or English, or start with one of these. Replies take a little while on the free server.")
        for example in EXAMPLES:
            if st.button(example, width="stretch"):
                picked = example

    for turn in history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    prompt = st.chat_input("یہاں لکھیں  ·  Write here in Urdu or English") or picked
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        # Only the last two exchanges are sent, to keep replies fast on a CPU.
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history[-4:], {"role": "user", "content": prompt}]
        with st.chat_message("assistant"):
            reply = st.write_stream(stream(messages, length))
        history += [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
        if picked:
            st.rerun()

    st.markdown(
        '<div class="team">M. Ali Mubashir (461155) · Rohail Najmi (481893) · Hasaan Hameed (454987)</div>',
        unsafe_allow_html=True,
    )


main()
