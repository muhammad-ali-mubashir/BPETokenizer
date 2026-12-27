"""Look of the Gradio demo: a palette taken from Multani blue pottery, bundled fonts and right-to-left support."""

import base64
from pathlib import Path

import gradio as gr

FONTS = Path(__file__).parent / "fonts"
ARABIC = "U+0600-06FF, U+0750-077F, U+08A0-08FF, U+FB50-FDFF, U+FE70-FEFF, U+200C-200F"


def font(family, file, weight, extra=""):
    data = base64.b64encode((FONTS / file).read_bytes()).decode()
    return (f"@font-face{{font-family:'{family}';font-weight:{weight};font-display:swap;{extra}"
            f"src:url(data:font/woff2;base64,{data}) format('woff2')}}")


def tile():
    """One repeat of the glazed tile border: an eight-point star between turquoise diamonds."""
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' width='56' height='28'>"
           "<rect width='56' height='28' fill='#173a85'/>"
           "<g fill='#f7fafc'><rect x='6' y='6' width='16' height='16'/>"
           "<rect x='6' y='6' width='16' height='16' transform='rotate(45 14 14)'/></g>"
           "<circle cx='14' cy='14' r='4.5' fill='#173a85'/>"
           "<path d='M42 4 52 14 42 24 32 14Z' fill='#19a3a0'/><circle cx='42' cy='14' r='3' fill='#f7fafc'/></svg>")
    return "url(data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode() + ")"


THEME = gr.themes.Base(primary_hue="blue", neutral_hue="slate").set(
    body_background_fill="#eaf1f6", body_background_fill_dark="#eaf1f6",
    body_text_color="#14203f", body_text_color_dark="#14203f",
    block_background_fill="#ffffff", block_background_fill_dark="#ffffff",
    background_fill_primary="#ffffff", background_fill_primary_dark="#ffffff",
    background_fill_secondary="#f4f8fb", background_fill_secondary_dark="#f4f8fb",
    border_color_primary="#cfdde8", border_color_primary_dark="#cfdde8",
    input_background_fill="#ffffff", input_background_fill_dark="#ffffff",
    block_label_text_color="#33456b", block_label_text_color_dark="#33456b",
    block_title_text_color="#33456b", block_title_text_color_dark="#33456b",
    body_text_color_subdued="#566789", body_text_color_subdued_dark="#566789",
    button_primary_background_fill="#1d4ea8", button_primary_background_fill_dark="#1d4ea8",
    button_primary_background_fill_hover="#173a85", button_primary_background_fill_hover_dark="#173a85",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#ffffff",
    button_secondary_text_color="#14203f", button_secondary_text_color_dark="#14203f",
    color_accent="#19a3a0", color_accent_soft="#dff3f2", color_accent_soft_dark="#dff3f2",
    block_radius="10px",
)


def css():
    faces = "".join([
        font("Nastaliq", "noto-nastaliq-urdu-arabic-400-normal.woff2", 400, f"unicode-range:{ARABIC};"),
        font("Nastaliq", "noto-nastaliq-urdu-arabic-700-normal.woff2", 700, f"unicode-range:{ARABIC};"),
        font("Figtree", "figtree-latin-400-normal.woff2", 400),
        font("Figtree", "figtree-latin-600-normal.woff2", 600),
        font("Fraunces", "fraunces-latin-600-normal.woff2", 600),
    ])
    return faces + f"""
.gradio-container {{max-width: 940px !important; margin: 0 auto !important; font-family: Figtree, Nastaliq, sans-serif !important}}
.gradio-container *:not(code):not(pre) {{font-family: Figtree, Nastaliq, sans-serif}}
#masthead {{background: #14285c; color: #fff; border-radius: 14px; overflow: hidden}}
#masthead .row {{display: flex; justify-content: space-between; align-items: center; gap: 24px; padding: 22px 30px}}
#masthead h1 {{font-family: Fraunces, serif !important; font-size: 38px; line-height: 1.1; margin: 0; color: #fff}}
#masthead p {{margin: 8px 0 0; max-width: 46ch; color: #c9d8f5; font-size: 15px; line-height: 1.5}}
#masthead .urdu {{font-family: Nastaliq, serif !important; font-size: 68px; font-weight: 700; line-height: 1.9; color: #7fe0db; direction: rtl}}
#masthead .tiles {{height: 28px; background: {tile()} repeat-x center}}
#chat {{border: 1px solid #cfdde8; box-shadow: 0 14px 34px -26px #14285c}}
#chat .placeholder-content h2 {{font-family: Nastaliq, serif !important; font-size: 34px; line-height: 2.2; color: #173a85; margin: 0; text-align: center}}
#chat .placeholder-content p {{color: #566789; text-align: center}}
#chat .message p, #chat .message li, textarea {{unicode-bidi: plaintext; text-align: start}}
#chat .message p, #chat .message li {{font-size: 17px; line-height: 2}}
#chat .message-row .message .message {{background: transparent !important; border: 0 !important; box-shadow: none !important}}
#chat .user-row .user.message {{background: #1d4ea8 !important; border: 0 !important; border-radius: 16px 16px 4px 16px !important}}
#chat .user-row .message * {{color: #fff !important}}
#chat .bot-row .bot.message {{background: #fff !important; border: 1px solid #cfdde8 !important; border-inline-start: 5px solid #19a3a0 !important; border-radius: 16px 16px 16px 4px !important}}
#examples {{gap: 10px}}
#examples button {{background: #fff; border: 1px solid #cfdde8; border-radius: 10px; font-weight: 400; font-size: 15px; line-height: 2.2; unicode-bidi: plaintext; white-space: normal; transition: border-color .15s}}
#examples button:hover, #examples button:focus-visible {{border-color: #19a3a0; box-shadow: 0 0 0 1px #19a3a0}}
textarea {{font-size: 17px !important; line-height: 2.1 !important}}
#team {{text-align: center; color: #566789; font-size: 13.5px; line-height: 1.8; padding: 6px 0 14px}}
#team b {{color: #14203f; font-weight: 600}}
footer {{display: none !important}}
@media (max-width: 640px) {{ #masthead .urdu {{display: none}} #masthead h1 {{font-size: 29px}} #masthead .row {{padding: 18px}} }}
"""


HEADER = """<div id="masthead"><div class="tiles"></div><div class="row">
<div><h1>Urdu–English Chat</h1><p>A compact bilingual assistant: Qwen2.5-0.5B, continually pre-trained on Urdu and then
tuned to follow instructions. It is small, so check any fact it gives you.</p></div>
<div class="urdu" lang="ur">اردو</div></div><div class="tiles"></div></div>"""

FOOTER = """<div id="team">CS 417 Large Language Models, NUST SEECS<br>
<b>M. Ali Mubashir</b> (461155) &nbsp; <b>Rohail Najmi</b> (481893) &nbsp; <b>Hasaan Hameed</b> (454987)</div>"""

PLACEHOLDER = "## آپ کیا پوچھنا چاہیں گے؟\n\nAsk in Urdu or English, ask for a translation, or pick an example."
