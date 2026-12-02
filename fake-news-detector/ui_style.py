"""Тёмная тема «чёрное + золото» для Streamlit-приложения.

Только оформление: палитра, CSS и три вспомогательных блока (hero / метка раздела /
подпись группы в боковой панели). Логика проверки не затрагивается.

Подключение в site.py:

    from ui_style import apply_style, hero, section

    apply_style()          # сразу после st.set_page_config(...)
    hero("Фактчекинг", "Детектор фейковых новостей", "Проверка утверждений по источникам")

Отключается переменной окружения: FND_STYLE=0
"""

import os

import streamlit as st

# ===== ПАЛИТРА =====
BG = "#0A0A0B"        # фон приложения
SURFACE = "#131315"   # карточки, поля, сайдбар
SURFACE_2 = "#1A1A1D" # наведение, вторичные плашки
GOLD = "#D4AF37"      # акцент
GOLD_LIGHT = "#E8CE7A"  # подсветка текста/ховер
HAIRLINE = "rgba(212, 175, 55, 0.20)"  # золотые волосяные линии
BORDER = "#262629"    # нейтральные рамки
TEXT = "#ECEAE6"      # основной текст
MUTED = "#948F86"     # вторичный текст

# Заголовки — антиква, остальное — гротеск.
# Playfair Display поддерживает кириллицу; в цепочке есть Georgia на случай,
# если веб-шрифт не загрузится — подстановка по глифам, без «квадратов».
SERIF = "'Playfair Display', Georgia, 'Times New Roman', serif"
SANS = "'Inter Tight', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif"

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter+Tight:wght@400;500;600;700&display=swap');

/* ===== БАЗА ===== */
html, body, .stApp, .stApp * {{
    font-family: {SANS};
    color: {TEXT};
}}
.stApp {{
    background: {BG};
    overflow-x: hidden;
    --fnd-bleed: 80px;              /* = padding .block-container, замерено */
}}
@media (max-width: 768px) {{ .stApp {{ --fnd-bleed: 16px; }} }}
::selection {{ background: rgba(212, 175, 55, 0.28); color: #FFFFFF; }}

header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }}

/* ===== ТИПОГРАФИКА ===== */
h1 {{
    font-family: {SERIF};
    font-size: 2.7rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    line-height: 1.12;
    color: {TEXT};
}}
h2, h3, h4 {{
    font-family: {SANS};
    font-weight: 600;
    letter-spacing: -0.01em;
    color: {TEXT};
    line-height: 1.25;
}}
h2 {{ font-size: 1.45rem; }}
h3 {{ font-size: 1.12rem; }}
p, li, .stMarkdown {{ font-size: 1rem; line-height: 1.6; }}
strong {{ font-weight: 600; color: #FFFFFF; }}
a {{
    color: {GOLD_LIGHT};
    text-decoration: none;
    border-bottom: 1px solid {HAIRLINE};
}}
a:hover {{ border-bottom-color: {GOLD}; }}
hr {{
    border: none;
    height: 1px;
    background: linear-gradient(90deg, {HAIRLINE}, transparent);
    margin: 1.8rem 0;
}}

/* ===== HERO ===== */
.fnd-hero {{
    box-sizing: border-box;
    margin-left: calc(-1 * var(--fnd-bleed));
    margin-right: calc(-1 * var(--fnd-bleed));
    margin-bottom: 2.4rem;
    padding: 3.6rem var(--fnd-bleed) 3rem var(--fnd-bleed);
    background:
        radial-gradient(120% 140% at 12% 0%, rgba(212, 175, 55, 0.13) 0%, rgba(212, 175, 55, 0) 58%),
        #070708;
    border-bottom: 1px solid {HAIRLINE};
    color: {TEXT};
}}
.fnd-hero__kicker {{
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.26em;
    color: {GOLD};
    margin-bottom: 1.2rem;
}}
.fnd-hero__title {{
    font-family: {SERIF};
    font-size: clamp(2.1rem, 4.6vw, 3.7rem);
    font-weight: 600;
    line-height: 1.1;
    letter-spacing: -0.01em;
    color: #FFFFFF;
    margin: 0 0 1rem 0;
    max-width: 24ch;
}}
.fnd-hero__sub {{
    font-size: clamp(0.98rem, 1.3vw, 1.1rem);
    line-height: 1.6;
    color: {MUTED};
    max-width: 54ch;
    margin: 0;
}}
.fnd-hero__meta {{
    margin-top: 1.9rem;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.2em;
    color: {GOLD};
    opacity: 0.75;
}}

/* ===== МЕТКИ ===== */
.fnd-kicker {{
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.22em; color: {GOLD}; margin: 0 0 0.4rem 0;
}}
.fnd-rule-label {{
    display: flex; align-items: center; gap: 0.9rem;
    margin: 2.2rem 0 1rem 0;
}}
.fnd-rule-label span {{
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.22em; color: {GOLD}; white-space: nowrap;
}}
.fnd-rule-label::after {{
    content: ""; flex: 1; height: 1px;
    background: linear-gradient(90deg, {HAIRLINE}, transparent);
}}
/* заголовок группы примеров в боковой панели */
.fnd-sb-group {{
    font-size: 0.66rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.2em; color: {GOLD}; opacity: 0.85;
    margin: 1.3rem 0 0.45rem 0;
}}

/* ===== КНОПКИ ===== */
.stButton > button, .stDownloadButton > button {{
    width: 100%;
    border-radius: 0;
    border: 1px solid {BORDER};
    background: transparent;
    color: {TEXT};
    font-family: {SANS};
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    padding: 0.72rem 1rem;
    transition: border-color 140ms ease, background 140ms ease, color 140ms ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: {GOLD};
    background: rgba(212, 175, 55, 0.08);
    color: {GOLD_LIGHT};
}}
.stButton > button:focus:not(:active) {{
    border-color: {GOLD};
    color: {GOLD_LIGHT};
}}
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {{
    background: linear-gradient(180deg, {GOLD_LIGHT} 0%, {GOLD} 55%, #B4922C 100%);
    border: 1px solid {GOLD};
    color: #0A0A0B;
    font-weight: 700;
}}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover {{
    background: linear-gradient(180deg, #F0DA92 0%, {GOLD_LIGHT} 55%, {GOLD} 100%);
    border-color: {GOLD_LIGHT};
    color: #000000;
}}

/* ===== ПОЛЕ ВВОДА ===== */
.stTextArea textarea, .stTextInput input {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 0;
    color: {TEXT};
    font-family: {SANS};
    font-size: 1rem;
    line-height: 1.6;
    padding: 0.9rem 1rem;
    caret-color: {GOLD};
}}
.stTextArea textarea:focus, .stTextInput input:focus {{
    border-color: {GOLD};
    box-shadow: 0 0 0 1px rgba(212, 175, 55, 0.25);
}}
.stTextArea textarea::placeholder, .stTextInput input::placeholder {{
    color: #8A857C;  /* 5.06:1 на фоне карточки — проходит WCAG AA */
}}
label, .stTextArea label, .stTextInput label {{
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    color: {MUTED} !important;
}}

/* ===== МЕТРИКИ ===== */
div[data-testid="stMetric"] {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 2px solid {GOLD};
    border-radius: 0;
    padding: 0.85rem 1rem;
}}
div[data-testid="stMetricLabel"] p {{
    font-size: 0.66rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: {MUTED} !important;
}}
div[data-testid="stMetricValue"] {{
    font-family: {SERIF};
    font-size: 2.1rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    line-height: 1.1;
    color: {GOLD_LIGHT};
}}

/* ===== БОКОВАЯ ПАНЕЛЬ ===== */
section[data-testid="stSidebar"] {{
    background: #0E0E10;
    border-right: 1px solid {HAIRLINE};
}}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.6rem; }}
section[data-testid="stSidebar"] h2 {{
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.22em; color: {GOLD}; margin: 1.9rem 0 0.7rem 0;
}}
section[data-testid="stSidebar"] .stButton > button {{
    border: 1px solid #222225;
    background: transparent;
    color: #CFCAC2;
    font-size: 0.76rem;
    font-weight: 500;
    text-transform: none;
    letter-spacing: 0.01em;
    text-align: left;
    padding: 0.55rem 0.7rem;
}}
section[data-testid="stSidebar"] .stButton > button:hover {{
    background: rgba(212, 175, 55, 0.10);
    border-color: {GOLD};
    color: {GOLD_LIGHT};
}}
section[data-testid="stSidebar"] .stButton > button p {{
    font-size: 0.76rem;
    text-align: left;
}}
section[data-testid="stSidebar"] hr {{ display: none; }}

/* ===== ПЛАТЫ / ОПОВЕЩЕНИЯ ===== */
div[data-testid="stAlertContainer"], .stAlert {{
    border-radius: 0;
    border: 1px solid {BORDER};
    border-left: 3px solid {GOLD};
    background: {SURFACE};
    color: {TEXT};
}}
div[data-testid="stAlertContainer"]:has(div[data-testid="stAlertContentSuccess"]),
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{
    border-left-color: #4E9A6B;
}}
div[data-testid="stAlertContainer"]:has(div[data-testid="stAlertContentWarning"]),
div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{
    border-left-color: #C89A3C;
}}
div[data-testid="stAlertContainer"]:has(div[data-testid="stAlertContentError"]),
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{
    border-left-color: #B4523C;
}}
div[data-testid="stAlertContainer"]:has(div[data-testid="stAlertContentInfo"]),
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {{
    border-left-color: {GOLD};
}}
div[data-testid^="stAlertContent"] p {{ margin: 0; font-size: 0.95rem; }}

/* ===== РАСКРЫВАШКИ ===== */
div[data-testid="stExpander"] {{
    border: 1px solid {BORDER};
    border-radius: 0;
    background: {SURFACE};
}}
div[data-testid="stExpander"] summary {{
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.16em; color: {GOLD};
}}
div[data-testid="stExpander"] summary:hover {{ color: {GOLD_LIGHT}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 0 !important; }}

/* ===== ПОДПИСИ, КОД, ПРОЧЕЕ ===== */
div[data-testid="stCaptionContainer"] p, .stCaption {{
    color: {MUTED};
    font-size: 0.78rem;
    line-height: 1.5;
    letter-spacing: 0.01em;
}}
code, pre {{
    border-radius: 0;
    background: {SURFACE_2};
    color: {GOLD_LIGHT};
}}
.stSpinner > div > div {{ border-top-color: {GOLD} !important; }}
div[data-testid="stProgress"] div[role="progressbar"] > div {{
    background-color: {GOLD};
}}
</style>
"""


def apply_style() -> None:
    """Включает тему. Ничего не делает при FND_STYLE=0."""
    if os.environ.get("FND_STYLE", "1") != "0":
        st.markdown(_CSS, unsafe_allow_html=True)


def hero(kicker_text: str, title: str, subtitle: str = "", meta: str = "") -> None:
    """Верхний блок: золотая метка, антиква, подзаголовок."""
    parts = ['<div class="fnd-hero">']
    if kicker_text:
        parts.append(f'<div class="fnd-hero__kicker">{kicker_text}</div>')
    parts.append(f'<div class="fnd-hero__title">{title}</div>')
    if subtitle:
        parts.append(f'<p class="fnd-hero__sub">{subtitle}</p>')
    if meta:
        parts.append(f'<div class="fnd-hero__meta">{meta}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def kicker(text: str) -> None:
    """Золотая метка uppercase."""
    st.markdown(f'<div class="fnd-kicker">{text}</div>', unsafe_allow_html=True)


def section(text: str) -> None:
    """Метка раздела с затухающей золотой линией."""
    st.markdown(
        f'<div class="fnd-rule-label"><span>{text}</span></div>',
        unsafe_allow_html=True,
    )


def sidebar_group(text: str) -> None:
    """Заголовок группы примеров в боковой панели."""
    st.markdown(f'<div class="fnd-sb-group">{text}</div>', unsafe_allow_html=True)
