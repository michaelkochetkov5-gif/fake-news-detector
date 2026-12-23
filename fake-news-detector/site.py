import streamlit as st
import os
import re
import json
import hashlib
from pymorphy3 import MorphAnalyzer
from main_code import FactChecker
from nli_checker import (
    NLIChecker,
    combine,
    verify_claims,
    FACT_SKIP_CONFIDENCE,
    LOGIC_VERSION,
    SOURCE_MESSAGES,
)
from datetime import datetime
import random

# ===== ФАКТЧЕКЕР =====
@st.cache_resource
def load_fact_checker():
    return FactChecker()

fact_checker = load_fact_checker()

# ===== КЭШ ПРОВЕРОК =====
CACHE_FILE = "cache.json"

def load_cache():
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}

    return data if isinstance(data, dict) else {}

CACHE_MAX_ENTRIES = 300


def save_cache(cache):
    # Кэш растёт с каждой уникальной проверкой: храним только последние
    # CACHE_MAX_ENTRIES записей (dict сохраняет порядок вставки).
    if len(cache) > CACHE_MAX_ENTRIES:
        for key in list(cache.keys())[: len(cache) - CACHE_MAX_ENTRIES]:
            cache.pop(key, None)

    tmp_file = CACHE_FILE + ".tmp"

    try:
        with open(tmp_file, "w", encoding="utf-8") as file:
            json.dump(cache, file, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp_file, CACHE_FILE)
    except OSError:
        # Диск или права недоступны — работаем без кэша, но не падаем.
        pass


def get_cache_key(text):
    return hashlib.md5(
        (LOGIC_VERSION + "|" + text).encode("utf-8")
    ).hexdigest()


def md_safe(text):
    """Экранирует то, что Streamlit принял бы за разметку.

    Главная проблема — «$»: Streamlit рисует «$…$» как формулу KaTeX,
    и цитата вида «…$332 million… в 2020 году $400 million» превращается
    в математический блок. Обратный слэш перед «$» отключает формулу.
    """
    if text is None:
        return ""

    return re.sub(r"(?<!\\)\$", r"\\$", str(text))


# ===== FLUD: NLI + NUMERIC CHECKER =====
@st.cache_resource
def load_flud_checker():
    return NLIChecker()

flud_checker = load_flud_checker()

morph = MorphAnalyzer()

# ===== ФУНКЦИИ =====
def clean_text(text):
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^\w\s.,!?;:()\-\"]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

def lemmatize_text(text):
    words = text.split()
    lemmas = []

    for word in words:
        if word.isalpha() and len(word) > 1:
            try:
                lemmas.append(
                    morph.parse(word)[0].normal_form
                )
            except Exception:
                lemmas.append(word)

    return " ".join(lemmas)

# ===== ПРИМЕРЫ ДЛЯ БОКОВОЙ ПАНЕЛИ =====
# Сгруппированы по типу утверждения — так видно, что проверяются не только
# «факты вообще», но и числа с географией отдельно.
# Вердикт рядом не подписан намеренно: иначе ответ читается раньше проверки.
EXAMPLE_GROUPS = [
    (
        "Числа",
        [
            ("1,3 млн жителей Казани",
             "В 2024 году население Казани превысило 1,3 миллиона человек"),
            ("Глубина Байкала 1642 м",
             "Максимальная глубина Байкала составляет 1642 метра"),
        ],
    ),
    (
        "География",
        [
            ("Эйфелева башня в Берлине",
             "Эйфелева башня находится в Берлине"),
            ("Волга впадает в Каспий",
             "Волга впадает в Каспийское море"),
        ],
    ),
    (
        "Утверждения",
        [
            ("Вода кипит при 100 °C",
             "Вода кипит при 100 градусах Цельсия на уровне моря"),
            ("Minecraft закроют",
             "Minecraft закроют навсегда в 2025 году"),
        ],
    ),
]

ALL_EXAMPLES = [text for _, items in EXAMPLE_GROUPS for _, text in items]


def pick_example(text):
    """Кладёт пример в очередь проверки и в поле ввода.
    Вызывается из on_click, т.е. до перерисовки — именно так
    Streamlit разрешает менять значение виджета."""
    st.session_state["example"] = text
    st.session_state["user_text"] = text


# ===== SESSION STATE =====
if "history" not in st.session_state:
    st.session_state.history = []

if "stats" not in st.session_state:
    st.session_state.stats = {
        "total": 0,
        "fake_fact": 0,
        "truth_fact": 0,
    }

# ===== СТРАНИЦА =====
st.set_page_config(
    page_title="🔍 Детектор Фейков",
    page_icon="🕵️",
    layout="wide",
)

st.title("🔍 Детектор фейковых новостей")
st.caption(
    "Введите новость, факт или утверждение — система сверит его "
    "с источниками и разберёт по утверждениям."
)

# ===== БОКОВАЯ ПАНЕЛЬ =====
with st.sidebar:
    st.header("Статистика")
    stats = st.session_state.stats

    st.metric(
        "Всего проверок",
        stats["total"],
    )
    st.metric(
        "Фейков (факты)",
        stats["fake_fact"],
    )
    st.metric(
        "Правд (факты)",
        stats["truth_fact"],
    )

    st.header("История")

    if st.session_state.history:
        for i, item in enumerate(
            reversed(
                st.session_state.history[-10:]
            ),
            1,
        ):
            verdict_icon = {
                "ФЕЙК": "❌",
                "ПРАВДА": "✅",
            }.get(item["fact_verdict"], "⚠️")

            short_text = (
                item["text"][:30] + "..."
                if len(item["text"]) > 30
                else item["text"]
            )

            if st.button(
                f"{verdict_icon} {short_text}",
                key=(
                    f"history_{i}_"
                    f"{hashlib.md5(item['text'].encode('utf-8')).hexdigest()[:8]}"
                ),
            ):
                st.session_state[
                    "load_history"
                ] = item
    else:
        st.write("Пока нет проверок")

    st.header("Примеры")
    st.caption("Нажмите — проверка запустится сразу")

    for group_name, group_items in EXAMPLE_GROUPS:
        st.markdown(f"**{group_name}**")
        for label, full_text in group_items:
            st.button(
                label,
                key=f"ex_{label}",
                on_click=pick_example,
                args=(full_text,),
                use_container_width=True,
            )

    st.button(
        "🎲  Случайный пример",
        key="ex_random",
        on_click=pick_example,
        args=(random.choice(ALL_EXAMPLES),),
        use_container_width=True,
    )

# ===== ОСНОВНОЙ ИНТЕРФЕЙС =====
st.subheader("Проверка")

user_input = st.text_area(
    "Текст",
    key="user_text",
    height=200,
    placeholder=(
        "Введите текст новости, факта "
        "или утверждения..."
    ),
)

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    check_button = st.button(
        "🔍 Проверить",
        type="primary",
        use_container_width=True,
    )

with col2:
    clear_button = st.button(
        "🗑️ Очистить",
        use_container_width=True,
    )

with col3:
    examples_button = st.button(
        "📚 Примеры",
        use_container_width=True,
    )

if clear_button:
    for key in [
        "example",
        "user_text",
        "fact_result",
        "original_fact_result",
        "flud_result",
        "lemmatized",
    ]:
        if key in st.session_state:
            del st.session_state[key]

    st.rerun()

if examples_button:
    st.session_state["example"] = "Земля круглая"

if st.session_state.get("load_history"):
    item = st.session_state["load_history"]

    st.session_state[
        "fact_result"
    ] = item["fact_result"]
    st.session_state[
        "original_fact_result"
    ] = item.get("original_fact_result")
    st.session_state[
        "flud_result"
    ] = item.get("flud_result")
    st.session_state[
        "lemmatized"
    ] = item["lemmatized"]
    st.session_state[
        "load_history"
    ] = None

    st.rerun()

pending_example = st.session_state.pop("example", None)

if check_button or pending_example:
    text_to_check = pending_example or user_input

    if text_to_check.strip() == "":
        st.warning(
            "⚠️ Пожалуйста, введите текст!"
        )
    else:
        cache = load_cache()
        cache_key = get_cache_key(
            text_to_check
        )

        if cache_key in cache:
            st.info(
                "ℹ️ Результат загружен из кэша"
            )

            (
                fact_result,
                original_fact_result,
                flud_result,
            ) = cache[cache_key]

            lemmatized = lemmatize_text(
                clean_text(text_to_check)
            )
        else:
            lemmatized = lemmatize_text(
                clean_text(text_to_check)
            )

            with st.spinner(
                "🌐 Проверка фактов, "
                "Wikipedia и RSS..."
            ):
                original_fact_result = (
                    fact_checker.verify(
                        text_to_check
                    )
                )

            flud_result = None

            if (
                original_fact_result.get("confidence", 0.0)
                < FACT_SKIP_CONFIDENCE
            ):
                with st.spinner(
                    "🧠 FLUD сравнивает утверждения "
                    "с источниками..."
                ):
                    flud_result = verify_claims(
                        flud_checker,
                        text_to_check,
                        original_fact_result,
                    )

            fact_result = combine(
                original_fact_result,
                flud_result,
            )

            cache[cache_key] = (
                fact_result,
                original_fact_result,
                flud_result,
            )
            save_cache(cache)

        st.session_state[
            "fact_result"
        ] = fact_result
        st.session_state[
            "original_fact_result"
        ] = original_fact_result
        st.session_state[
            "flud_result"
        ] = flud_result
        st.session_state[
            "lemmatized"
        ] = lemmatized

        st.session_state.stats[
            "total"
        ] += 1

        if fact_result["verdict"] == "ФЕЙК":
            st.session_state.stats[
                "fake_fact"
            ] += 1
        elif fact_result["verdict"] == "ПРАВДА":
            st.session_state.stats[
                "truth_fact"
            ] += 1

        st.session_state.history.append({
            "text": text_to_check,
            "fact_verdict": fact_result[
                "verdict"
            ],
            "time": datetime.now().strftime(
                "%H:%M"
            ),
            "fact_result": fact_result,
            "original_fact_result": (
                original_fact_result
            ),
            "flud_result": flud_result,
            "lemmatized": lemmatized,
        })

        if len(
            st.session_state.history
        ) > 20:
            st.session_state.history = (
                st.session_state.history[-20:]
            )

        # ===== РЕЗУЛЬТАТЫ =====
        st.markdown("---")
        st.subheader(
            "📊 Результат анализа"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Длина текста",
                f"{len(text_to_check)} симв.",
            )

        with col2:
            st.metric(
                "Слов после лемматизации",
                f"{len(lemmatized.split())}",
            )

        with col3:
            st.metric(
                "Уверенность вердикта",
                f"{fact_result['confidence']:.0%}",
            )

        st.markdown("---")

        # ===== ИТОГ =====
        st.subheader(
            "🎯 Итоговый вердикт"
        )

        verdict = fact_result["verdict"]

        if verdict == "БОЛЬШИЕ СОМНЕНИЯ":
            st.warning(
                "⚠️ **БОЛЬШИЕ СОМНЕНИЯ** "
                "(источники не позволяют надёжно "
                "подтвердить или опровергнуть "
                "утверждение)"
            )
        elif verdict == "ФЕЙК":
            st.error(
                "❌ **ФЕЙКОВАЯ НОВОСТЬ** "
                "(не соответствует фактам)"
            )
        elif verdict == "ПРАВДА":
            st.success(
                "✅ **ПРАВДИВАЯ НОВОСТЬ** "
                "(подтверждено фактами)"
            )
        else:
            st.warning(
                "⚠️ **НЕДОСТАТОЧНО ДАННЫХ "
                "ДЛЯ НАДЁЖНОГО ВЕРДИКТА**"
            )

        reason = (fact_result.get("reason") or "").strip()

        st.write(f"**Причина:** {md_safe(reason)}")

        # Пояснение источника вердикта дублировало «Причину» слово в слово
        # (decision_source="uncertain"), поэтому показываем его только если
        # текст действительно отличается.
        source_note = (
            SOURCE_MESSAGES.get(
                fact_result.get("decision_source"),
                "",
            )
            or ""
        ).strip()

        if source_note and source_note != reason:
            st.caption(f"Источник вердикта: {md_safe(source_note)}")

        # ===== FLUD =====
        if flud_result is not None:
            with st.expander(
                "🧠 Результат FLUD"
            ):
                st.write(
                    f"**Вердикт FLUD:** "
                    f"{flud_result['verdict']}"
                )
                flud_confidence = float(
                    flud_result.get("confidence") or 0.0
                )

                # 0.0 бывает, когда FLUD не получила ни одной посылки
                # (nli_unavailable / nli_no_premise): процент читался бы
                # как «модель ничего не поняла».
                st.write(
                    f"**Уверенность FLUD:** "
                    + (
                        f"{round(flud_confidence * 100, 1)}%"
                        if flud_confidence > 0
                        else "нет данных"
                    )
                )
                st.write(
                    f"**Причина FLUD:** "
                    f"{md_safe(flud_result['reason'])}"
                )

                # Служебные поля нужны только при отладке: decision_source и
                # сырой массив вероятностей пользователю ничего не объясняют.
                if os.environ.get("FND_DEBUG") == "1":
                    st.write(
                        f"**decision_source FLUD:** "
                        f"`{flud_result.get('decision_source')}`"
                    )

                    if flud_result.get(
                        "raw_response"
                    ):
                        st.code(
                            flud_result[
                                "raw_response"
                            ]
                        )

        if flud_checker.load_error:
            with st.expander(
                "🔧 Диагностика FLUD"
            ):
                st.code(
                    flud_checker.load_error
                )

        # ===== ИСТОЧНИКИ =====
        if original_fact_result.get(
            "details"
        ):
            st.markdown("---")
            st.subheader(
                "🔗 Источники информации"
            )

            unique_details = []
            seen_links = set()

            for detail in (
                original_fact_result[
                    "details"
                ]
            ):
                links = detail.get(
                    "links",
                    [],
                )

                for link in links:
                    if (
                        link
                        and link not in seen_links
                    ):
                        seen_links.add(link)

                        unique_details.append({
                            "link": link,
                            "reason": detail.get(
                                "reason",
                                "",
                            ),
                        })

            for i, item in enumerate(
                unique_details[:10],
                1,
            ):
                st.markdown(
                    f"{i}. "
                    f"[{md_safe(item['link'])}]"
                    f"(<{item['link']}>) "
                    f"*( {md_safe(item['reason'])} )*"
                )

            st.download_button(
                label="📥 Скачать список ссылок",
                data="\n".join(
                    sorted(seen_links)
                ),
                file_name="sources.txt",
                mime="text/plain",
            )

        if original_fact_result.get(
            "details"
        ):
            with st.expander(
                "🔍 Детали проверки фактов"
            ):
                for detail in (
                    original_fact_result[
                        "details"
                    ]
                ):
                    icon = (
                        "✅"
                        if detail.get("result") is True
                        else "❌"
                        if detail.get("result") is False
                        else "⚠️"
                    )

                    # Пустой fact давал «⚠️ ** **» — пустую жирную строку.
                    fact = (
                        str(detail.get("fact") or "").strip()
                        or "Без названия"
                    )

                    st.write(
                        f"{icon} "
                        f"**{md_safe(fact)}**"
                    )
                    st.write(
                        f"   *Источник:* "
                        f"{md_safe(detail.get('source') or '—')}"
                    )
                    st.write(
                        f"   *{md_safe(detail.get('reason') or '')}*"
                    )

                    links = detail.get(
                        "links",
                        [],
                    )

                    if links:
                        st.write(
                            "   **Ссылки:**"
                        )

                        for link in links:
                            st.markdown(
                                f"   - "
                                f"[{md_safe(link)}](<{link}>) "
                                f"*( "
                                f"{md_safe(detail.get('reason') or '')} )*"
                            )

                    st.divider()

        with st.expander(
            "🔧 Предобработанный текст"
        ):
            st.code(lemmatized)

        if st.button(
            "🔄 Проверить ещё один текст"
        ):
            for key in [
                "example",
                "fact_result",
                "original_fact_result",
                "flud_result",
                "lemmatized",
            ]:
                if key in st.session_state:
                    del st.session_state[key]

            st.rerun()
