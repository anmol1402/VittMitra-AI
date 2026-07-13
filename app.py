"""
app.py — VittMitra AI
=====================
Streamlit Frontend — Chat Interface with Read Aloud (TTS)
----------------------------------------------------------
Text-to-Speech uses the browser's Web Speech Synthesis API injected via
streamlit.components.v1.html. A single 🔊 / ⏹ button appears under every 
assistant response. No microphone, no extra packages.

Strict separation of concerns:
  - app.py  : UI, session state, translation, TTS
  - agent.py: IBM Granite, FAISS retrieval, LangChain RAG
"""

import logging
import streamlit as st
import streamlit.components.v1 as components
from deep_translator import GoogleTranslator
from langdetect import detect as detect_language, LangDetectException

from config import SUPPORTED_LANGUAGES, DEFAULT_LANGUAGE
from agent import get_agent_response, is_vector_store_ready

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="VittMitra AI – Financial Literacy Guide",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://cybercrime.gov.in",
        "Report a bug": None,
        "About": (
            "**VittMitra AI** — Your multilingual digital financial literacy guide. "
            "Powered by IBM Granite on watsonx.ai. "
            "Never share OTPs, PINs, or passwords with anyone."
        ),
    },
)


# ─────────────────────────────────────────────────────────────────────────────
# BCP-47 locale map  (ISO-639-1 → browser locale for SpeechSynthesis)
# ─────────────────────────────────────────────────────────────────────────────

SPEECH_LOCALE: dict[str, str] = {
    "en": "en-IN", "hi": "hi-IN", "ta": "ta-IN", "te": "te-IN",
    "bn": "bn-IN", "mr": "mr-IN", "kn": "kn-IN", "gu": "gu-IN",
    "ml": "ml-IN", "or": "or-IN",
}


# ─────────────────────────────────────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main .block-container { padding-top:1rem; padding-bottom:2rem; max-width:860px; }

    .vittmitra-header {
        text-align:center; padding:1.2rem 0 0.8rem 0;
        border-bottom:2px solid #e8f4fd; margin-bottom:1rem;
    }
    .vittmitra-header h1 {
        font-size:2rem; font-weight:700; color:#0f3460;
        margin:0; letter-spacing:-0.5px;
    }
    .vittmitra-header p { color:#555; font-size:0.92rem; margin:0.3rem 0 0 0; }

    [data-testid="stChatMessage"] {
        border-radius:12px; padding:0.6rem 0.8rem; margin-bottom:0.4rem;
    }

    .source-badge {
        display:inline-block; background-color:#eef2ff; color:#3730a3;
        border:1px solid #c7d2fe; border-radius:20px;
        padding:1px 10px; font-size:0.72rem; margin:2px 3px; font-weight:500;
    }

    .safety-banner {
        background-color:#fff8e1; border-left:4px solid #f59e0b;
        padding:0.6rem 1rem; border-radius:0 8px 8px 0;
        margin:0.5rem 0 1rem 0; font-size:0.85rem; color:#78350f;
    }

    [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#0f3460 0%,#16213e 100%);
    }
    [data-testid="stSidebar"] * { color:#e8eaf0 !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color:#ffffff !important; font-weight:600; }
    [data-testid="stSidebar"] hr { border-color:#2a4175 !important; }

    .setup-warning {
        background-color:#fef3c7; border:1px solid #fcd34d;
        border-radius:8px; padding:1rem; margin:1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Per-message TTS button rendered via streamlit components
# ─────────────────────────────────────────────────────────────────────────────

def render_tts_button(text: str, lang_code: str, key: str) -> None:
    """
    Renders a single 🔊 Read aloud / ⏹ Stop button under an assistant message.
    Uses components.html to ensure Javascript execution isn't blocked by Streamlit.
    """
    locale = SPEECH_LOCALE.get(lang_code, "en-IN")

    # Sanitise text for embedding in a JS string:
    safe_text = (
        text.replace("\\", "\\\\")
            .replace("`", "'")
            .replace("\n", " ")
            .replace("\r", " ")
            .replace('"', '\\"')
    )

    tts_html = f"""
    <div style="font-family: -apple-system, sans-serif;">
      <button id="ttsBtn_{key}" onclick="speakText_{key}()"
        title="Read aloud"
        style="background:none;border:1px solid #d1d5db;border-radius:14px;
               padding:4px 10px;font-size:0.75rem;color:#6b7280;
               cursor:pointer;display:inline-flex;align-items:center;gap:4px;
               transition: border-color 0.15s, color 0.15s;">
        🔊 Read aloud
      </button>
      <button id="stopBtn_{key}" onclick="stopSpeak_{key}()"
        style="display:none;background:none;border:1px solid #fca5a5;
               border-radius:14px;padding:4px 10px;font-size:0.75rem;
               color:#dc2626;cursor:pointer;margin-left:4px;">
        ⏹ Stop
      </button>
    </div>

    <script>
    let utterance_{key} = null;

    function speakText_{key}() {{
      // Access synth on parent window to ensure it works across Streamlit iframes
      const synth = window.parent.speechSynthesis || window.speechSynthesis;
      if (synth.speaking) synth.cancel();
      
      utterance_{key} = new SpeechSynthesisUtterance(`{safe_text}`);
      utterance_{key}.lang  = "{locale}";
      utterance_{key}.rate  = 0.93;
      utterance_{key}.pitch = 1.0;
      
      utterance_{key}.onstart = function() {{
        document.getElementById('ttsBtn_{key}').style.display = 'none';
        document.getElementById('stopBtn_{key}').style.display = 'inline-flex';
      }};
      utterance_{key}.onend = function() {{
        document.getElementById('ttsBtn_{key}').style.display = 'inline-flex';
        document.getElementById('stopBtn_{key}').style.display = 'none';
      }};
      utterance_{key}.onerror = function() {{
        document.getElementById('ttsBtn_{key}').style.display = 'inline-flex';
        document.getElementById('stopBtn_{key}').style.display = 'none';
      }};
      
      synth.speak(utterance_{key});
    }}

    function stopSpeak_{key}() {{
      const synth = window.parent.speechSynthesis || window.speechSynthesis;
      synth.cancel();
      document.getElementById('ttsBtn_{key}').style.display = 'inline-flex';
      document.getElementById('stopBtn_{key}').style.display = 'none';
    }}
    </script>
    """
    # height=38 is exactly enough space for the small pill button
    components.html(tts_html, height=38, scrolling=False)


# ─────────────────────────────────────────────────────────────────────────────
# Translation utilities
# ─────────────────────────────────────────────────────────────────────────────

def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    if source_lang == target_lang:
        return text
    if not text or len(text.strip()) < 3:
        return text
    try:
        translated = GoogleTranslator(source=source_lang, target=target_lang).translate(text)
        return translated if translated else text
    except Exception as exc:
        logger.warning(f"Translation failed ({source_lang}→{target_lang}): {exc}")
        return text


def detect_input_language(text: str) -> str:
    try:
        return detect_language(text)
    except LangDetectException:
        return "en"


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────

def initialize_session_state() -> None:
    defaults = {
        "messages": [],
        "english_history": [],
        "selected_language": DEFAULT_LANGUAGE,
        "total_queries": 0,
        "show_sources": True,
        "auto_detect_language": False,
        "tts_enabled": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 💰 VittMitra AI")
        st.markdown("*Your Digital Financial Guide*")
        st.markdown("---")

        # Language
        st.markdown("### 🌐 Language / भाषा")
        lang_opts = list(SUPPORTED_LANGUAGES.keys())
        sel = st.selectbox(
            "Select your language", lang_opts,
            index=lang_opts.index(st.session_state.selected_language),
            key="language_selector",
        )
        if sel != st.session_state.selected_language:
            st.session_state.selected_language = sel
            st.toast(f"Language switched to {sel}", icon="🌐")

        st.markdown("---")

        # Options
        st.markdown("### ⚙️ Options")
        st.session_state.show_sources = st.toggle(
            "Show knowledge sources", value=st.session_state.show_sources,
        )
        st.session_state.auto_detect_language = st.toggle(
            "Auto-detect input language", value=st.session_state.auto_detect_language,
        )
        st.session_state.tts_enabled = st.toggle(
            "🔊 Read responses aloud", value=st.session_state.tts_enabled,
            help="Show a Read aloud button under each assistant response.",
        )

        st.markdown("---")

        # Stats
        st.markdown("### 📊 Session Info")
        c1, c2 = st.columns(2)
        c1.metric("Questions", st.session_state.total_queries)
        c2.metric("Language", SUPPORTED_LANGUAGES[st.session_state.selected_language].upper())

        st.markdown("---")

        # Safety
        st.markdown("### 🛡️ Safety Reminder")
        st.markdown("""
        <div style="background:#1a2a4a;border-left:3px solid #f59e0b;
                    padding:0.7rem;border-radius:0 6px 6px 0;font-size:0.8rem;">
        ⚠️ <strong>Never share</strong> your:<br>
        • UPI PIN / ATM PIN<br>• OTP (One-Time Password)<br>
        • CVV / Card Number<br>• Bank Account Password<br><br>
        🚨 Report fraud: <strong>1930</strong><br>
        🌐 cybercrime.gov.in
        </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # Clear
        if st.button("🗑️ Clear Conversation", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.session_state.english_history = []
            st.session_state.total_queries = 0
            st.rerun()

        # Quick questions
        st.markdown("### 💡 Quick Questions")
        for q in [
            "How do I set up UPI?",
            "How to identify a UPI scam?",
            "What is the 50-30-20 budget rule?",
            "How to calculate EMI?",
            "What is Jan Dhan Yojana?",
            "How to improve my CIBIL score?",
        ]:
            if st.button(q, key=f"quick_{q}", use_container_width=True):
                st.session_state["prefilled_query"] = q
                st.rerun()

        st.markdown("---")
        st.markdown(
            "<div style='text-align:center;font-size:0.75rem;color:#8899aa;'>"
            "Powered by IBM Granite<br>on watsonx.ai</div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Chat history renderer
# ─────────────────────────────────────────────────────────────────────────────

def render_chat_history() -> None:
    """Renders all messages. Adds 🔊 Read aloud button on assistant turns."""
    lang_code = SUPPORTED_LANGUAGES[st.session_state.selected_language]

    for idx, msg in enumerate(st.session_state.messages):
        role    = msg["role"]
        content = msg["content"]
        sources = msg.get("sources", [])
        error   = msg.get("error")

        with st.chat_message(role, avatar="🧑" if role == "user" else "💰"):
            st.markdown(content)

            if role == "assistant" and not error:
                # Source badges
                if sources and st.session_state.show_sources:
                    st.markdown(
                        "<div style='margin-top:6px;'>"
                        "<span style='font-size:0.75rem;color:#6b7280;'>Sources: </span>"
                        + "".join(f'<span class="source-badge">📄 {s}</span>' for s in sources)
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                # TTS button for every past assistant message
                if st.session_state.tts_enabled:
                    render_tts_button(content, lang_code, key=f"hist_{idx}")


# ─────────────────────────────────────────────────────────────────────────────
# Core query processing
# ─────────────────────────────────────────────────────────────────────────────

def process_user_query(user_input: str) -> None:
    """Full query → response cycle: translate → LLM → translate back → display."""

    # Step 1: store + show user bubble
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    # Step 2: language detection
    target_lc = SUPPORTED_LANGUAGES[st.session_state.selected_language]
    source_lc = detect_input_language(user_input) if st.session_state.auto_detect_language else target_lc

    # Step 3: translate to English
    if source_lc != "en":
        with st.spinner("Translating your question..."):
            english_query = translate_text(user_input, source_lc, "en")
    else:
        english_query = user_input

    # Step 4: call AI backend
    lang_code = SUPPORTED_LANGUAGES[st.session_state.selected_language]
    with st.chat_message("assistant", avatar="💰"):
        with st.spinner("VittMitra is thinking..."):
            response = get_agent_response(
                user_query=english_query,
                conversation_history=st.session_state.english_history,
            )

        # Step 5: error handling
        if response["error"]:
            err_msg = f"⚠️ {response['error']}"
            if target_lc != "en":
                err_msg = translate_text(err_msg, "en", target_lc)
            st.error(err_msg)
            st.session_state.messages.append({
                "role": "assistant", "content": err_msg, "sources": [], "error": True,
            })
            return

        # Step 6: translate answer back
        english_answer = response["answer"]
        sources = response["sources"]
        if target_lc != "en" and english_answer:
            with st.spinner("Translating response..."):
                final_answer = translate_text(english_answer, "en", target_lc)
        else:
            final_answer = english_answer

        # Step 7: display answer + badges + TTS button
        st.markdown(final_answer)

        if sources and st.session_state.show_sources:
            st.markdown(
                "<div style='margin-top:6px;'>"
                "<span style='font-size:0.75rem;color:#6b7280;'>Sources: </span>"
                + "".join(f'<span class="source-badge">📄 {s}</span>' for s in sources)
                + "</div>",
                unsafe_allow_html=True,
            )

        if st.session_state.tts_enabled:
            render_tts_button(
                final_answer, lang_code,
                key=f"new_{st.session_state.total_queries}",
            )

    # Step 8: persist
    st.session_state.messages.append({
        "role": "assistant", "content": final_answer, "sources": sources, "error": False,
    })
    st.session_state.english_history.append({"role": "user",      "content": english_query})
    st.session_state.english_history.append({"role": "assistant", "content": response["answer"]})
    st.session_state.total_queries += 1


# ─────────────────────────────────────────────────────────────────────────────
# Welcome message
# ─────────────────────────────────────────────────────────────────────────────

def inject_welcome_message() -> None:
    lc = SUPPORTED_LANGUAGES[st.session_state.selected_language]
    msg = (
        "Namaste! 🙏 I'm **VittMitra**, your trusted digital financial guide.\n\n"
        "I can help you with:\n"
        "- 📱 **UPI & Digital Payments** — How to use them safely\n"
        "- 🛡️ **Scam Prevention** — Identify and avoid online fraud\n"
        "- 💰 **Budgeting & Savings** — Plan and grow your finances\n"
        "- 🏦 **Loans & Interest** — Understand EMIs and rates\n"
        "- 🏛️ **Government Schemes** — Jan Dhan, PMJJBY, Mudra Loans & more\n\n"
        "Type your question below. Click **🔊 Read aloud** on any response to hear it. "
        "Feel free to ask in English, Hindi, or any regional Indian language!"
    )
    if lc != "en":
        msg = translate_text(msg, "en", lc)
    st.session_state.messages.append({"role": "assistant", "content": msg, "sources": [], "error": False})


# ─────────────────────────────────────────────────────────────────────────────
# Setup warning
# ─────────────────────────────────────────────────────────────────────────────

def render_setup_warning() -> None:
    st.markdown("""
    <div class="setup-warning">
    <strong>⚙️ Setup Required — Knowledge Base Not Found</strong><br><br>
    Run these commands first:<br><br>
    <code>pip install -r requirements.txt</code><br>
    <code>python ingest.py</code><br><br>
    Then refresh this page.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    initialize_session_state()

    render_sidebar()

    st.markdown("""
    <div class="vittmitra-header">
        <h1>💰 VittMitra AI</h1>
        <p>Multilingual Digital Financial Literacy Guide &nbsp;|&nbsp;
            Powered by <strong>IBM Granite</strong> on watsonx.ai</p>
    </div>
    """, unsafe_allow_html=True)

    if not is_vector_store_ready():
        render_setup_warning()
        st.info("💡 Running in demo mode — build the knowledge base first.")

    st.markdown("""
    <div class="safety-banner">
    🛡️ <strong>Safety First:</strong> VittMitra will NEVER ask for your OTP, PIN,
    CVV, or bank account password. If anyone asks for these details, it is a SCAM.
    Report immediately: <strong>1930</strong> (Cyber Crime Helpline).
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.messages:
        inject_welcome_message()

    render_chat_history()

    # Quick-question sidebar clicks
    if st.session_state.get("prefilled_query"):
        prefilled = st.session_state.pop("prefilled_query")
        if is_vector_store_ready():
            process_user_query(prefilled)
        else:
            st.warning("Please run `python ingest.py` first.")

    # Language-aware placeholder
    lang_code = SUPPORTED_LANGUAGES[st.session_state.selected_language]
    placeholders = {
        "en": "Ask me about UPI, budgeting, loan rates, scam prevention...",
        "hi": "UPI, बजट, ऋण दर, धोखाधड़ी से बचाव के बारे में पूछें...",
        "ta": "UPI, பட்ஜெட், கடன் விகிதங்கள் பற்றி கேளுங்கள்...",
        "te": "UPI, బడ్జెట్, రుణ రేట్లు గురించి అడగండి...",
        "bn": "UPI, বাজেট, ঋণের হার সম্পর্কে জিজ্ঞাসা করুন...",
        "mr": "UPI, बजेट, कर्ज दर याबद्दल विचारा...",
        "kn": "UPI, ಬಜೆಟ್, ಸಾಲದ ದರಗಳ ಬಗ್ಗೆ ಕೇಳಿ...",
        "gu": "UPI, બજેટ, લોન દર વિશે પૂછો...",
        "ml": "UPI, ബജറ്റ്, വായ്പ നിരക്കുകൾ എന്നിവയെ കുറിച്ച് ചോദിക്കൂ...",
        "or": "UPI, ବଜେଟ, ଋଣ ହାର ବିଷୟରେ ପଚାରନ୍ତୁ...",
    }

    if user_message := st.chat_input(
        placeholder=placeholders.get(lang_code, placeholders["en"]),
        key="chat_input",
    ):
        if is_vector_store_ready():
            process_user_query(user_message)
        else:
            st.warning("⚙️ Knowledge base not ready. Please run `python ingest.py` then refresh.")


if __name__ == "__main__":
    main()