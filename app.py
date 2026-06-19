"""
Pontika Aerotech HR Assistant
A simple, free HR chatbot:
- Streamlit for the web UI + free hosting (Streamlit Community Cloud)
- Groq's free API to run an open-source Llama model (the "brain")
- Keyword-based retrieval over hr_manual chunks (no vector DB needed for one document)

To run locally:
    pip install streamlit groq
    streamlit run app.py

Required secret (set in Streamlit Cloud's "Secrets" panel, or a local
.streamlit/secrets.toml file):
    GROQ_API_KEY = "your-key-here"
    APP_PASSWORD = "your-shared-password-here"
"""

import json
import re
from pathlib import Path

import streamlit as st
from groq import Groq

# ---------- Config ----------
COMPANY_NAME = "Pontika Aerotech Limited"
CHUNKS_FILE = Path(__file__).parent / "chunks.json"
GROQ_MODEL = "llama-3.3-70b-versatile"  # free, capable Llama model on Groq
TOP_K = 5  # how many chunks to feed the model per question

# ---------- Page setup ----------
st.set_page_config(page_title=f"{COMPANY_NAME} HR Assistant", page_icon="💼")


# ---------- Password gate ----------
def check_password() -> bool:
    """Simple shared-password gate. Returns True once the correct password
    has been entered (stored in session_state so it persists for the tab)."""

    if st.session_state.get("authed"):
        return True

    st.title("💼 HR Assistant")
    st.caption(f"{COMPANY_NAME}")
    pw = st.text_input("Enter the access password to continue", type="password")
    submitted = st.button("Enter")

    if submitted:
        correct = st.secrets.get("APP_PASSWORD", "")
        if correct and pw == correct:
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False


# ---------- Load + search the manual ----------
@st.cache_data
def load_chunks():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
    "and", "or", "in", "on", "for", "with", "as", "by", "at", "from", "that",
    "this", "it", "i", "my", "me", "do", "does", "did", "what", "how",
    "can", "will", "would", "should", "if", "about", "have", "has", "had",
}


def score_chunk(query_tokens, chunk_tokens_set, chunk_text_lower):
    score = 0
    for t in query_tokens:
        if t in STOPWORDS:
            continue
        if t in chunk_tokens_set:
            score += 1
        if t in chunk_text_lower:
            score += 0.5
    return score


def retrieve(query: str, chunks: list, top_k: int = TOP_K):
    q_tokens = tokenize(query)
    scored = []
    for c in chunks:
        c_lower = c["text"].lower()
        c_tokens_set = set(tokenize(c["text"] + " " + c["section"] + " " + c["chapter"]))
        s = score_chunk(q_tokens, c_tokens_set, c_lower)
        if s > 0:
            scored.append((s, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


# ---------- Call Groq (Llama inference) ----------
def ask_llama(question: str, context_chunks: list) -> str:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])

    context_text = "\n\n---\n\n".join(
        f"[Chapter: {c['chapter']} | Section: {c['section']}]\n{c['text']}"
        for c in context_chunks
    )

    system_prompt = f"""You are an HR assistant for {COMPANY_NAME}. Answer employee \
questions using ONLY the information in the provided HR manual excerpts below.

Rules:
- If the answer is not clearly in the excerpts, say "I don't have that information \
in the HR manual — please contact HR directly for this question."
- Do not guess, assume, or invent any policy details.
- Be clear, concise, and friendly.
- At the end of your answer, on a new line, state which chapter/section the \
answer came from, like: "(Source: Chapter name - Section name)"

HR MANUAL EXCERPTS:
{context_text}
"""

    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
        max_tokens=600,
    )
    return completion.choices[0].message.content


# ---------- Main app ----------
def main():
    if not check_password():
        return

    st.title("💼 HR Assistant")
    st.caption(f"Ask me anything about {COMPANY_NAME}'s HR policies.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi! I'm your HR assistant. Ask me anything about "
                "company policies — leave, benefits, conduct, and more.",
            }
        ]

    chunks = load_chunks()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Type your HR question here...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Checking the HR manual..."):
                relevant_chunks = retrieve(question, chunks)
                if not relevant_chunks:
                    answer = (
                        "I couldn't find anything relevant to that in the HR "
                        "manual — please contact HR directly for this question."
                    )
                else:
                    try:
                        answer = ask_llama(question, relevant_chunks)
                    except Exception as e:
                        answer = (
                            "Sorry, something went wrong reaching the AI "
                            f"service. Please try again in a moment.\n\n"
                            f"(Technical detail: {e})"
                        )
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.sidebar:
        st.subheader("About")
        st.write(
            "This assistant answers questions using your company's HR manual. "
            "It does not store or share your questions outside this session."
        )
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
