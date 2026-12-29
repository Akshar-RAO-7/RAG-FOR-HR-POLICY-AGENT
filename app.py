"""Streamlit chat app for the HR Policy Assistant.

Run with:  streamlit run app.PY
"""

import streamlit as st

from hr_assistant.logger import get_logger
from hr_assistant.pipeline import ask, build_hr_assistant

logger = get_logger(__name__)

st.set_page_config(page_title="HR Policy Assistant", page_icon="🤖")
st.title("🤖 HR Policy Assistant 📄")
st.caption("💬 Ask me anything about the company HR policy document.")


@st.cache_resource(show_spinner="⚙️ Setting up the assistant (only happens once)...")
def get_agent():
    logger.info("Initializing HR assistant agent for Streamlit app...")
    agent = build_hr_assistant()
    logger.info("HR assistant agent initialized and cached.")
    return agent


agent = get_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []
    logger.info("Initialized empty chat message history in session state.")

# Show the past conversation
for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# Get a new question from the user
question = st.chat_input("❓ Ask a question about HR policy...")

if question:
    logger.info(f"User submitted question: '{question}'")
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🔍 Thinking..."):
            answer = ask(agent, question)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    logger.info("Displayed assistant answer and updated chat history.")