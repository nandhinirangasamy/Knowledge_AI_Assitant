
import requests
import streamlit as st


# -----------------------------------
# CONFIGURATION
# -----------------------------------

API_URL = "https://knowledge-ai-assitant-1.onrender.com/chat"

st.set_page_config(
    page_title="Knowledge AI Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f5f7fb;
    }

    .main-title {
        font-size: 32px;
        font-weight: 700;
        color: #1e293b;
    }

    .subtitle {
        color: #64748b;
        font-size: 15px;
    }

    .stChatMessage {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 12px;
        border: 1px solid #e2e8f0;
    }

    [data-testid="stSidebar"] {
        background-color: #ffffff;
    }

    .stChatInput {
        background-color: #ffffff;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# -----------------------------------
# HEADER
# -----------------------------------

st.markdown(
    '<div class="main-title">📚 Knowledge AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions from your uploaded PDF documents using RAG technology.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# -----------------------------------
# SESSION STATE
# -----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.title("📚 Knowledge AI")

    st.write("Your personal document assistant.")

    st.divider()

    st.subheader("Features")

    st.write("🔍 PDF Document Search")
    st.write("🤖 AI-powered Answers")
    st.write("📄 Source References")
    st.write("💬 Conversational Chat")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by OpenRouter, ChromaDB and LangChain")


# -----------------------------------
# DISPLAY CHAT HISTORY
# -----------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📄 View Sources"):

                for source in message["sources"]:

                    st.write(
                        f"**File:** {source.get('source')}"
                    )

                    st.write(
                        f"**Page:** {source.get('page')}"
                    )


# -----------------------------------
# CHAT INPUT
# -----------------------------------

question = st.chat_input(
    "Ask anything about your PDF documents..."
)


# -----------------------------------
# PROCESS QUESTION
# -----------------------------------

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching your documents and generating an answer..."
        ):

            try:

                response = requests.post(
                    API_URL,
                    json={
                        "question": question
                    },
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

                answer = result.get(
                    "answer",
                    "No answer returned."
                )

                sources = result.get(
                    "sources",
                    []
                )

                st.markdown(answer)

                if sources:

                    with st.expander("📄 View Sources"):

                        for source in sources:

                            st.write(
                                f"**File:** {source.get('source')}"
                            )

                            st.write(
                                f"**Page:** {source.get('page')}"
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }
                )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to FastAPI. "
                    "Please start the backend server."
                )

            except requests.exceptions.Timeout:

                st.error(
                    "The AI response took too long. "
                    "Please try again."
                )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"API request failed: {error}"
                )

            except Exception as error:

                st.error(
                    f"Unexpected error: {error}"
                )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "Knowledge AI Assistant | End-to-End Generative AI Project"
)
