"""Streamlit interface for the AuroraStay policy assistant."""
import ast
import os

import requests
import streamlit as st

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860")
REQUEST_TIMEOUT = 120   # seconds; an LLM answer can take a while on a small machine
WITH_CHUNKS, ANSWER_ONLY = "Answer + Relevant Chunks", "Answer only"

st.set_page_config(page_title="Aurora Stays", page_icon="🏨", layout="wide")


@st.cache_data(ttl=60, show_spinner=False)
def backend_settings() -> dict:
    """Read the selected default settings from the backend, so the UI and the API never disagree."""
    response = requests.get(f"{BACKEND_URL}/health", timeout=10)
    response.raise_for_status()
    settings = response.json()["settings"]
    return {"k": int(settings["k"]), "temperature": float(settings["temperature"]),
            "max_tokens": int(settings["max_tokens"])}


def split_chunk(chunk: str) -> tuple[str, dict]:
    """Separate the policy text from the source metadata returned by the API."""
    content, _, metadata = chunk.rpartition("\n\nMetadata:\n")      # the metadata is always the last part
    try:
        details = ast.literal_eval(metadata)
    except (ValueError, SyntaxError):
        details = None
    if not content or not isinstance(details, dict):                # no readable metadata: show the chunk as it came
        return chunk.removeprefix("Content:\n"), {}
    content = content.removeprefix("Content:\n")
    header, _, body = content.partition("\n")
    if header == f"{details.get('document')} > {details.get('section')}":
        content = body   # the same words are already in the label of the expander
    return content, details


def chunk_label(position: int, details: dict) -> str:
    """Label of one source passage: document, section and page, as far as they are known."""
    parts = [str(details[key]) for key in ("document", "section") if details.get(key)]
    label = f"Chunk {position}: {', '.join(parts) or 'Policy document'}"
    return label + (f" (page {details['page']})" if details.get("page") else "")


def escape_dollars(text: str) -> str:
    """Streamlit would otherwise read "$28 ... $55" as a formula."""
    return text.replace("$", "\\$")


def ask_backend(query: str, settings: dict, with_chunks: bool) -> dict:
    """Send the question; return {'answer', 'chunks'} on success or {'error'} with a message for the user."""
    endpoint = "/v1/answer_with_relevant_chunks" if with_chunks else "/v1/answer"
    try:
        response = requests.post(f"{BACKEND_URL}{endpoint}", json={"query": query, **settings},
                                 timeout=REQUEST_TIMEOUT)
        result = response.json()
    except requests.exceptions.Timeout:
        return {"error": "The answer took too long. Please try again."}
    except (requests.exceptions.RequestException, ValueError):
        return {"error": "Unable to get a response from the policy service. Please make sure the backend is running."}
    if not isinstance(result, dict):
        result = {}
    if response.status_code != 200 or not isinstance(result.get("answer"), str):
        return {"error": f"{result.get('error', 'The request failed.')} (status code {response.status_code})"}
    return {"answer": result["answer"], "chunks": result.get("relevant_chunks", []) if with_chunks else None}


def show_result(result: dict) -> None:
    """Show the last answer with the question and settings it belongs to, then its source passages."""
    st.subheader("Answer")
    settings = result["settings"]
    st.caption(f"Question: {result['query']} | k = {settings['k']}, temperature {settings['temperature']}, "
               f"max tokens {settings['max_tokens']}")
    st.markdown(escape_dollars(result["answer"]))
    if result["chunks"] is not None:
        st.subheader("Relevant Chunks")
        for position, chunk in enumerate(result["chunks"], start=1):
            text, details = split_chunk(chunk)
            with st.expander(chunk_label(position, details)):
                st.markdown(escape_dollars(text))


st.title("🏨 Aurora Stays")
st.write("Ask a question about AuroraStay policies. For staff use only: check the sources before you answer a guest. "
         "Do not enter guest names, card numbers or other personal data.")

# Without the backend there are no evaluated settings to start from, so nothing is sent with guessed values
try:
    defaults = backend_settings()
except (requests.exceptions.RequestException, ValueError, KeyError, TypeError):
    st.error("The policy service is not reachable. Please make sure the backend is running, then reload this page.")
    st.stop()

# ---------------------------------------------------------
# Sidebar: model parameters
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Parameters")
    k = st.slider("k (chunks to retrieve)", 1, 10, min(max(defaults["k"], 1), 10),
                  help="Number of policy passages used to answer. More passages add coverage and noise.")
    temperature = st.slider("Temperature", 0.0, 1.0, min(max(defaults["temperature"], 0.0), 1.0), 0.1,
                            help="0 gives the most repeatable answers.")
    max_tokens = st.slider("Max tokens", 64, 2048, min(max(defaults["max_tokens"], 64), 2048), 64,
                           help="Maximum length of the answer.")
    st.caption("The starting values are the settings that were evaluated. Changing them gives untested behavior.")

# ---------------------------------------------------------
# Main area: question form, then the last answer
# ---------------------------------------------------------
with st.form("question_form"):
    response_type = st.radio("Response mode", [WITH_CHUNKS, ANSWER_ONLY], horizontal=True)
    query = st.text_input("Your question", max_chars=1000,
                          placeholder="e.g., How much is parking at ASH-BOS Harbor?")
    submitted = st.form_submit_button("Submit", type="primary")

if submitted:
    st.session_state.pop("result", None)              # never leave an old answer under a new question
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        settings = {"k": k, "temperature": temperature, "max_tokens": max_tokens}
        with st.spinner("Searching the policy documents…"):
            outcome = ask_backend(query.strip(), settings, with_chunks=response_type == WITH_CHUNKS)
        if "error" in outcome:
            st.error(outcome["error"])
        else:
            # Kept in the session, so that moving a slider afterwards does not make the answer disappear
            st.session_state["result"] = {"query": query.strip(), "settings": settings, **outcome}

if "result" in st.session_state:
    show_result(st.session_state["result"])
