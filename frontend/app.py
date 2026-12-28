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

st.set_page_config(page_title="Aurora Stays", page_icon="🏨", layout="wide")


@st.cache_data(ttl=60, show_spinner=False)
def backend_settings() -> dict:
    """Read the selected default settings from the backend, so the UI and the API never disagree."""
    response = requests.get(f"{BACKEND_URL}/health", timeout=10)
    response.raise_for_status()
    return response.json()["settings"]


def split_chunk(chunk: str) -> tuple[str, dict]:
    """Separate the policy text from the source metadata returned by the API."""
    content, _, metadata = chunk.partition("\n\nMetadata:\n")
    try:
        details = ast.literal_eval(metadata)
    except (ValueError, SyntaxError):
        details = {}
    content = content.removeprefix("Content:\n")
    header, _, body = content.partition("\n")
    if header == f"{details.get('document')} > {details.get('section')}":
        content = body   # the same words are already in the label of the expander
    return content, details


try:
    defaults = backend_settings()
    backend_ready = True
except requests.exceptions.RequestException:
    defaults = {"k": 3, "temperature": 0.0, "max_tokens": 512}
    backend_ready = False

# ---------------------------------------------------------
# Sidebar: model parameters
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Parameters")
    k = st.slider("k (chunks to retrieve)", 1, 10, int(defaults["k"]),
                  help="Number of policy passages used to answer. More passages add coverage and noise.")
    temperature = st.slider("Temperature", 0.0, 1.0, float(defaults["temperature"]), 0.1,
                            help="0 gives the most repeatable answers.")
    max_tokens = st.slider("Max tokens", 64, 2048, int(defaults["max_tokens"]), 64,
                           help="Maximum length of the answer.")
    st.caption("The starting values are the settings that were evaluated. Changing them gives untested behavior.")

# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------
st.title("🏨 Aurora Stays")
st.write("Ask a question about AuroraStay policies. For staff use only: check the sources before you answer a guest. "
         "Do not enter guest names, card numbers or other personal data.")

if not backend_ready:
    st.error("The policy service is not reachable. Please make sure the backend is running, then reload this page.")

with st.form("question_form"):
    response_type = st.radio("Response mode", ["Answer + Relevant Chunks", "Answer only"], horizontal=True)
    query = st.text_input("Your question", max_chars=1000,
                          placeholder="e.g., What is the pet fee at ASH-CHI Loop?")
    submitted = st.form_submit_button("Submit", type="primary")

if submitted:
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        show_chunks = response_type == "Answer + Relevant Chunks"
        endpoint = "/v1/answer_with_relevant_chunks" if show_chunks else "/v1/answer"
        payload = {"query": query, "k": k, "temperature": temperature, "max_tokens": max_tokens}
        try:
            with st.spinner("Searching the policy documents…"):
                response = requests.post(f"{BACKEND_URL}{endpoint}", json=payload, timeout=REQUEST_TIMEOUT)
            result = response.json()
            if response.status_code == 200:
                st.subheader("Answer")
                # Escape the dollar sign: Streamlit would otherwise read "$28 ... $55" as a formula
                st.markdown(result["answer"].replace("$", "\\$"))
                if show_chunks:
                    st.subheader("Relevant Chunks")
                    for i, chunk in enumerate(result["relevant_chunks"], start=1):
                        text, details = split_chunk(chunk)
                        label = f"Chunk {i}: {details.get('document', 'Policy document')}, {details.get('section', '')}"
                        if details.get("page"):
                            label += f" (page {details['page']})"
                        with st.expander(label):
                            st.markdown(text.replace("$", "\\$"))
            else:
                st.error(f"{result.get('error', 'The request failed.')} (status code {response.status_code})")
        except requests.exceptions.Timeout:
            st.error("The answer took too long. Please try again.")
        except (requests.exceptions.RequestException, ValueError):
            st.error("Unable to get a response from the policy service. Please make sure the backend is running.")
