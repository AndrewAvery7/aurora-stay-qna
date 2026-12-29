"""Flask API for the AuroraStay policy assistant."""
import hashlib
import json
import os

import numpy as np
from flask import Flask, jsonify, request
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAIError
from werkzeug.exceptions import HTTPException

from rag_utils import rag, retrieve

# ---------------------------------------------------------
# Configuration: the settings selected in the notebook
# ---------------------------------------------------------
VECTORSTORE_PATH = "faiss_index"

with open("rag_config.json", encoding="utf-8") as f:
    CONFIG = json.load(f)

# Only the evaluated model and the judge model can be requested
ALLOWED_MODELS = ("gpt-4o-mini", "gpt-4o")
MAX_QUERY_CHARS = 1000          # longest question accepted
MAX_BODY_BYTES = 16 * 1024      # a question and its settings fit easily; larger bodies are refused (413)
RETRIEVAL_FIELDS = {"query", "k"}
ANSWER_FIELDS = RETRIEVAL_FIELDS | {"model_name", "temperature", "top_p", "max_tokens"}

rag_api = Flask("Aurora Stay API")
rag_api.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES

# ---------------------------------------------------------
# Load the embedding model and the saved index once, at startup
# ---------------------------------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name=CONFIG["embed_model"],
    # The revision pins the exact weights the index was built with
    model_kwargs={"device": "cpu", "revision": CONFIG["embed_revision"]},
    encode_kwargs={"normalize_embeddings": True},
)
embeddings._client.max_seq_length = CONFIG["max_seq_length"]   # same input window as in the notebook

# The index holds a pickle file. It is safe to load here because it was built by our own notebook.
vectorstore = FAISS.load_local(
    VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True
)
print(f"Vectors stored: {vectorstore.index.ntotal}", flush=True)


def index_matches_model() -> bool:
    """Embed the longest stored chunk again and compare it with the vector saved in the index.

    A different model version or input window would not raise an error; it would only return other chunks."""
    texts = [vectorstore.docstore.search(vectorstore.index_to_docstore_id[i]).page_content
             for i in range(vectorstore.index.ntotal)]
    position = max(range(len(texts)), key=lambda i: len(texts[i]))
    stored_vector = vectorstore.index.reconstruct(position)
    new_vector = np.array(embeddings.embed_documents([texts[position]])[0])
    similarity = float(stored_vector @ new_vector)      # both vectors have length 1, so this is the cosine
    return similarity > 0.999


if not index_matches_model():
    raise RuntimeError("The embedding model or its input window differs from the one that built the index.")
if not os.getenv("OPENAI_API_KEY"):
    rag_api.logger.warning("OPENAI_API_KEY is not set: retrieval works, every answer request will return 502.")


# Files that decide what the API answers
FINGERPRINT_FILES = (
    f"{VECTORSTORE_PATH}/index.faiss", f"{VECTORSTORE_PATH}/index.pkl",
    "rag_config.json", "rag_utils.py", "app.py",
)


def index_fingerprint() -> str:
    """Short hash of the index, the settings and the code, used to prove which version is running."""
    digest = hashlib.sha256()
    for path in FINGERPRINT_FILES:
        with open(path, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()[:12]


FINGERPRINT = index_fingerprint()


# ---------------------------------------------------------
# Request validation and error handling
# ---------------------------------------------------------
class BadRequest(ValueError):
    """Raised when a request field is missing or out of range."""


def number(data: dict, name: str, low, high, whole: bool = False):
    """Read a numeric field, falling back to the selected default, and check its type and range."""
    value = data.get(name, CONFIG[name])
    valid_type = isinstance(value, int) if whole else isinstance(value, (int, float))
    if isinstance(value, bool) or not valid_type or not low <= value <= high:
        kind = "a whole number" if whole else "a number"
        raise BadRequest(f"'{name}' must be {kind} from {low} to {high}.")
    return value


def read_json_object(allowed_fields: set) -> dict:
    """Return the request body as a dictionary. Refuse anything else, and any field the endpoint does not know."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise BadRequest("Send a JSON object in the request body, with a 'query' field.")
    unknown = sorted(set(data) - allowed_fields)
    if unknown:                                   # a misspelt setting would otherwise be ignored without notice
        raise BadRequest(f"Unknown field(s) {unknown}. Allowed: {sorted(allowed_fields)}.")
    return data


def read_retrieval_request(allowed_fields: set = RETRIEVAL_FIELDS) -> dict:
    """Validate the fields needed for retrieval: query and k."""
    data = read_json_object(allowed_fields)
    query = data.get("query")
    if not isinstance(query, str) or not query.strip():
        raise BadRequest("'query' is required and must be non-empty text.")
    query = query.strip()
    if len(query) > MAX_QUERY_CHARS:
        raise BadRequest(f"'query' must be at most {MAX_QUERY_CHARS} characters.")
    k = number(data, "k", 1, 10, whole=True)
    return {"query": query, "k": k}


def read_answer_request() -> dict:
    """Validate the retrieval fields plus the generation settings."""
    params = read_retrieval_request(ANSWER_FIELDS)
    data = request.get_json(silent=True)
    model_name = data.get("model_name", CONFIG["model_name"])
    if model_name not in ALLOWED_MODELS:
        raise BadRequest(f"'model_name' must be one of {list(ALLOWED_MODELS)}.")
    params["model_name"] = model_name
    params["temperature"] = number(data, "temperature", 0, 1)
    params["top_p"] = number(data, "top_p", 0.1, 1)
    params["max_tokens"] = number(data, "max_tokens", 64, 2048, whole=True)
    return params


@rag_api.errorhandler(BadRequest)
def handle_bad_request(error):
    """Invalid input: 400 with a message the caller can act on."""
    return jsonify({"error": str(error)}), 400


@rag_api.errorhandler(HTTPException)
def handle_http_error(error):
    """Unknown route, wrong method or oversized body: same status code, but as JSON instead of an HTML page."""
    return jsonify({"error": error.description}), error.code


@rag_api.errorhandler(Exception)
def handle_unexpected_error(error):
    """Anything else: full traceback in the server log for the operator, no internal details to the caller."""
    rag_api.logger.exception("Unexpected error in %s %s", request.method, request.path)
    return jsonify({"error": "Internal error. Please try again or contact support."}), 500


def run_rag(params: dict):
    """Run the pipeline; return (answer, chunks), or None when the LLM call fails or returns nothing.

    Only errors of the LLM service are caught here. A fault in retrieval goes to the general handler (500)."""
    try:
        answer, chunks = rag(**params, vectorstore=vectorstore)
    except OpenAIError as error:   # key, quota, timeout or network: log the type and HTTP status, never the key
        status = getattr(error, "status_code", "none")
        rag_api.logger.error("LLM call failed: %s (status %s)", type(error).__name__, status)
        return None
    if not answer:                 # an empty reply is a failure of the model, not an answer
        rag_api.logger.error("LLM returned an empty answer")
        return None
    return answer, chunks


LLM_UNAVAILABLE = {
    "error": "The language model is unavailable. Look the answer up manually and try again later."
}


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------
@rag_api.get("/")
def home():
    """Welcome message, used to confirm that the API is reachable."""
    return "Welcome to the Aurora Stay RAG API!"


@rag_api.get("/health")
def health():
    """Status, number of vectors, active default settings and version fingerprint."""
    return jsonify({
        "status": "ok",
        "vectors": vectorstore.index.ntotal,
        "fingerprint": FINGERPRINT,
        "settings": CONFIG,
        "llm_key_set": bool(os.getenv("OPENAI_API_KEY")),
    })


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """Request: query, k (optional). Response: query, k, relevant_chunks."""
    params = read_retrieval_request()
    chunks = retrieve(**params, vectorstore=vectorstore)
    return jsonify({**params, "relevant_chunks": chunks})


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """Request: query and optional settings. Response: the settings used, relevant_chunks and answer."""
    params = read_answer_request()
    result = run_rag(params)
    if result is None:
        return jsonify(LLM_UNAVAILABLE), 502
    answer_text, chunks = result
    return jsonify({**params, "relevant_chunks": chunks, "answer": answer_text})


@rag_api.post("/v1/answer")
def answer():
    """Request: query and optional settings. Response: answer only."""
    params = read_answer_request()
    result = run_rag(params)
    if result is None:
        return jsonify(LLM_UNAVAILABLE), 502
    return jsonify({"answer": result[0]})


if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860)   # local testing only; the container uses Gunicorn
