# AuroraStay QnA

Proof of concept: hotel staff ask a policy question in plain language and get an answer based on AuroraStay's policy documents, together with the source passages. For internal testing only.

```
Browser -> Streamlit UI (port 8501) -> Flask API (port 7860) -> FAISS index + OpenAI model
```

| Folder | Contents |
|---|---|
| `backend/` | `app.py` (Flask API), `rag_utils.py` (retrieve, generate, rag), `rag_config.json` (selected settings), `faiss_index/` (`index.faiss`, `index.pkl`), `requirements.txt`, `Dockerfile` |
| `frontend/` | `app.py` (Streamlit UI), `requirements.txt`, `Dockerfile` |
| `indexing/` | `build_index.py` (policy PDFs to FAISS index), `requirements.txt` |

`index.pkl` contains the text of the policy sections. The policy PDFs themselves are not in this repository.

Questions and the retrieved policy text are sent to OpenAI to write the answer. Do not enter guest data.

## Run it in GitHub Codespaces

1. Add two Codespaces secrets for this repository: `OPENAI_API_KEY` and `OPENAI_API_BASE`. Never commit keys.
2. Create a codespace on `main` (2 cores are enough).
3. Build and start the backend:
   ```bash
   docker build -t aurora-backend backend
   docker run -d --name backend --network host -e OPENAI_API_KEY="$OPENAI_API_KEY" -e OPENAI_API_BASE="$OPENAI_API_BASE" aurora-backend
   ```
4. Build and start the frontend:
   ```bash
   docker build -t aurora-frontend frontend
   docker run -d --name frontend --network host aurora-frontend
   ```
5. In the **Ports** tab, set 7860 and 8501 to **Public** and open the 8501 address.
6. Stop both containers when you finish (`docker stop backend frontend`). A public port has no login, so anyone with the address can use the API key's quota.

## API

| Method and path | Request body | Response |
|---|---|---|
| `GET /` | none | welcome text |
| `GET /health` | none | status, vector count, settings, version fingerprint, whether a key is set |
| `POST /v1/relevant_chunks` | `query`, optional `k` | `query`, `k`, `relevant_chunks` |
| `POST /v1/answer` | `query`, optional `k`, `model_name`, `temperature`, `top_p`, `max_tokens` | `answer` |
| `POST /v1/answer_with_relevant_chunks` | same as `/v1/answer` | the settings used, `relevant_chunks`, `answer` |

Errors are JSON with an `error` message: 400 for invalid input, 404 or 405 for a wrong path or method, 413 for a body above 16 KB, 502 when the language model is unavailable, 500 for anything unexpected.

```bash
curl -X POST http://localhost:7860/v1/answer -H "Content-Type: application/json" -d '{"query": "How much is parking at ASH-BOS Harbor?"}'
```

## Rebuild the index

Only needed when a policy document or a setting in `backend/rag_config.json` changes. Put the four policy PDFs in a folder `Data`, then:

```bash
pip install -r indexing/requirements.txt
python indexing/build_index.py Data backend/faiss_index
```

Run the evaluation again before a new index is used.
