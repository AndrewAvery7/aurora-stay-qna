# AuroraStay QnA

Proof of concept: hotel staff ask a policy question in plain language and get an answer grounded in AuroraStay's policy documents, together with the source passages. Internal testing only.

```
Browser -> Streamlit UI (port 8501) -> Flask API (port 7860) -> FAISS index + OpenAI model
```

| Folder | Contents |
|---|---|
| `backend/` | `app.py` (Flask API), `rag_utils.py` (retrieve, generate, rag), `rag_config.json` (selected settings), `faiss_index/` (`index.faiss`, `index.pkl`), `requirements.txt`, `Dockerfile` |
| `frontend/` | `app.py` (Streamlit UI), `requirements.txt`, `Dockerfile` |

The index was built and evaluated in the project notebook from four sample policy PDFs. The PDFs and the indexing code are not in this repository; `index.pkl` contains the text of the policy sections.

Questions and the retrieved policy text are sent to OpenAI to write the answer. Do not enter guest data.

## Run it in GitHub Codespaces

1. Add two Codespaces secrets for this repository: `OPENAI_API_KEY` and `OPENAI_API_BASE`. Never commit keys.
2. Create a codespace on `main` (2 cores are enough).
3. Build and start the backend:
   ```bash
   cd backend
   docker build -t aurora-backend .
   docker run --name backend --network host -e OPENAI_API_KEY="$OPENAI_API_KEY" -e OPENAI_API_BASE="$OPENAI_API_BASE" aurora-backend
   ```
4. In a second terminal, build and start the frontend:
   ```bash
   cd frontend
   docker build -t aurora-frontend .
   docker run --name frontend --network host aurora-frontend
   ```
5. In the **Ports** tab, set 7860 and 8501 to **Public** and open the 8501 address.
6. Delete the codespace when you finish. A public port has no login, so anyone with the address can use the API key's quota.

## API

| Method and path | Request body | Response |
|---|---|---|
| `GET /` | none | welcome text |
| `GET /health` | none | status, vector count, settings, version fingerprint |
| `POST /v1/relevant_chunks` | `query`, optional `k` | `query`, `k`, `relevant_chunks` |
| `POST /v1/answer` | `query`, optional `k`, `model_name`, `temperature`, `top_p`, `max_tokens` | `answer` |
| `POST /v1/answer_with_relevant_chunks` | same as `/v1/answer` | the settings used, `relevant_chunks`, `answer` |

Errors are JSON with an `error` message: 400 for invalid input, 404 or 405 for a wrong path or method, 502 when the language model is unavailable, 500 for anything unexpected.

```bash
curl -X POST http://localhost:7860/v1/answer -H "Content-Type: application/json" -d '{"query": "What is the pet fee at ASH-CHI Loop?"}'
```
