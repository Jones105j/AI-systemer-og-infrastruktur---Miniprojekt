# Mini project: AI API server with database

An AI API server (FastAPI, Modules A.3 and A.4) that runs in a Docker container
(Modules B.2 and B.3), plus a small client (Module A.2) that shows it works.

This version adds a SQLite database (SQLAlchemy, Module A.4) for API keys, usage tracking
per API key and rate limiting.

## Endpoints

| Method | Route                | What it does |
|--------|----------------------|--------------|
| GET    | `/`                  | Lists the endpoints |
| POST   | `/v1/image_classify` | Classifies a Base64 image with ResNet-18 (ImageNet, 1000 classes) |
| POST   | `/v1/conversation`   | Replies to a chat history with a local Hugging Face LLM |
| GET    | `/v1/usage`          | Number of requests logged for the caller's API key |

Both models run inside the server. Nothing is forwarded to OpenAI or other providers.

`/v1/image_classify` takes a JSON body with `image` (the image as a Base64 string,
optionally with a `data:image/jpeg;base64,` prefix) and `top_k` (number of labels, 1 to 20,
default 5). It returns `model` and a list of `predictions`, each with `label` and `confidence`.

`/v1/conversation` takes a JSON body with `messages` (a list of messages with `role` set to
`system`, `user` or `assistant` and `content`, where the last one must be from `user`) and
`max_new_tokens` (1 to 512, default 128). It returns `model` and `message`, which is the
assistant's reply with `role` and `content`. The server is stateless, so the client sends
the whole conversation history with each request.

## API keys, usage and rate limiting

Every `/v1/...` request needs the header `Authorization: Bearer <API key>`. The key is looked
up in the `users` table, and a missing or unknown key gives 401.

Each call to `/v1/image_classify` and `/v1/conversation` is logged in the `api_requests`
table with the endpoint, time, response time and status code. `/v1/usage` returns the total
for the caller's key.

Each key may make 5 logged requests per 60 seconds. Request number 6 inside the window gets 429.

The LLM is chosen with the `LLM_MODEL` environment variable
(default `Qwen/Qwen2.5-0.5B-Instruct`, a small chat model that runs on CPU).

## Run the server in a container (on computer A)

```bash
cd server
docker build -t my-ai-server:1.0 .
mkdir -p data
docker run -d --name ai-server \
    -p 8000:8000 \
    -v $(pwd)/data:/app/data \
    -e DATABASE_URL=sqlite:////app/data/ai_api.db \
    my-ai-server:1.0
docker logs -f ai-server     # wait for "Application startup complete"
docker exec ai-server python create_key.py
```

The database lives in `server/data/ai_api.db` on the host through the volume, so users and
logged requests survive when the container is removed (Module B.3). `create_key.py` creates a
user and prints its API key. It can take an email as argument.

The model weights are downloaded during `docker build`, so they are part of the image.
Another Hugging Face chat model can be chosen at build time with the `LLM_MODEL` build argument.
With an NVIDIA GPU and the container toolkit you can add `--gpus all` to `docker run` (Module B.3).

Interactive API docs are served at `/docs` on port 8000 of the server computer.

## Run the client (on computer B)

The client is a Jupyter notebook, `client/client.ipynb`, with cells that test each endpoint:
`GET /`, `/v1/image_classify` (`horse.jpeg` from the client folder and an invalid image) and
`/v1/conversation` (the fixed question "What is the biggest animal in the world?" and two
invalid requests), a wrong API key (401), the rate limit (429) and `/v1/usage`.

```bash
cd client
pip install -r requirements.txt
jupyter notebook client.ipynb
```

Set the environment variable `AI_SERVER_URL` to the server computer's address on port 8000
before starting Jupyter, or change `SERVER` in the first code cell. Without it, the notebook
uses `http://localhost:8000`. Set `AI_API_KEY` to the key printed by `create_key.py`.

## Files

```
server/main.py           FastAPI app with the endpoints, API key check, logging and rate limit
server/db.py             SQLAlchemy tables (users, api_requests) and database session
server/create_key.py     Creates a user with a new API key
server/requirements.txt  Server dependencies
server/Dockerfile        Container image for the server
server/.dockerignore
client/client.ipynb      Jupyter notebook client (requests)
client/horse.jpeg        Test image for /v1/image_classify
client/requirements.txt  Client dependencies
```
