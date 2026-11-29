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

Build the image from the `server` folder:

```bash
cd server
docker build -t ai-server .
cd ..
```

Start the container from the project root, the folder that holds `client/`, `server/` and
`database/`. Keep the quotes around `$(pwd)`, so paths with spaces work:

```bash
docker run -d --name ai-server -p 8000:8000 \
    -v "$(pwd)/database:/app/data" \
    -e DATABASE_URL=sqlite:////app/data/ai_api.db \
    ai-server
docker logs -f ai-server     # wait for "Application startup complete"
```

The `database/` folder on the host is mounted into the container as `/app/data` (Module B.3).
Docker creates the folder if it does not exist, and the server creates `ai_api.db` with its
tables on the first start. Users and logged requests therefore survive when the container is
removed. The database is not committed to git.

Create an API key inside the running container:

```bash
docker exec ai-server python create_key.py
```

It prints a line like `User 1: sk-...`. `create_key.py` can also take an email as argument.

The model weights are downloaded during `docker build`, so they are part of the image.
Another Hugging Face chat model can be chosen at build time with the `LLM_MODEL` build argument.
With an NVIDIA GPU and the container toolkit you can add `--gpus all` to `docker run` (Module B.3).

Interactive API docs are served at `/docs` on port 8000 of the server computer.

## Run the client (on computer B)

The client is a Jupyter notebook, `client/client.ipynb`, with cells that test each endpoint:
`GET /`, `/v1/image_classify` (`horse.jpeg` from the client folder and an invalid image),
`/v1/conversation` (the fixed question "What is the biggest animal in the world?" and two
invalid requests), a wrong API key (401), the rate limit (429) and `/v1/usage`.

1. Install the dependencies:

   ```bash
   cd client
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` in the `client` folder, and put the key from
   `create_key.py` after `AI_API_KEY=`. Set `AI_SERVER_URL` to the server computer's
   address on port 8000, or leave it as `http://localhost:8000` if the server runs on the
   same computer. The notebook loads the file with `load_dotenv()` (Module A.2), and `.env`
   is listed in `.gitignore`, so the key is never committed.

3. Start the notebook and run the cells from the top:

   ```bash
   jupyter notebook client.ipynb
   ```

   If you change `.env` while the notebook is open, restart the kernel so the new values
   are loaded.

The rate limit is 5 logged requests per 60 seconds per key. The earlier cells already use
part of that quota, so the rate-limit cell can get 429 on its first or second request. If
you run the notebook again within a minute, the earlier cells can also get 429. Wait a minute
and run it again.

## Files

```
.gitignore               Keeps .env, the database and system files out of git
server/main.py           FastAPI app with the endpoints, API key check, logging and rate limit
server/db.py             SQLAlchemy tables (users, api_requests) and database session
server/create_key.py     Creates a user with a new API key
server/requirements.txt  Server dependencies
server/Dockerfile        Container image for the server
server/.dockerignore
client/client.ipynb      Jupyter notebook client (requests)
client/.env.example      Template for the .env file with the API key and server address
client/horse.jpeg        Test image for /v1/image_classify
client/requirements.txt  Client dependencies
database/                Created on first run, holds ai_api.db (not committed)
```
