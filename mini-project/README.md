# Mini project: AI API server

An AI API server (FastAPI, Modules A.3 and A.4) that runs in a Docker container
(Modules B.2 and B.3), plus a small client (Module A.2) that shows it works.

## Endpoints

| Method | Route                | What it does |
|--------|----------------------|--------------|
| GET    | `/`                  | Lists the endpoints |
| POST   | `/v1/image_classify` | Classifies a Base64 image with ResNet-18 (ImageNet, 1000 classes) |
| POST   | `/v1/conversation`   | Replies to a chat history with a local Hugging Face LLM |

Both models run inside the server. Nothing is forwarded to OpenAI or other providers.

`/v1/image_classify` takes a JSON body with `image` (the image as a Base64 string,
optionally with a `data:image/jpeg;base64,` prefix) and `top_k` (number of labels, 1 to 20,
default 5). It returns `model` and a list of `predictions`, each with `label` and `confidence`.

`/v1/conversation` takes a JSON body with `messages` (a list of messages with `role` set to
`system`, `user` or `assistant` and `content`, where the last one must be from `user`) and
`max_new_tokens` (1 to 512, default 128). It returns `model` and `message`, which is the
assistant's reply with `role` and `content`. The server is stateless, so the client sends
the whole conversation history with each request.

The LLM is chosen with the `LLM_MODEL` environment variable
(default `Qwen/Qwen2.5-0.5B-Instruct`, a small chat model that runs on CPU).

## Run the server in a container (on computer A)

```bash
cd server
docker build -t my-ai-server:1.0 .
docker run -d --name ai-server -p 8000:8000 my-ai-server:1.0
docker logs -f ai-server     # wait for "Application startup complete"
```

The model weights are downloaded during `docker build`, so they are part of the image.
Another Hugging Face chat model can be chosen at build time with the `LLM_MODEL` build argument.
With an NVIDIA GPU and the container toolkit you can add `--gpus all` to `docker run` (Module B.3).

Interactive API docs are served at `/docs` on port 8000 of the server computer.

## Run the client (on computer B)

The client is a Jupyter notebook, `client/client.ipynb`, with cells that test each endpoint:
`GET /`, `/v1/image_classify` (`horse.jpeg` from the client folder and an invalid image) and
`/v1/conversation` (the fixed question "What is the biggest animal in the world?" and two
invalid requests).

```bash
cd client
pip install -r requirements.txt
jupyter notebook client.ipynb
```

Set the environment variable `AI_SERVER_URL` to the server computer's address on port 8000
before starting Jupyter, or change `SERVER` in the first code cell. Without it, the notebook
uses `http://localhost:8000`.

## Files

```
server/main.py           FastAPI app with both endpoints
server/requirements.txt  Server dependencies
server/Dockerfile        Container image for the server
server/.dockerignore
client/client.ipynb      Jupyter notebook client (requests)
client/horse.jpeg        Test image for /v1/image_classify
client/requirements.txt  Client dependencies
```
