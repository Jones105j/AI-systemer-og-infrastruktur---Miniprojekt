# Mini project: AI API server with database

A FastAPI server with two local AI models, running in a Docker container, plus a Jupyter client that tests it.

## Endpoints

| Method | Route                | What it does |
|--------|----------------------|--------------|
| GET    | `/`                  | Lists the endpoints |
| POST   | `/v1/image_classify` | Classifies a Base64 image with ResNet-18 |
| POST   | `/v1/conversation`   | Replies to a chat history with a local LLM |
| GET    | `/v1/usage`          | Number of requests logged for your API key |

All `/v1/...` requests need the header `Authorization: Bearer <API key>`. Each key may make 5 requests per 60 seconds.

## Computer A: run the server

From the project root:

```bash
cd server
docker build -t ai-server .
cd ..
docker run -d --name ai-server -p 8000:8000 \
    -v "$(pwd)/database:/app/data" \
    -e DATABASE_URL=sqlite:////app/data/ai_api.db \
    ai-server
docker logs -f ai-server     # wait for "Application startup complete"
docker exec ai-server python create_key.py
```

The last command prints an API key (`sk-...`).

## Computer B: test the server

```bash
cd client
pip install -r requirements.txt
cp .env.example .env
```

In `.env`, set `AI_API_KEY` to the key from computer A and `AI_SERVER_URL` to `http://<computer A's IP>:8000`. Then run the cells from the top:

```bash
jupyter notebook client.ipynb
```

If you run the notebook again within a minute you may get 429 (rate limit). Wait a minute and try again.
