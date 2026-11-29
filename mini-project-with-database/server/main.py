import asyncio
import base64
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Literal

import torch
from fastapi import APIRouter, Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from torchvision.models import ResNet18_Weights, resnet18
from transformers import pipeline

from db import APIRequest, User, get_session

LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

RATE_LIMIT = 5
WINDOW_SECONDS = 60

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    ml["classifier"] = model
    ml["preprocess"] = weights.transforms()
    ml["categories"] = weights.meta["categories"]

    ml["llm"] = pipeline("text-generation", model=LLM_MODEL)
    yield
    ml.clear()


app = FastAPI(title="Mini Project AI API Server", version="1.0.0", lifespan=lifespan)
v1_router = APIRouter(prefix="/v1")
bearer_scheme = HTTPBearer()


class ImageRequest(BaseModel):
    image: str
    top_k: int = Field(default=5, ge=1, le=20)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ConversationRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    max_new_tokens: int = Field(default=128, ge=1, le=512)


def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_session),
) -> User:
    user = db.scalar(select(User).where(User.api_key == creds.credentials))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )
    return user


def check_rate_limit(user: User, db: Session):
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=WINDOW_SECONDS)
    recent = db.scalar(
        select(func.count()).select_from(APIRequest)
        .where(APIRequest.user_id == user.id, APIRequest.timestamp >= cutoff)
    )
    if recent >= RATE_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: {RATE_LIMIT} requests per {WINDOW_SECONDS} seconds",
        )


def log_request(db: Session, user: User, endpoint: str, start: float, status_code: int):
    db.add(APIRequest(
        user_id=user.id,
        endpoint=endpoint,
        response_time_ms=(time.perf_counter() - start) * 1000,
        status_code=status_code,
    ))
    db.commit()


def decode_image(data: str) -> Image.Image:
    encoded = data.split(",", 1)[1] if data.startswith("data:") else data
    return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")


def run_classification(image: Image.Image, top_k: int):
    batch = ml["preprocess"](image).unsqueeze(0)
    with torch.no_grad():
        probs = ml["classifier"](batch).softmax(dim=1)[0]
    top = probs.topk(top_k)
    return [
        {"label": ml["categories"][idx], "confidence": round(score.item(), 4)}
        for score, idx in zip(top.values, top.indices)
    ]


def run_conversation(messages: list[dict], max_new_tokens: int) -> str:
    output = ml["llm"](messages, max_new_tokens=max_new_tokens)
    return output[0]["generated_text"][-1]["content"]


@app.get("/")
def read_root():
    return {
        "message": "This system runs two local models: ResNet-18 and Qwen",
        "endpoints": ["/v1/image_classify", "/v1/conversation", "/v1/usage"],
    }


@v1_router.post("/image_classify")
async def image_classify(
    req: ImageRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
):
    check_rate_limit(user, db)
    start = time.perf_counter()
    status_code = 200
    try:
        try:
            image = decode_image(req.image)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

        predictions = await asyncio.to_thread(run_classification, image, req.top_k)
        return {"model": "resnet18", "predictions": predictions}
    except HTTPException as e:
        status_code = e.status_code
        raise
    except Exception as e:
        status_code = 500
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        log_request(db, user, "/v1/image_classify", start, status_code)


@v1_router.post("/conversation")
async def conversation(
    req: ConversationRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
):
    check_rate_limit(user, db)
    start = time.perf_counter()
    status_code = 200
    try:
        if req.messages[-1].role != "user":
            raise HTTPException(status_code=400, detail="The last message must have role 'user'")

        messages = [m.model_dump() for m in req.messages]
        reply = await asyncio.to_thread(run_conversation, messages, req.max_new_tokens)
        return {"model": LLM_MODEL, "message": {"role": "assistant", "content": reply}}
    except HTTPException as e:
        status_code = e.status_code
        raise
    except Exception as e:
        status_code = 500
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        log_request(db, user, "/v1/conversation", start, status_code)


@v1_router.get("/usage")
def usage(user: User = Depends(get_current_user), db: Session = Depends(get_session)):
    total = db.scalar(
        select(func.count()).select_from(APIRequest).where(APIRequest.user_id == user.id)
    )
    return {"user_id": user.id, "total_requests": total}


app.include_router(v1_router)
