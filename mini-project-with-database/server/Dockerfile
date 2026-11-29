FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct
ENV LLM_MODEL=${LLM_MODEL}

RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; \
               resnet18(weights=ResNet18_Weights.DEFAULT)"
RUN python -c "import os; from transformers import pipeline; \
               pipeline('text-generation', model=os.environ['LLM_MODEL'])"

COPY main.py db.py create_key.py ./

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
