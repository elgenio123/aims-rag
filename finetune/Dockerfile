FROM python:3.12-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/finetune
COPY requirements.txt .

FROM base AS export
RUN python3 -m pip install --no-cache-dir --root-user-action=ignore \
    --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 \
    && python3 -m pip install --no-cache-dir --root-user-action=ignore -r requirements.txt
COPY export_model.py train.py ./

FROM base AS report
RUN python3 -m pip install --no-cache-dir --root-user-action=ignore matplotlib==3.10.6
COPY compare.py ./
ENTRYPOINT ["python3", "compare.py"]

FROM base AS train
RUN python3 -m pip install --no-cache-dir --root-user-action=ignore \
    --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 \
    && python3 -m pip install --no-cache-dir --root-user-action=ignore \
       -r requirements.txt bitsandbytes==0.47.0 rouge-score==0.1.2 sacrebleu==2.5.1
RUN python3 -m pip install --no-cache-dir --root-user-action=ignore bert-score==0.3.13
COPY train.py metrics.py ./
