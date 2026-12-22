FROM vllm/vllm-openai:v0.10.2

WORKDIR /opt/finetune
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir --root-user-action=ignore -r requirements.txt
COPY train.py smoke.py ./
