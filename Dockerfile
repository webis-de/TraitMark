FROM vllm/vllm-openai:latest

RUN python3 -c 'import click' || python3 -m pip install 'click>=8.1'

COPY src/posthoc_watermarking/inference_server.py /app/inference_server.py

EXPOSE 8000
ENTRYPOINT ["python3", "/app/inference_server.py", "--host", "0.0.0.0"]
