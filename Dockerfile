FROM vllm/vllm-openai:latest

# Install only the CLI itself: the base image already provides vLLM, and the serve
# command needs nothing else besides click.
RUN python3 -c 'import click' || python3 -m pip install 'click>=8.1'
COPY pyproject.toml README.md LICENSE /app/
COPY src /app/src
RUN python3 -m pip install --no-deps /app

EXPOSE 8000
ENTRYPOINT ["posthoc-watermarking", "serve", "--host", "0.0.0.0"]
