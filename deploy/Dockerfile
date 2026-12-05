FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir ".[serve]" \
    && useradd --create-home --uid 10001 lab
USER lab
EXPOSE 8000
ENTRYPOINT ["adlab"]
CMD ["serve", "--checkpoint", "/artifacts/checkpoints/ctr_mlp_cpu.pt", "--host", "0.0.0.0"]
