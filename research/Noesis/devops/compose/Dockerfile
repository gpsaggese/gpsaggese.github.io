FROM python:3.11-slim
WORKDIR /app
ENV PYTHONPATH=/app:/app/helpers_root PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir "fastapi>=0.115,<1" "pydantic>=2,<3" \
    "uvicorn<1" "httpx<1" "psycopg[binary,pool]>=3.1,<4" "PyYAML<7" "openai>=1,<4"
COPY helpers_root/helpers helpers_root/helpers
COPY research/Noesis research/Noesis
USER 65534:65534
