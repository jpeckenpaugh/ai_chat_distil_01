FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml uv.lock* requirements.txt ./
RUN pip install --no-cache-dir uv && uv sync --frozen --no-dev || pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["python", "main.py", "dashboard", "--port", "8080"]
