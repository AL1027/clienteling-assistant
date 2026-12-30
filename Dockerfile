FROM python:3.12-slim

WORKDIR /app

# Install only runtime dependencies needed by the API to keep the image lean.
RUN pip install --no-cache-dir fastapi uvicorn pandas

COPY api/ ./api/
COPY data/processed/client_actions.csv ./data/processed/client_actions.csv
COPY data/processed/segment_summary.csv ./data/processed/segment_summary.csv

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
