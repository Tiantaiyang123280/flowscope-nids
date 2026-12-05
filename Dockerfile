FROM node:24-bookworm-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.lock.txt ./
# Locked versions select the appropriate wheels for the container platform.
RUN pip install --no-cache-dir -r requirements.lock.txt
COPY flowscope/ ./flowscope/
COPY research/ ./research/
COPY demo/ ./demo/
COPY scripts/pcap_to_flow_csv.py ./scripts/pcap_to_flow_csv.py
COPY --from=frontend /app/frontend/dist ./frontend/dist
ENV FLOWSCOPE_ROOT=/app
EXPOSE 8000
CMD ["python","-m","uvicorn","flowscope.api:app","--host","0.0.0.0","--port","8000"]
