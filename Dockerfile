# SurgAgent-Track Green Agent
# Docker image for AgentBeats Green Phase Competition

FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install A2A SDK with HTTP server support
RUN pip install --no-cache-dir "a2a-sdk[http-server]" uvicorn python-dotenv

# Copy application code
COPY scenarios/ ./scenarios/
COPY data/annotations/ ./data/annotations/

# Create episodes directory (optional - videos not committed to repo)
RUN mkdir -p ./data/episodes

# Note: Video files are not included in the Docker image
# They can be mounted at runtime if needed

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Expose port for A2A protocol
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8080/.well-known/agent-card.json || exit 1

# Default command - run green agent
ENTRYPOINT ["python", "scenarios/surgical_tracking/surg_track_judge.py"]
CMD ["--host", "0.0.0.0", "--port", "8080", "--data-dir", "data"]
