FROM python:3.10-slim

WORKDIR /app

# Install system dependencies if any
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy everything else
COPY . .

# Expose port for Streamlit
EXPOSE 8501

# Environment variables for Alerts (will be overridden by deployment service)
ENV RESEND_API_KEY=""
ENV ALERT_RECEIVER_EMAIL=""

# Default command runs the startup script (starts both Streamlit and Alerts)
CMD ["./start.sh"]
