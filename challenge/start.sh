#!/bin/bash

# Start the background email alerts service
echo "Starting Email Alerts background worker..."
python email_alerts.py &

# Start the Streamlit dashboard in the foreground
echo "Starting Streamlit Dashboard..."
streamlit run app.py --server.port ${PORT:-8501} --server.address 0.0.0.0
