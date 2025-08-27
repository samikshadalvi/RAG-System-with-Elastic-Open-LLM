#!/bin/bash
# run.sh - Start RAG System (Linux/Mac)

echo "========================================"
echo "    Starting RAG System Components"
echo "========================================"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Check if dependencies are installed
if ! python -c "import fastapi" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Start Elasticsearch with Docker
echo "Starting Elasticsearch..."
docker-compose up -d elasticsearch

# Wait for Elasticsearch to be ready
echo "Waiting for Elasticsearch to be ready..."
for i in {1..30}; do
    if curl -s http://localhost:9200 > /dev/null; then
        echo "Elasticsearch is ready!"
        break
    fi
    sleep 2
    echo -n "."
done
echo ""

# Start FastAPI in background
echo "Starting FastAPI server..."
python api/main.py &
API_PID=$!

# Wait a moment for API to start
sleep 3

# Start Streamlit
echo "Starting Streamlit UI..."
echo "========================================"
echo "System is starting at:"
echo "  API: http://localhost:8000"
echo "  UI:  http://localhost:8501"
echo "========================================"
echo "Press Ctrl+C to stop all services"

streamlit run ui/streamlit_app.py

# Cleanup on exit
echo "Shutting down services..."
kill $API_PID 2>/dev/null
docker-compose down
