#!/bin/bash
# Stage 3 Embedding Service - Startup and Health Check Script
# ============================================================

set -e

echo "============================================"
echo "Stage 3 Embedding Service - Startup"
echo "============================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if data file exists
DATA_FILE="data/extracted_events_2025-12-15.jsonl"

echo "1. Checking prerequisites..."

if [ ! -f "$DATA_FILE" ]; then
    echo -e "${YELLOW}Warning: Data file not found at $DATA_FILE${NC}"
    echo "   You can still start the service, but won't be able to test with real data"
else
    # Count documents in file
    DOC_COUNT=$(grep -c '.' "$DATA_FILE" || echo "0")
    echo -e "${GREEN}✓ Data file found: $DOC_COUNT documents${NC}"
fi

# Check for port conflicts
echo ""
echo "2. Checking for port conflicts..."

check_port() {
    PORT=$1
    if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1 ; then
        echo -e "${RED}✗ Port $PORT is already in use${NC}"
        echo "  Process using port:"
        lsof -Pi :$PORT -sTCP:LISTEN | grep LISTEN
        return 1
    else
        echo -e "${GREEN}✓ Port $PORT is available${NC}"
        return 0
    fi
}

PORTS_OK=true
check_port 8100 || PORTS_OK=false  # Orchestrator API
check_port 6380 || PORTS_OK=false  # Redis
check_port 5556 || PORTS_OK=false  # Flower (optional)

if [ "$PORTS_OK" = false ]; then
    echo ""
    echo -e "${RED}Port conflicts detected!${NC}"
    echo "Please stop conflicting services or change ports in docker-compose.yml"
    exit 1
fi

# Check for .env file
echo ""
echo "3. Checking configuration..."

if [ ! -f ".env" ]; then
    echo -e "${YELLOW}Warning: .env file not found${NC}"
    echo "   Creating from .env.example..."
    cp .env.example .env
    echo -e "${YELLOW}   Please edit .env and add your HUGGINGFACE_TOKEN${NC}"
    echo ""
    read -p "Press Enter to continue or Ctrl+C to abort..."
fi

# Stop existing containers (if any)
echo ""
echo "4. Stopping existing containers (if any)..."
docker compose down 2>/dev/null || true

# Build images
echo ""
echo "5. Building Docker images..."
echo "   This may take 5-10 minutes on first run..."
docker compose build

# Start services
echo ""
echo "6. Starting services..."
docker compose up -d

# Wait for services to be ready
echo ""
echo "7. Waiting for services to start..."
sleep 5

# Check health
echo ""
echo "8. Checking service health..."

MAX_RETRIES=30
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl -s http://localhost:8100/health > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Service is healthy!${NC}"
        break
    else
        RETRY_COUNT=$((RETRY_COUNT + 1))
        echo "   Attempt $RETRY_COUNT/$MAX_RETRIES..."
        sleep 2
    fi
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    echo -e "${RED}✗ Service failed to start within timeout${NC}"
    echo ""
    echo "Checking logs:"
    docker logs embedding-orchestrator --tail 50
    exit 1
fi

# Show status
echo ""
echo "9. Service Status:"
docker compose ps

# Display health check
echo ""
echo "10. Health Check:"
python cli.py health

# Show usage instructions
echo ""
echo "============================================"
echo -e "${GREEN}Stage 3 Embedding Service is READY!${NC}"
echo "============================================"
echo ""
echo "Service URLs:"
echo "  API:        http://localhost:8100"
echo "  Health:     http://localhost:8100/health"
echo "  Docs:       http://localhost:8100/docs"
echo "  Flower:     http://localhost:5556 (if enabled)"
echo ""
echo "CLI Commands:"
echo "  Health:     python cli.py health"
echo "  Stats:      python cli.py stats"
echo "  Embed file: python cli.py embed-file $DATA_FILE"
echo ""
echo "Docker Commands:"
echo "  Logs (API):     docker logs embedding-orchestrator -f"
echo "  Logs (Worker):  docker logs embedding-celery-worker -f"
echo "  Stop:           docker compose down"
echo "  Restart:        docker compose restart"
echo ""

# Ask if user wants to test with data
if [ -f "$DATA_FILE" ]; then
    echo ""
    read -p "Do you want to test embedding generation with the data file? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo ""
        echo "Testing with $DATA_FILE..."
        python cli.py embed-file "$DATA_FILE"
    fi
fi

echo ""
echo "Setup complete!"
