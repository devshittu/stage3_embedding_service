#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA_DIR="$(dirname "$SCRIPT_DIR")/infrastructure"

ACTION="${1:-help}"

case "$ACTION" in
    start)
        echo "🚀 Starting Stage 3 (Embeddings) with Infrastructure..."

        # Check infrastructure
        if ! docker network ls | grep -q storytelling; then
            echo "⚠️  Infrastructure not running. Starting..."
            cd "$INFRA_DIR"
            ./scripts/start.sh
            sleep 10
        fi

        # Start stage
        cd "$SCRIPT_DIR"
        docker compose -f docker-compose.yml -f docker-compose.infrastructure.yml up -d

        echo "✅ Stage 3 started!"
        echo "📊 API: http://localhost/api/v1/embeddings/health"
        echo "🔍 Logs: docker logs embeddings-orchestrator -f"
        ;;

    stop)
        echo "⏹️  Stopping Stage 3 (Embeddings)..."
        cd "$SCRIPT_DIR"
        docker compose -f docker-compose.yml -f docker-compose.infrastructure.yml down
        echo "✅ Stopped"
        ;;

    logs)
        SERVICE="${2:-orchestrator}"
        echo "📋 Viewing logs for embeddings-${SERVICE}..."
        docker compose -f docker-compose.yml -f docker-compose.infrastructure.yml logs -f "$SERVICE"
        ;;

    health)
        echo "🏥 Checking health..."
        curl -s http://localhost/api/v1/embeddings/health | jq '.' || echo "❌ Service unreachable via Traefik"
        ;;

    stats)
        echo "📊 Fetching statistics..."
        curl -s http://localhost/api/v1/embeddings/statistics | jq '.' || echo "❌ Service unreachable via Traefik"
        ;;

    restart)
        echo "🔄 Restarting Stage 3 (Embeddings)..."
        cd "$SCRIPT_DIR"
        docker compose -f docker-compose.yml -f docker-compose.infrastructure.yml restart
        echo "✅ Restarted"
        ;;

    rebuild)
        echo "🔨 Rebuilding Stage 3 (Embeddings)..."
        cd "$SCRIPT_DIR"
        docker compose -f docker-compose.yml -f docker-compose.infrastructure.yml down
        docker compose -f docker-compose.yml -f docker-compose.infrastructure.yml build --no-cache
        docker compose -f docker-compose.yml -f docker-compose.infrastructure.yml up -d
        echo "✅ Rebuilt and started"
        ;;

    ps)
        echo "📦 Container status..."
        docker compose -f docker-compose.yml -f docker-compose.infrastructure.yml ps
        ;;

    *)
        echo "Usage: $0 {start|stop|logs|health|stats|restart|rebuild|ps}"
        echo ""
        echo "Commands:"
        echo "  start    - Start Stage 3 with infrastructure"
        echo "  stop     - Stop Stage 3"
        echo "  logs     - View logs (optional: specify service name)"
        echo "  health   - Check service health via Traefik"
        echo "  stats    - Get embedding statistics"
        echo "  restart  - Restart all services"
        echo "  rebuild  - Rebuild and restart"
        echo "  ps       - Show container status"
        echo ""
        echo "Examples:"
        echo "  $0 start"
        echo "  $0 logs celery-worker"
        echo "  $0 health"
        ;;
esac
