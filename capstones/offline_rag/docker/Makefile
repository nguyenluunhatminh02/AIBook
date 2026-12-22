# Makefile for Docker operations
# Provides convenient commands for building, running, and managing the RAG stack

.PHONY: help build up down logs ps clean restart test shell

# Default target
help:
	@echo "Offline RAG Assistant - Docker Management"
	@echo ""
	@echo "Usage:"
	@echo "  make build       - Build Docker images"
	@echo "  make up          - Start all services"
	@echo "  make down        - Stop all services"
	@echo "  make logs        - View logs from all services"
	@echo "  make ps          - Show status of all services"
	@echo "  make clean       - Stop services and remove volumes"
	@echo "  make restart     - Restart all services"
	@echo "  make test        - Run unit tests"
	@echo "  make shell       - Access RAG API container shell"
	@echo "  make health      - Check health of all services"
	@echo ""

# Build Docker images
build:
	@echo "Building Docker images..."
	docker-compose build
	@echo "Build complete!"

# Start all services
up:
	@echo "Starting services..."
	docker-compose up -d
	@echo "Services started!"
	@echo ""
	@echo "Access points:"
	@echo "  - RAG API:     http://localhost:8000"
	@echo "  - ChromaDB:    http://localhost:8001"
	@echo "  - Prometheus:  http://localhost:9090"
	@echo "  - Grafana:     http://localhost:3000"

# Stop all services
down:
	@echo "Stopping services..."
	docker-compose down
	@echo "Services stopped!"

# View logs
logs:
	docker-compose logs -f

# Show service status
ps:
	docker-compose ps

# Clean up (stop and remove volumes)
clean:
	@echo "WARNING: This will remove all volumes and data!"
	@read -p "Continue? [y/N] " response && [ "$$response" = "y" ] || exit 1
	docker-compose down -v
	@echo "Cleanup complete!"

# Restart services
restart: down up

# Run tests
test:
	@echo "Running unit tests..."
	docker-compose run --rm rag-api pytest /app/api/tests/ -v

# Access container shell
shell:
	docker-compose exec rag-api bash

# Check health of all services
health:
	@echo "Checking service health..."
	@echo ""
	@echo "RAG API:"
	@curl -s http://localhost:8000/health | jq . || echo "  Not responding"
	@echo ""
	@echo "ChromaDB:"
	@curl -s http://localhost:8001/api/v1/heartbeat | jq . || echo "  Not responding"
	@echo ""
	@echo "Prometheus:"
	@curl -s http://localhost:9090/-/healthy || echo "  Not responding"
	@echo ""
	@echo "Grafana:"
	@curl -s http://localhost:3000/api/health | jq . || echo "  Not responding"

# Build with no cache
build-no-cache:
	@echo "Building Docker images (no cache)..."
	docker-compose build --no-cache
	@echo "Build complete!"

# Pull latest base images
pull:
	@echo "Pulling latest base images..."
	docker-compose pull
	@echo "Pull complete!"

# Show resource usage
stats:
	docker stats

# Backup volumes
backup:
	@echo "Creating backup..."
	@mkdir -p ./backups
	@docker run --rm -v $$(pwd)/backups:/backup -v $$(basename $$(pwd))_chroma-data:/data:ro alpine tar czf /backup/chroma-$$(date +%Y%m%d-%H%M%S).tar.gz /data
	@echo "Backup created in ./backups/"

# Restore from backup
restore:
	@echo "Usage: make restore FILE=<backup-file.tar.gz>"
	@test -n "$(FILE)" || exit 1
	@docker run --rm -v $$(pwd)/backups:/backup -v $$(basename $$(pwd))_chroma-data:/data alpine sh -c "rm -rf /data/* && tar xzf /backup/$(FILE) -C /"
	@echo "Restore complete!"
