# Makefile for PLE harness Docker operations

.PHONY: build up down test logs clean help

# Default target
help:
	@echo "PLE Harness Docker Commands"
	@echo ""
	@echo "  make build     - Build the harness Docker image"
	@echo "  make up        - Start the harness container"
	@echo "  make down      - Stop and remove containers"
	@echo "  make test      - Run a test task against the harness"
	@echo "  make logs      - View harness container logs"
	@echo "  make shell     - Open a shell in the running harness container"
	@echo "  make clean     - Remove Docker image and containers"
	@echo ""

build:
	docker compose build harness

up:
	docker compose up -d harness

down:
	docker compose down

test:
	python test_local.py --task "List files in /app and show the directory structure"

logs:
	docker compose logs -f harness

shell:
	docker compose exec harness /bin/bash

clean:
	docker compose down --rmi all --volumes --remove-orphans

# Run with custom model
test-custom:
	python test_local.py --task "$(TASK)" --model "$(MODEL)" --base-url "$(BASE_URL)" --api-key "$(API_KEY)"

# Build and test in one command
build-test: build test

# Development: run with local code mounted
dev:
	docker compose up harness

# Run with PLE kit (requires PLE repository)
kit-validate:
	cd ~/src/ple && uv run python -m kit validate ~/src/ple-custom-openai

kit-check:
	cd ~/src/ple && uv run python -m kit check ~/src/ple-custom-openai --env-file ~/src/local.env

kit-check-rebuild:
	cd ~/src/ple && uv run python -m kit check ~/src/ple-custom-openai --env-file ~/src/local.env --rebuild