# ─────────────────────────────────────────────────────────────────────────────
# MLOps Signal Pipeline — Makefile
# ─────────────────────────────────────────────────────────────────────────────
# Usage:
#   make run          → local pipeline run
#   make dry-run      → validate config + data without writing output
#   make docker-build → build the Docker image
#   make docker-run   → run the Docker container
#   make clean        → remove generated output files
#   make help         → show this message
# ─────────────────────────────────────────────────────────────────────────────

IMAGE   := mlops-task
INPUT   := data.csv
CONFIG  := config.yaml
OUTPUT  := metrics.json
LOGFILE := run.log

.PHONY: run dry-run docker-build docker-run clean help

## run: Execute the pipeline locally
run:
	python run.py \
		--input   $(INPUT)   \
		--config  $(CONFIG)  \
		--output  $(OUTPUT)  \
		--log-file $(LOGFILE)

## dry-run: Validate inputs without writing output
dry-run:
	python run.py \
		--input    $(INPUT)   \
		--config   $(CONFIG)  \
		--output   $(OUTPUT)  \
		--log-file $(LOGFILE) \
		--dry-run

## docker-build: Build the Docker image
docker-build:
	docker build -t $(IMAGE) .

## docker-run: Run the pipeline inside Docker
docker-run:
	docker run --rm $(IMAGE)

## clean: Remove generated output files
clean:
	rm -f $(OUTPUT) $(LOGFILE)

## help: Show available make targets
help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/## //'
