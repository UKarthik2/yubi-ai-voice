PYTHON ?= python
IMAGE_NAME ?= voiceaudit:0.1.0
AUDIT_LOG ?= results/audit_log.jsonl

.PHONY: run test bench lint docker verify-log clean

run:
	"$(PYTHON)" run.py run

test:
	"$(PYTHON)" run.py test

bench:
	"$(PYTHON)" run.py bench

lint:
	"$(PYTHON)" run.py lint

verify-log:
	"$(PYTHON)" run.py verify-log "$(AUDIT_LOG)"

docker:
	docker build -t "$(IMAGE_NAME)" .
	docker run --rm --network=none "$(IMAGE_NAME)"

clean:
	"$(PYTHON)" run.py clean
