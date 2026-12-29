DOCKER=docker compose -p thepower-course-m21-p20
DOCKER_EXEC=$(DOCKER) exec -it

# All about the app

.PHONY: start
start:
	$(DOCKER) up -d --build

.PHONY: restart
restart:
	$(DOCKER) restart

.PHONY: stop
stop:
	$(DOCKER) down

.PHONY: remove
remove:
	$(DOCKER) down -v

.PHONY: logs
logs:
	$(DOCKER) logs -f

.PHONY: rebuild
rebuild: remove start

.PHONY: exec
exec:
	$(DOCKER_EXEC) app $(C)

.PHONY: validate
validate:
	ruff check .

.PHONY: test
test:
	$(DOCKER) run --rm --no-deps -v ./tests:/code/tests:ro -v ./mcp_server:/code/mcp_server:ro -v ./.docker/provision/data:/code/.docker/provision/data:ro -v ./pytest.ini:/code/pytest.ini:ro -v ./.docker/app/requirements-dev.txt:/code/requirements-dev.txt:ro app sh -c "pip install -q -r requirements-dev.txt && python -m pytest -p no:cacheprovider"
