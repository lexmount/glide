# Glide: make app builds and installs Glide.app and its brain.
CONF := $(HOME)/.config/glide/glide.conf

app: conf
	@command -v swift >/dev/null || { echo "Swift required: run xcode-select --install"; exit 1; }
	@command -v uv >/dev/null || { echo "uv required: run brew install uv"; exit 1; }
	uv venv -q --allow-existing --python ">=3.11" brain/.venv && uv pip install -q --python brain/.venv/bin/python -e "brain[vision]"
	mkdir -p "$(HOME)/Library/Application Support/Glide"
	printf '{"python": "%s", "root": "%s"}' "$(CURDIR)/brain/.venv/bin/python" "$(CURDIR)" > "$(HOME)/Library/Application Support/Glide/brain.json"
	scripts/build-app.sh
	-osascript -e 'tell application id "dev.glide.app" to quit' 2>/dev/null || true
	-pids=$$(ps -A -o pid=,comm= | awk '$$2 == "Glide" || substr($$2, length($$2) - 5) == "/Glide" {print $$1}'); [ -n "$$pids" ] && kill $$pids 2>/dev/null || true; sleep 1
	rm -rf /Applications/Glide.app && ditto app/build/Glide.app /Applications/Glide.app
	open /Applications/Glide.app

# Install ./glide.conf (API keys; never committed) to ~/.config/glide/, unless the one
# there was changed later (Settings opens that one). The one it replaces is kept as .bak.
conf:
	@mkdir -p "$(dir $(CONF))"; \
	if [ -f glide.conf ] && { [ ! -f "$(CONF)" ] || [ glide.conf -nt "$(CONF)" ]; }; then \
	  if [ -f "$(CONF)" ] && ! cmp -s glide.conf "$(CONF)"; then cp -p "$(CONF)" "$(CONF).bak"; fi; \
	  install -m 600 glide.conf "$(CONF)" && echo "Installed config: $(CONF)"; \
	elif [ -f "$(CONF)" ]; then echo "Using existing config: $(CONF)"; \
	else install -m 600 glide.conf.example "$(CONF)"; echo "No API keys yet: add them to $(CONF), then press Reload in Glide Settings"; fi

check:
	brain/.venv/bin/python -m glide_brain check

# A disk image that runs on any Apple silicon Mac, with ./glide.conf inside: for colleagues only.
package:
	scripts/package.sh --conf glide.conf

test:
	brain/.venv/bin/python -m unittest discover -s tests

observe:
	brain/.venv/bin/python -m glide_brain observe

.PHONY: app conf check observe package test
