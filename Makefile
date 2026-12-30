# Glide: make app builds and installs Glide.app and its brain.
CONF := $(HOME)/.config/glide/glide.conf

app: conf
	@command -v swift >/dev/null || { echo "需要 Swift：先运行 xcode-select --install"; exit 1; }
	@command -v uv >/dev/null || { echo "需要 uv：先运行 brew install uv"; exit 1; }
	uv venv -q --allow-existing --python ">=3.11" brain/.venv && uv pip install -q --python brain/.venv/bin/python -e "brain[vision]"
	mkdir -p "$(HOME)/Library/Application Support/Glide"
	printf '{"python": "%s", "root": "%s"}' "$(CURDIR)/brain/.venv/bin/python" "$(CURDIR)" > "$(HOME)/Library/Application Support/Glide/brain.json"
	scripts/build-app.sh
	-pkill -x Glide; sleep 1
	rm -rf /Applications/Glide.app && ditto app/build/Glide.app /Applications/Glide.app
	open /Applications/Glide.app

# Install ./glide.conf (API keys; never committed) to ~/.config/glide/, unless the one
# there was changed later (Settings opens that one). The one it replaces is kept as .bak.
conf:
	@mkdir -p "$(dir $(CONF))"; \
	if [ -f glide.conf ] && { [ ! -f "$(CONF)" ] || [ glide.conf -nt "$(CONF)" ]; }; then \
	  if [ -f "$(CONF)" ] && ! cmp -s glide.conf "$(CONF)"; then cp -p "$(CONF)" "$(CONF).bak"; fi; \
	  install -m 600 glide.conf "$(CONF)" && echo "已安装配置：$(CONF)"; \
	elif [ -f "$(CONF)" ]; then echo "使用已有配置：$(CONF)"; \
	else install -m 600 glide.conf.example "$(CONF)"; echo "还没有 key：填到 $(CONF)，再到 Glide 的“设置”里点“重新载入”"; \
	  echo "No keys yet: put them in $(CONF), then press 重新载入 (Reload) in Glide's settings"; fi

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
