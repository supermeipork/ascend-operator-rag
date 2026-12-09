#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "[1/3] Installing CLI launcher -> ~/.local/bin/ascend-rag"
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/ascend-rag" <<EOF
#!/usr/bin/env bash
exec python3 "$ROOT/src/ascend_rag/cli.py" "\$@"
EOF
chmod +x "$HOME/.local/bin/ascend-rag"
chmod +x "$ROOT/src/ascend_rag/mcp_server.py" "$ROOT/src/ascend_rag/cli.py"

echo "[2/3] Optional DSH skill install (pass --dsh)"
if [[ " $* " == *" --dsh "* ]] && [ -d "$HOME/.dsh/skills" ]; then
  cp "$ROOT/integrations/dsh/ascend-op-rag.md" "$HOME/.dsh/skills/ascend-op-rag.md"
  echo "  -> Installed ~/.dsh/skills/ascend-op-rag.md"
fi

echo "[3/3] Optional Pi extension/skill install (pass --pi)"
if [[ " $* " == *" --pi "* ]]; then
  mkdir -p "$HOME/.pi/agent/extensions" "$HOME/.pi/agent/skills/ascend-op-rag"
  sed "s|new URL(\"../..\", import.meta.url).pathname.replace(/\\\\/\$/, \"\")|\"$ROOT\"|" \
    "$ROOT/integrations/pi/ascend-op-rag.ts" > "$HOME/.pi/agent/extensions/ascend-op-rag.ts"
  cp "$ROOT/integrations/pi/SKILL.md" "$HOME/.pi/agent/skills/ascend-op-rag/SKILL.md"
  echo "  -> Installed Pi extension & skill under ~/.pi/agent/"
fi

echo "Done! Next run: ascend-rag ingest --rebuild"
