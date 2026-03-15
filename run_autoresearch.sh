#!/bin/bash
# Autonomous autoresearch loop
# Usage: ./run_autoresearch.sh [architecture|infra]
# Default: architecture mode
# Set AGENT=claude to use Claude Code instead of Gemini CLI

set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-architecture}"
AGENT="${AGENT:-gemini}"
ITERATION=0
MAX_RETRIES=3
RETRY_DELAY=120

if [ "$MODE" = "infra" ]; then
    PROGRAM="program-infra.md"
else
    PROGRAM="program.md"
fi

PROMPT="You are an autonomous ML researcher. Read $PROGRAM for full instructions. Read train.py and results.tsv for current state. Read the git log with 'git log --oneline -20' to see what has been tried. Propose one specific change to train.py, implement it, run the experiment with 'uv run train.py > run.log 2>&1', check the result with 'grep \"^val_bpb\" run.log', record in results.tsv, commit if improved or git checkout train.py if not. Be bold with hypotheses but make only one change at a time."

echo "=== Autoresearch MLX ==="
echo "Mode: $MODE ($PROGRAM)"
echo "Agent: $AGENT"
echo "Started: $(date)"
echo "========================"

while true; do
    ITERATION=$((ITERATION + 1))
    echo ""
    echo "=== Iteration $ITERATION at $(date) ==="

    RETRIES=0
    SUCCESS=false

    while [ $RETRIES -lt $MAX_RETRIES ] && [ "$SUCCESS" = false ]; do
        if [ "$AGENT" = "claude" ]; then
            if claude -p "$PROMPT" --allowedTools bash,read,write,edit 2>&1; then
                SUCCESS=true
            else
                RETRIES=$((RETRIES + 1))
                echo "Agent returned error (attempt $RETRIES/$MAX_RETRIES). Sleeping ${RETRY_DELAY}s..."
                sleep $RETRY_DELAY
            fi
        else
            if gemini -p "$PROMPT" -y 2>&1; then
                SUCCESS=true
            else
                RETRIES=$((RETRIES + 1))
                echo "Agent returned error (attempt $RETRIES/$MAX_RETRIES). Sleeping ${RETRY_DELAY}s..."
                sleep $RETRY_DELAY
            fi
        fi
    done

    if [ "$SUCCESS" = false ]; then
        echo "Max retries reached. Sleeping 10 minutes before next iteration..."
        sleep 600
    fi

    echo "=== Iteration $ITERATION complete ==="
    sleep 5
done
