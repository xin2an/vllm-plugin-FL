#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/workspace/Qwen3-4B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8099}"
LOG_FILE="${LOG_FILE:-/workspace/vllm-19/vllm-plugin-FL/examples/qwen3_serve.log}"
WAIT_SECONDS="${WAIT_SECONDS:-900}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-900}"
CONNECT_HOST="${CONNECT_HOST:-127.0.0.1}"
CONNECT_RETRIES="${CONNECT_RETRIES:-3}"
CONNECT_RETRY_SLEEP="${CONNECT_RETRY_SLEEP:-5}"
CURL_LOCAL_ARGS=(--noproxy "*")

# Match examples/qwen3_5_offline_inference.py.
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"

# Avoid the FlagGems cat Triton AMD compile failure seen in plugin_vllm20.log.
unset VLLM_FL_FLAGOS_WHITELIST
export VLLM_FL_FLAGOS_BLACKLIST="${VLLM_FL_FLAGOS_BLACKLIST:-cat}"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill -TERM "-${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 10); do
      if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -KILL "-${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

setsid vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.95 \
  --host "${HOST}" \
  --port "${PORT}" \
  --enforce-eager \
  --enable-log-requests \
  --enable-log-outputs \
  >"${LOG_FILE}" 2>&1 &

SERVER_PID=$!
echo "vLLM server pid=${SERVER_PID}, log=${LOG_FILE}"

echo "Waiting for vLLM startup log: Application startup complete"
STARTED=0
DEADLINE=$((SECONDS + WAIT_SECONDS))
while (( SECONDS < DEADLINE )); do
  if grep -q "Application startup complete" "${LOG_FILE}" 2>/dev/null; then
    STARTED=1
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "vLLM server exited before startup completed."
    exit 1
  fi
  if grep -q -E "EngineCore failed to start|Worker proc .* died unexpectedly|Failures have been detected while processing an MLIR pass pipeline|RuntimeError: cancelled" "${LOG_FILE}" 2>/dev/null; then
    echo "vLLM server failed during startup."
    exit 1
  fi
  sleep 2
done

if [[ "${STARTED}" != "1" ]]; then
  echo "Timed out waiting for vLLM startup log."
  exit 1
fi

echo "vLLM startup log detected. Testing service at http://${CONNECT_HOST}:${PORT}"

for attempt in $(seq 1 "${CONNECT_RETRIES}"); do
  echo "Test attempt ${attempt}/${CONNECT_RETRIES}..."
  if curl "${CURL_LOCAL_ARGS[@]}" -fsS --max-time 10 "http://${CONNECT_HOST}:${PORT}/health" >/dev/null; then
    if curl "${CURL_LOCAL_ARGS[@]}" -fsS --max-time "${REQUEST_TIMEOUT}" "http://${CONNECT_HOST}:${PORT}/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d "{
        \"model\": \"${SERVED_MODEL_NAME}\",
        \"messages\": [
          {
            \"role\": \"user\",
            \"content\": \"介绍一下中国的首都\"
          }
        ],
        \"temperature\": 0.0,
        \"max_tokens\": 256
      }"; then
      echo
      exit 0
    fi
  fi

  if (( attempt < CONNECT_RETRIES )); then
    echo "Service test failed, retrying in ${CONNECT_RETRY_SLEEP}s..."
    sleep "${CONNECT_RETRY_SLEEP}"
  fi
done

echo
echo "Service test failed ${CONNECT_RETRIES} times."
exit 1
