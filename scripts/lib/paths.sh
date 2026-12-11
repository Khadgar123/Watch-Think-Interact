#!/usr/bin/env bash

# Shared path resolution for launchers. Local values belong in .env.local.
_THINKSTREAM_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_THINKSTREAM_DEFAULT_HOME="$(cd "${_THINKSTREAM_LIB_DIR}/../.." && pwd)"

# Load .env.local, but never let it override a variable that is already set
# in the caller's environment (e.g. `LR=1e-5 THINKSTREAM_DATA_ROOT=... bash
# scripts/...`). Precedence: command line / exported env > .env.local >
# built-in defaults below.
if [[ -f "${_THINKSTREAM_DEFAULT_HOME}/.env.local" ]]; then
    _ts_preset_names=()
    _ts_preset_values=()
    while IFS= read -r _ts_name; do
        [[ "${_ts_name}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
        _ts_preset_names+=("${_ts_name}")
        _ts_preset_values+=("${!_ts_name}")
    done < <(compgen -e)
    set -a
    # shellcheck disable=SC1091
    source "${_THINKSTREAM_DEFAULT_HOME}/.env.local"
    set +a
    for _ts_idx in "${!_ts_preset_names[@]}"; do
        _ts_name="${_ts_preset_names[${_ts_idx}]}"
        if [[ "${!_ts_name-}" != "${_ts_preset_values[${_ts_idx}]}" ]]; then
            export "${_ts_name}=${_ts_preset_values[${_ts_idx}]}"
        fi
    done
    unset _ts_preset_names _ts_preset_values _ts_name _ts_idx
fi

export THINKSTREAM_HOME="${THINKSTREAM_HOME:-${_THINKSTREAM_DEFAULT_HOME}}"
export THINKSTREAM_WORKSPACE_ROOT="${THINKSTREAM_WORKSPACE_ROOT:-$(dirname "${THINKSTREAM_HOME}")}"
export THINKSTREAM_DATA_ROOT="${THINKSTREAM_DATA_ROOT:-${THINKSTREAM_HOME}/data/agent_v5}"
export THINKSTREAM_BENCHMARK_ROOT="${THINKSTREAM_BENCHMARK_ROOT:-${THINKSTREAM_WORKSPACE_ROOT}/data}"
export THINKSTREAM_MODEL_ROOT="${THINKSTREAM_MODEL_ROOT:-${THINKSTREAM_WORKSPACE_ROOT}/models}"
export THINKSTREAM_ENV_ROOT="${THINKSTREAM_ENV_ROOT:-${THINKSTREAM_WORKSPACE_ROOT}/envs}"
export THINKSTREAM_CUDA_ENV="${THINKSTREAM_CUDA_ENV:-${THINKSTREAM_ENV_ROOT}/thinkstream}"
export THINKSTREAM_OUTPUT_ROOT="${THINKSTREAM_OUTPUT_ROOT:-${THINKSTREAM_HOME}/output}"
export THINKSTREAM_RUNTIME_ROOT="${THINKSTREAM_RUNTIME_ROOT:-${THINKSTREAM_HOME}/.runtime}"

unset _THINKSTREAM_LIB_DIR _THINKSTREAM_DEFAULT_HOME
