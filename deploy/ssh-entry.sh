#!/bin/bash
set -euo pipefail
export PATH=/usr/bin:/bin
case ${SSH_ORIGINAL_COMMAND:-} in
  check) echo NARSA_SSH_OK ;;
  *)
    if [[ ${SSH_ORIGINAL_COMMAND:-} =~ ^deploy[[:space:]]([a-f0-9]{40})[[:space:]](sha256:[a-f0-9]{64})$ ]]; then
      exec "$HOME/.narsa-deploy/deploy.sh" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
    fi
    echo "Commande refusée" >&2
    exit 64 ;;
esac
