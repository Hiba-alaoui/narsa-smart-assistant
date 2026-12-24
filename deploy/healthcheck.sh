#!/bin/bash
set -euo pipefail
id=$1
for i in {1..45}; do
  logs=$(docker logs --since "$(docker inspect -f '{{.State.StartedAt}}' "$id")" "$id" 2>&1)
  [[ $logs != *"Préchargement des modèles impossible"* ]] || exit 1
  if [[ $logs == *"Modèles NARSA préchargés."* ]]; then
    for url in http://127.0.0.1:8001 https://narsa.erraji.net; do
      curl --max-time 10 -fsS --retry 2 "$url/health" |
        python3 -c 'import json,sys; sys.exit(json.load(sys.stdin).get("status") != "healthy")'
      curl --max-time 10 -fsS --retry 2 "$url/" >/dev/null
    done
    echo 'API, accueil, modèles et HTTPS vérifiés'
    exit 0
  fi
  sleep 2
done
echo 'Délai de chargement des modèles dépassé' >&2
exit 1
