#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>deployment.lock
flock -n 9 || { echo "Déploiement déjà en cours" >&2; exit 1; }
repo=medxd/narsa-smart-assistant
compose=(docker compose -f compose.prod.yaml)
export NARSA_IMAGE=narsa-smart-assistant:rollback
switch_image() {
  export NARSA_IMAGE="$1"
  "${compose[@]}" up -d --no-build --pull never --wait --wait-timeout 150 app || return 1
  local id
  id=$("${compose[@]}" ps -q app) || return 1
  [[ -n "$id" ]] && ./healthcheck.sh "$id"
}
if [[ ${1:-} == rollback ]]; then
  docker image inspect "$NARSA_IMAGE" >/dev/null
  switch_image "$NARSA_IMAGE"
  exit
fi
[[ $1 =~ ^[a-f0-9]{40}$ && $2 =~ ^sha256:[a-f0-9]{64}$ ]] || exit 64
revision=$1
target="$repo@$2"
check_head() {
  local head
  head=$(timeout 30 git ls-remote --exit-code https://github.com/Hiba-alaoui/narsa-smart-assistant.git refs/heads/production | cut -f1)
  [[ "$head" == "$revision" ]] || { echo 'Version hors production' >&2; exit 1; }
}
check_head
current=$("${compose[@]}" ps -q app)
[[ -n "$current" ]]
old=$(docker inspect -f '{{.Image}}' "$current")
if [[ $(docker inspect -f '{{.Config.Image}}' "$current") == "$target" ]]; then
  ./healthcheck.sh "$current"
  exit
fi
free_mb() { df -Pm /var/lib/docker | awk 'NR==2 {print $4}'; }
if ! docker image inspect "$target" >/dev/null 2>&1 && (( $(free_mb) < 3800 )); then
  echo 'Espace insuffisant pour télécharger une image supplémentaire' >&2
  exit 1
fi
tag="$repo:sha-$revision"
docker pull "$tag"
docker inspect --type=image -f '{{range .RepoDigests}}{{println .}}{{end}}' "$tag" | grep -Fx "$target"
[[ $(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$target") == "$revision" ]]
(( $(free_mb) >= 800 ))
check_head
export NARSA_IMAGE="$target"
"${compose[@]}" config -q
docker exec -i "$current" python - <<'PY'
import sqlite3, pathlib, datetime, os
os.umask(0o077)
dest = pathlib.Path('/state/backups')
dest.mkdir(exist_ok=True)
path = dest / ('before-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.db')
with sqlite3.connect('file:/state/narsa.db?mode=ro', uri=True) as src, sqlite3.connect(path) as dst:
    src.backup(dst)
    if dst.execute('PRAGMA quick_check').fetchone() != ('ok',):
        raise RuntimeError('Sauvegarde SQLite invalide')
print(path)
PY
previous=$(docker image inspect -f '{{.Id}}' narsa-smart-assistant:rollback 2>/dev/null || true)
docker tag "$old" narsa-smart-assistant:rollback
if ! switch_image "$target"; then
  echo 'Échec de la nouvelle version, retour à l’image précédente' >&2
  switch_image narsa-smart-assistant:rollback || { echo 'Échec du retour arrière' >&2; exit 2; }
  exit 1
fi
echo "Déploiement validé : $revision"

# Only retire the displaced rollback version after a successful switch.
if [[ -n "$previous" && "$previous" != "$old" && "$previous" != "$(docker image inspect -f '{{.Id}}' "$target")" ]]; then
  while read -r tag; do
    if [[ "$tag" == narsa-smart-assistant:local || "$tag" =~ ^medxd/narsa-smart-assistant:sha-[a-f0-9]{40}$ ]]; then
      docker image rm "$tag" || echo "Nettoyage différé pour $tag" >&2
    fi
  done < <(docker image inspect -f '{{range .RepoTags}}{{println .}}{{end}}' "$previous" 2>/dev/null || true)
fi
