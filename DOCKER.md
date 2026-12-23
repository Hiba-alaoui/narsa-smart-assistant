# Lancer NARSA avec Docker Compose

Depuis la racine du dépôt, utiliser le fichier .env existant ou copier
.env.example vers .env si celui-ci manque. Renseigner ADMIN_PASSWORD et
ADMIN_SECRET avec deux valeurs fortes distinctes. GROQ_API_KEY est facultative.
Pour les liens envoyés par courriel, adapter PORTAL_URL à l’adresse du navigateur.

Prévoir plusieurs Go libres sur le disque Docker et un accès Internet pendant
la construction. Docker installe PyTorch CPU, télécharge les voix Piper et le
modèle multilingue, puis construit l’index Chroma à partir des Markdown.
Reconstruire après une modification des documents.

```sh
docker compose config -q
TMPDIR=/tmp docker compose up -d --build --wait
docker compose ps
curl -fsS http://127.0.0.1:8001/health
docker compose logs --tail 100 app
```

Depuis le PC, ouvrir un tunnel en remplaçant IP_DU_SERVEUR par l’adresse SSH.

```sh
ssh -N -L 8001:127.0.0.1:8001 medxd@IP_DU_SERVEUR
```

Ouvrir http://127.0.0.1:8001 et tester une question documentaire.
NARSA_PORT permet de changer le port côté serveur. Le conteneur écoute sur 8000.

Le volume narsa-data contient une nouvelle base SQLite et les sauvegardes.
La base locale existante reste séparée. Pour arrêter en conservant les données,
utiliser `docker compose down`. L’option `-v` supprime le volume.

## Production sur server-03

Utiliser compose.prod.yaml seul. Il reprend le projet Docker existant, le port
local 8001 et le volume SQLite externe narsa-smart-assistant_narsa-data.
Le démarrage échoue si ce volume manque. Garder .env sur la VM et vérifier
que FORWARDED_ALLOW_IPS correspond à la passerelle du réseau Docker.

Pour valider la configuration sans changer le site, utiliser l’image locale.

```sh
NARSA_IMAGE=narsa-smart-assistant:local docker compose -f compose.prod.yaml config -q
```

Pour déployer, exporter NARSA_IMAGE avec la référence Docker Hub exacte de la version
validée, de préférence par digest. Authentifier Docker en lecture sur Docker Hub si
nécessaire. Conserver la référence précédente et sauvegarder SQLite avant toute
migration. Les commandes suivantes remplacent le service en ligne.

```sh
docker compose -f compose.prod.yaml pull app
docker compose -f compose.prod.yaml up -d --no-build --wait --wait-timeout 180
curl -fsS https://narsa.erraji.net/health
```

## Publication Docker Hub

Créer le dépôt privé medxd/narsa-smart-assistant avant le premier envoi.
Enregistrer un jeton Docker Hub dédié avec les droits de lecture et écriture
dans le secret GitHub Actions DOCKERHUB_TOKEN. Le compte medxd est fixé dans
cd.yml. Utiliser un jeton distinct en lecture seule sur la VM.

Après validation de la CI sur un push vers production, le workflow publie
medxd/narsa-smart-assistant:sha-<commit> et inscrit le digest dans le résumé.
Le déploiement sur la VM reste manuel.
