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
