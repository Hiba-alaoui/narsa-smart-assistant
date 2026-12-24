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

## Publication et déploiement depuis GitHub Actions

Le workflow ci.yml appelle cd.yml sur un push vers production après les tests.
Le secret DOCKERHUB_TOKEN permet au compte medxd de publier une image privée
medxd/narsa-smart-assistant:sha-<commit>. Le job deploy reçoit le digest et
les secrets SSH_PRIVATE_KEY, SERVER_HOST, SERVER_PORT et SERVER_USER.
Sur la VM, utiliser un compte Docker Hub avec un jeton de lecture seule.

La clé dédiée dans authorized_keys utilise restrict et la commande forcée
/home/medxd/.narsa-deploy/ssh-entry.sh. Elle accepte uniquement check et
deploy suivi du SHA Git complet et du digest sha256. Les empreintes de clé
utilisateur et de serveur sont vérifiées dans les deux workflows SSH.
Mettre à jour ces références lors d’une rotation de clés.

La copie utilisée par la VM se trouve dans ~/.narsa-deploy (mode 700).
Les changements des scripts, de compose.prod.yaml et de .env sont à installer
séparément après revue. Les changements applicatifs passent par l’image.
Depuis la racine du dépôt sur la VM, pour actualiser les scripts vérifiés :

```sh
install -m 700 deploy/*.sh ~/.narsa-deploy/
install -m 600 compose.prod.yaml ~/.narsa-deploy/
```

Le fichier .env privé du serveur est indépendant de celui du dépôt.
Vérifier PRELOAD_MODELS=true et la passerelle FORWARDED_ALLOW_IPS.
Le script vérifie la branche publique production, le digest et la révision
avant de remplacer le conteneur. Un seul déploiement passe à la fois.
Prévoir une courte coupure au redémarrage. Sous 3800 Mio libres, le
téléchargement d’une nouvelle image est bloqué. Après succès, le nettoyage
vise seulement les tags NARSA de la version de secours remplacée.

## Diagnostic et retour arrière

```sh
docker logs --tail 50 narsa-smart-assistant-app-1
curl -fsS https://narsa.erraji.net/health
df -h /
```

En cas d’échec au démarrage ou aux contrôles HTTP et modèles, le script
relance l’image précédente et signale un échec à GitHub. Pour revenir
manuellement à cette image depuis la VM :

```sh
~/.narsa-deploy/rollback.sh
```

La sauvegarde SQLite vérifiée se trouve dans /state/backups/before-*.db
du volume persistant. Le retour arrière de l’image conserve les écritures.
En cas de migration incompatible, examiner les données avant toute restauration
manuelle. Les sauvegardes locales partagent le disque de la base.
