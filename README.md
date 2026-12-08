# MLOps – Prédiction du churn client

Projet MLOps du cours : modèle de classification qui prédit si un client va résilier son abonnement (churn), suivi des expériences avec MLflow, API FastAPI et déploiement conteneurisé avec Docker / Docker Compose.

## Sommaire

1. [Structure du dépôt](#structure-du-dépôt)
2. [TP1 – Données et modèle](#tp1--données-et-modèle)
3. [TP3 – Suivi des expériences MLflow](#tp3--suivi-des-expériences-mlflow)
4. [TP4 – Registre de modèles et API FastAPI](#tp4--registre-de-modèles-et-api-fastapi)
5. [TP5 – Docker et Docker Compose](#tp5--docker-et-docker-compose)
6. [TP6 – CI/CD : GitHub Actions et Jenkins](#tp6--cicd--github-actions-et-jenkins)
7. [Branches](#branches)

## Structure du dépôt 


| Fichier | Rôle |
|---|---|
| `generate_data.py` | Génère 500 clients fictifs dans `churn_data.csv` |
| `churn_data.csv` | Jeu de données généré |
| `churn_model.ipynb` | Exploration, entraînement et évaluation |
| `model.pkl` | Modèle entraîné avec `joblib` |
| `train_mlflow.py` | Entraîne 3 essais et les journalise dans MLflow |
| `register_model.py` | Enregistre le meilleur run dans le registre et pose l'alias `champion` |
| `load_champion.py` | Charge le champion depuis le registre et teste une prédiction |
| `deplacer_alias.py` | Déplace / restaure l'alias `champion` |
| `app.py` | API FastAPI (`/health`, `/predict`) |
| `test_api.py` | Tests de l'API (Health, prédictions, validation) |
| `enregistrer_modele.py` | Entraîne et enregistre le champion dans le serveur MLflow |
| `exporter_modele.py` | Exporte le champion dans `model/` pour l'image seule |
| `Dockerfile` | Image de l'API churn |
| `.dockerignore` | Fichiers exclus de l'image |
| `requirements.txt` | Dépendances épinglées de l'image |
| `docker-compose.yml` | Stack MLflow + API |
| `entrainer_ci.py` | Entraîne le modèle dans `model/` sans serveur MLflow (CI) |
| `test_ci.py` | Tests automatiques pytest de l'API (`TestClient`) |
| `requirements-dev.txt` | Outils de test (pytest, httpx) |
| `.github/workflows/ci.yml` | Workflow GitHub Actions : tests, image, publication |
| `Jenkinsfile` | Pipeline Jenkins (même étapes que GitHub Actions) |
| `jenkins/` | Serveur Jenkins dans Docker (Dockerfile, plugins, Compose) |

## TP1 – Données et modèle

Chaque client est décrit par `age`, `salaire`, `abonnement`, `anciennete`, `consommation` et la cible `churn` (1 si `consommation < 30` et `anciennete < 2`).

`RandomForestClassifier` (scikit-learn), découpage 80/20 (`random_state=42`).

| Essai | Paramètres | Features | Accuracy |
|---|---|---|---|
| 1 | 100 arbres, `max_depth=5` | 5 | 0.99 |
| 2 | 50 arbres, `max_depth=3` | 5 | 0.99 |
| 3 | 100 arbres, `max_depth=5` | 4 (sans `salaire`) | 1.00 |

## TP3 – Suivi des expériences MLflow

```powershell
python train_mlflow.py     # crée l'expérience churn-prediction et les 3 runs
mlflow ui                  # interface sur http://localhost:5000
```

Chaque run journalise les paramètres, les métriques (`accuracy`, `precision`, `recall`, `f1`) et le modèle.

## TP4 – Registre de modèles et API FastAPI

```powershell
python register_model.py   # meilleur run par f1 -> churn-model, alias champion
python load_champion.py    # vérifie le chargement du champion
uvicorn app:app --host 0.0.0.0 --port 8000
python test_api.py         # GET /health + POST /predict
```

L'API lit `MLFLOW_TRACKING_URI` (défaut `sqlite:///mlflow.db`) et `MODEL_URI` (défaut `models:/churn-model@champion`).

## TP5 – Docker et Docker Compose

### Prérequis

- Docker Desktop démarré (`docker --version`, `docker info`)

### Image seule

Le modèle champion est exporté dans `model/` puis copié dans l'image : elle fonctionne sans registre MLflow.

```powershell
python exporter_modele.py                  # exporte le champion dans model/
docker build -t churn-api:1.0 .
docker run -d -p 8000:8000 --name api churn-api:1.0
docker logs api                            # Modèle chargé depuis : model
curl.exe http://localhost:8000/health
python test_api.py
docker stop api
docker rm api
```

### Publier l'image (GHCR et Docker Hub)

```powershell
docker login ghcr.io -u kirazul             # mot de passe : jeton GitHub (write:packages)
docker tag churn-api:1.0 ghcr.io/kirazul/churn-api:1.0
docker push ghcr.io/kirazul/churn-api:1.0

docker login -u xkirazul                     # Docker Hub
docker tag churn-api:1.0 xkirazul/churn-api:1.0
docker push xkirazul/churn-api:1.0
```

Images publiées :

- GHCR : `ghcr.io/kirazul/churn-api:1.0` (et `latest`)
- Docker Hub : [`xkirazul/churn-api:1.0`](https://hub.docker.com/r/xkirazul/churn-api) (et `latest`)

### Docker Compose (MLflow + API)

Au premier lancement, le registre MLflow est vide : on l'alimente avant de démarrer l'API.

```powershell
docker compose up -d mlflow
curl.exe http://localhost:5000/health

$env:MLFLOW_TRACKING_URI="http://localhost:5000"
$env:PYTHONUTF8="1"
python enregistrer_modele.py
Remove-Item Env:MLFLOW_TRACKING_URI
Remove-Item Env:PYTHONUTF8

docker compose up -d --build api
docker compose ps
curl.exe http://localhost:8000/health
python test_api.py
docker compose logs -f api
```

Arrêt :

```powershell
docker compose stop        # arrête sans supprimer
docker compose down        # supprime conteneurs et réseau (volume conservé)
docker compose down -v     # supprime aussi le volume mlflow-data
```

Architecture :

```
Navigateur / test_api.py
        |  :8000
        v
      api  ──(http://mlflow:5000)──>  mlflow  ──> volume mlflow-data
 (modèle champion)                 (registre + artefacts)
```

Les fichiers locaux `mlflow.db`, `mlruns/` et `model/` sont ignorés par Git : lancez `exporter_modele.py` avant `docker build` pour recréer `model/`. Le registre de Compose, lui, vit dans le volume `mlflow-data`.

## TP6 – CI/CD : GitHub Actions et Jenkins

Le dossier `model/` n'est pas dans Git : chaque pipeline entraîne le modèle (`entrainer_ci.py`, `random_state=42`), lance les tests, puis construit et publie l'image depuis `develop` et les branches de TP (`tp*`). Seul `develop` met à jour l'étiquette `latest`.

### Tests en local

```powershell
pip install -r requirements-dev.txt
python entrainer_ci.py
pytest test_ci.py -v       # 4 passed
```

### GitHub Actions (`.github/workflows/ci.yml`)

Déclenché à chaque push sur `develop` ou `tp*`, et à chaque pull request vers `develop`.

| Job | Étapes |
|---|---|
| `tests` | checkout → Python 3.11 → pip install → `entrainer_ci.py` → `pytest test_ci.py` → artefact `modele` |
| `image` (`needs: tests`) | récupère `model/` → `docker build` → push `ghcr.io/kirazul/churn-api` : `latest` + `<sha>` sur `develop`, `<branche>` + `<sha>` sur `tp*` |

Publication Docker Hub (facultative) : ajouter les secrets du dépôt `DOCKERHUB_USERNAME` et `DOCKERHUB_TOKEN` (Settings → Secrets and variables → Actions). Sans eux, l'étape est ignorée.

### Jenkins (`jenkins/` + `Jenkinsfile`)

```powershell
docker compose -f jenkins/docker-compose.yml up -d --build
docker compose -f jenkins/docker-compose.yml exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword
```

- Interface : http://localhost:8080
- Identifiant `github-pat` (Username with password : compte GitHub + jeton `repo`, `write:packages`)
- Job **Multibranch Pipeline** `churn-api` : source GitHub `Kirazul/mlops`, filtre `develop tp*`, script `Jenkinsfile`

Stages : `Installer` → `Entrainer` → `Tests` (rapport JUnit) → `Image Docker` → `Publier sur GHCR` (sur `develop` : `jenkins-<numéro>` ; sur `tp*` : `jenkins-<branche>-<numéro>`).

Déclenchement automatique : `ngrok http 8080`, puis webhook GitHub `https://<adresse-ngrok>/github-webhook/` (événement push).

```powershell
docker compose -f jenkins/docker-compose.yml down     # arrête Jenkins (volume conservé)
```

### GitHub Actions ou Jenkins ?

| Critère | GitHub Actions | Jenkins |
|---|---|---|
| Où ça tourne | Runners du cloud GitHub | Votre serveur / poste |
| Installation | Aucune (un fichier YAML) | Serveur, plugins, mises à jour |
| Pipeline | `ci.yml` (YAML) | `Jenkinsfile` (Groovy) |
| Déclenchement | Natif à chaque push | Webhook (adresse publique, ngrok) |

## Branches

- `master` : version stable
- `develop` : intégration
- `feature/*` : développement des nouvelles fonctionnalités
