# RecLab AI

**Première visite depuis GitHub** · [Installer le projet](#installation-locale) · [Reprendre le travail avec un agent](docs/PROMPT_REPRISE.md) · [Consulter les tâches P0–P11](docs/progress.md#audit-initial-et-checklist)

```shell
git clone https://github.com/EZZHAR-Mohammed/RS.git
cd RS
git switch -c travail/p7-replay
```

Le dépôt comprend le moteur AHSA-CQL, l’API, l’interface, les tests, la configuration Docker, le générateur Colab et le brouillon de l’article. Les données KuaiRec, les poids, les médias, les identifiants, la base et les sorties d’expériences restent locaux. Les liens vers `127.0.0.1` fonctionnent après lancement des services sur la machine concernée.

Pour travailler sur **P7 sans entraînement**, suivre les [contrôles pour un clone neuf](docs/REPRISE_AGENT.md#sur-un-clone-neuf). La démo synthétique optionnelle utilise `scripts/lab.py setup` sur une machine de développement dédiée. La section suivante décrit les services déjà configurés sur le PC d’origine.

## Projet

Laboratoire local de recommandation séquentielle de vidéos courtes. **[Ouvrir le Live Video Feed](http://127.0.0.1:5174/feed)** pour essayer les 14 clips sous licence libre, leurs crédits et l’inspecteur AHSA-CQL. Le [pilote KuaiRec](docs/pilot.md) compare des modèles sur la validation Big. Le transfert vers ces films tiers est exploratoire. Les MP4 originaux ne sont pas fournis par KuaiRec. Les interactions de démo restent séparées de la recherche.

Le [parcours de soutenance](docs/demo.md) présente les huit espaces. [Entraînement](http://127.0.0.1:5174/training) suit la campagne complète sur trois graines. Le [protocole de replay](docs/evaluation_protocol.md) réserve le test aux six modèles complets après gel. L’[article de travail](docs/paper/draft.pdf) est incomplet.

## Reprendre sur le PC d’origine

**[Transmission à l’agent suivant](docs/REPRISE_AGENT.md)** · [Prompt à copier](docs/PROMPT_REPRISE.md) · [Preuves et checklist](docs/progress.md). Le propriétaire a arrêté la campagne locale le 22 décembre à 20 h 17. Conserver la pause, le suivi arrêté et les checkpoints jusqu’à sa demande explicite de reprise. Les services de consultation restent utilisables.

Pour vérifier le code actuel sans remplacer les serveurs actifs, lancer `.\.venv\Scripts\python.exe scripts/lab.py check --real --e2e`. Les tests ouvrent des ports temporaires, utilisent le pilote existant et le catalogue local, puis ferment les services de test. La page Résultats propose `pilot-main`, `pilot-ablations` et `pilot-e0` lorsque les artefacts correspondants sont valides. La dernière version de l’API est nécessaire pour E0.

Depuis la racine sous PowerShell, ouvrir directement [les résultats de recherche](http://127.0.0.1:5174/results) ou [la démo synthétique](http://127.0.0.1:5173/) si les serveurs sont déjà actifs. Pour redémarrer la recherche après fermeture des services, utiliser

```powershell
.\.venv\Scripts\python.exe scripts/lab.py serve --real
```

Pour la démo synthétique, lancer dans un autre terminal

```powershell
.\.venv\Scripts\python.exe scripts/lab.py serve
```

Le lanceur démarre PostgreSQL local si nécessaire, l’API, le worker du mode demandé et Vite. Ctrl+C arrête les services lancés dans ce terminal. Le cluster dédié reste disponible. Utiliser `python scripts/pg.py stop` une fois les deux modes fermés si vous avez démarré ce cluster. Pour tester un redémarrage sur des ports temporaires, utiliser `python scripts/lab.py check` ou `python scripts/lab.py check --real` dans l’environnement activé.

| Mode | Interface | API et documentation |
|---|---|---|
| Démo synthétique | [5173](http://127.0.0.1:5173) | [8000/docs](http://127.0.0.1:8000/docs) |
| Recherche KuaiRec | [5174](http://127.0.0.1:5174) | [8002/docs](http://127.0.0.1:8002/docs) |

## Installation locale

Utiliser Python 3.11, PostgreSQL 17 avec ses outils en ligne de commande et Node 24 avec npm. Le script PostgreSQL reconnaît aussi le chemin standard de PostgreSQL 17 sous Windows. Le lanceur crée un cluster dédié dans `.local/pgdata` sur le port local 55432, avec une connexion générée dans `.local/reclab.env`. Une variable `DATABASE_URL` explicite prévaut. N’utiliser qu’une base de développement dédiée.

Sous PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8='1'
```

Sous Linux, en utilisateur ordinaire disposant de PostgreSQL

```bash
python3.11 -m venv .venv
source .venv/bin/activate
export PATH="$(pg_config --bindir):$PATH"
```

Dans l’environnement activé, sur installation neuve avec accès aux registres de paquets

```shell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r requirements.lock
python -m pip check
npm ci --prefix frontend
python scripts/lab.py setup
python scripts/lab.py serve
```

Sous PowerShell, remplacer `npm` par `npm.cmd` si l’exécution des scripts npm est bloquée. La commande `setup` applique Alembic, prépare les jeux synthétiques manquants, vérifie les partitions, entraîne les deux petites références manquantes, effectue le replay synthétique, génère les 12 clips locaux si le catalogue est absent et indexe les artefacts. Les fichiers déjà présents sont contrôlés. Pour isoler une nouvelle expérience, définir `DATA_ROOT`, `ARTIFACT_ROOT`, `MEDIA_ROOT` et une autre base dédiée dans l’environnement.

## KuaiRec 2.0

Voir les [conditions et choix de préparation](docs/protocol.md). La machine de développement dispose déjà des données, du cache texte et des checkpoints. **Sur ce poste, sauter l’acquisition et la préparation.** Les commandes suivantes concernent une nouvelle installation autorisée avec suffisamment d’espace. Elles téléchargent notamment l’archive de 432 Mo et l’encodeur, puis régénèrent le dossier de données traitées.

```shell
python -m ai_engine.rec_lab.cli download
python -m ai_engine.rec_lab.cli prepare --real
```

Le pilote est limité à 10 000 transitions d’entraînement et 1 024 de validation par exécution. Il réutilise les artefacts existants et entraîne uniquement les variantes manquantes. Consulter [les budgets et les limites](docs/pilot.md).

```shell
python scripts/lab.py pilot
python scripts/lab.py serve --real
```

Pour la vérification seule, utiliser `python -m ai_engine.rec_lab.cli verify --real`. La commande `audit --real` recalcule l’EDA et réécrit les rapports traités. `validate` lit uniquement la validation Big pour les mesures de prédiction et de classement. `evaluate --real` reste fermé en l’absence de protocole gelé.

## Vidéos et persistance

Sur ce poste, `python scripts/films.py --verify` contrôle les fichiers existants sans conversion. Le catalogue, les sources avec SHA-256 et les crédits sont décrits dans `configs/films.json`. Les 14 extraits verticaux, quatre avec son, sont servis localement. Une installation neuve doit d’abord disposer du pilote, du cache de l’encodeur et de PostgreSQL. Vérifier les droits et le budget de téléchargement (118 781 242 octets de sources sur la machine de développement). Dans cet environnement neuf autorisé uniquement, exécuter avant le démarrage de l’API réelle

```shell
python -X utf8 scripts/films.py --download --import-db
python -X utf8 scripts/films.py --verify
python scripts/lab.py serve --real
```

Le sélecteur propose le pilote E7-42 si le modèle, la validation et les métadonnées concordent. Le repli thématique affiche des scores neuronaux indisponibles. Les interactions sont envoyées au passage ou à la fin du clip par action explicite. La suppression efface les enregistrements de session. Durée maximale de conservation active de 24 h, nettoyage des sessions expirées à la prochaine création. Voir le [contrat API](docs/API.md).

## Campagne CPU

Contrôler `artifacts/campaign.json`, `artifacts/runs/<run>/progress.json` et les processus actifs avant toute commande. Les checkpoints sont `checkpoint_last.pt` (reprise) et `checkpoint_best.pt` (inférence validée avec `manifest.json`). Le pilote utilisé en Live se trouve dans `artifacts/runs/pilot-E7-42/`. Ne pas modifier les sources d’entraînement, les partitions ou les configurations pendant une campagne.

- `python scripts/after_campaign.py --check` affiche l’état en lecture seule. Les processus déjà actifs n’ont besoin d’aucune relance.
- Seulement après demande explicite de reprise du propriétaire, vérification de l’arrêt et contrôle des empreintes, `python -u scripts/campaign.py` reprend la campagne séquentielle. `python scripts/campaign.py --pause` demande une pause coopérative. Les logs sont dans chaque répertoire de run.
- Pour une nouvelle campagne, `python -u scripts/after_campaign.py` dans un autre terminal attend la fin de la campagne identifiée, contrôle les six checkpoints puis lance la validation Big, les diagnostics, les mesures de passage et l’indexation. Le verrou exclut un deuxième suivi. Une pause ou un arrêt du PC interrompt le suivi. Consulter `artifacts/after_campaign.json` et les journaux avant de reprendre.
- Les sorties attendues sont `artifacts/exports/full-main`, `artifacts/diagnostics/full-v1` et `artifacts/forwards`. Contrôler les diagnostics avant le gel scientifique. Le suivi n’ouvre jamais Small. Les résultats existants du pilote sont dans `artifacts/exports/pilot-main` et `pilot-ablations` sous le même répertoire parent.

## Docker Compose CPU

La configuration isolée démarre la fixture, sans données privées ni paramètres de la campagne hôte. Sur un poste doté d’un moteur Docker Linux, exécuter `docker compose config --quiet`, puis `docker compose up --build`. Utiliser `docker compose ps` et vérifier `http://127.0.0.1:5173/health`. Si les services natifs sont déjà actifs, définir auparavant `FRONTEND_PORT=5180` et `BACKEND_PORT=8010` dans l’environnement puis ouvrir le port 5180. `docker compose down` arrête les services et préserve les volumes. La configuration a été validée sur ce PC, le moteur est absent et l’exécution des conteneurs reste à vérifier.

## Tests

Avec la démo synthétique et son worker actifs, lancer dans un autre terminal depuis la racine. `TEST_WORKER=1` active deux tests qui créent des essais synthétiques persistants. Les tests navigateur utilisent Edge sous Windows. Sous Linux, installer Chromium avec `npx playwright install --with-deps chromium` depuis `frontend` sur une installation autorisée.

```powershell
$env:TEST_WORKER='1'
python -m ruff check .
python -m alembic -c backend/alembic.ini check
python -m pytest -q
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
$env:RECLAB_E2E='fixture'
npm.cmd --prefix frontend run e2e
```

Avec la recherche locale active et les deux rapports du pilote

```powershell
$env:RECLAB_E2E='pilot'
npm.cmd --prefix frontend run e2e
$env:FIXTURE_MODE='false'
python -m pytest -q backend/tests/test_films.py
$env:FIXTURE_MODE='true'
```

Sous Linux, remplacer les affectations PowerShell par `export TEST_WORKER=1` et `export RECLAB_E2E=fixture` ou `export RECLAB_E2E=pilot`. Les captures sont dans `artifacts/qa/fixture` et `artifacts/qa/real`.

Voir aussi [avancement et preuves](docs/progress.md), [décisions](docs/decisions.md), [API](docs/API.md), [bibliographie](docs/literature_matrix.md) et [spécification](PROJECT_SPEC.md). Le projet reste en développement. Aucune conclusion sur le test final ni sur la rétention en production.
