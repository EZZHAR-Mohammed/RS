# RecLab AI · AHSA-CQL

**Mohammed EZZHAR et Oussama EZZAHRI**<br>
Faculté des Sciences et Techniques de Marrakech (FSTG), Université Cadi Ayyad, Marrakech, Maroc · Master 2 en intelligence artificielle

RecLab étudie l’effet de l’exposition récente aux thèmes sur la recommandation séquentielle de vidéos courtes. Le projet réunit un moteur de recommandation en PyTorch, des expériences sur KuaiRec 2.0 et une application React avec FastAPI et PostgreSQL.

**[Lire l’article en anglais, 9 pages](docs/paper/article.pdf)** · [LaTeX et bibliographie](docs/paper/README.md) · [Soutenance](docs/soutenance.pdf) · [Résultats du test](docs/resultats_small.md) · [Mesures CSV](docs/paper/small_metrics.csv)

![Comparaison des deux critères sur KuaiRec Small](docs/paper/figures/comparison.png)

## Consulter le projet

- **ZIP de remise** · Après extraction, ouvrir `Resultats.html` dans un navigateur. Les mesures et la courbe interactive de décroissance fonctionnent sans connexion. `python scripts/verify_submission.py` vérifie les fichiers et les 15 poids fournis séparément du dépôt public.
- **Dépôt GitHub** · Le PDF, les sources, les tests, les notebooks et les [résultats agrégés](docs/paper/small_summary.json) sont accessibles directement. Pour générer le tableau de bord hors ligne, utiliser `npm ci --prefix frontend`, puis `node frontend/scripts/standalone.mjs`. Ouvrir `artifacts/submission/standalone/Resultats.html`.
- **Application complète** · Suivre l’[installation locale](#installation-locale) sur une machine neuve pour lancer la démonstration synthétique. Les [données de recherche](data/README.md) et les vidéos sous licence sont acquises séparément. Les secrets, la base personnelle et les traces de recherche individuelles sont exclus.
- **Vérification** · Avec Python 3.11, lancer `python scripts/verify_submission.py` depuis la racine. Le contrôle de la synthèse et du CSV fonctionne sans dépendances supplémentaires.

## Résultat scientifique

Les protocoles sont documentés dans le [bilan du test final](docs/resultats_small.md), les [ablations sur Big](docs/ablations_big.md) et la [synthèse complémentaire en français](docs/memoire.pdf).

Sur 1 379 profils, le ratio historique brut augmente de 0,358 % et la diversité ILD baisse de 1,265 % pour AHSA-CQL face à CQL. Le test gelé conclut à un compromis. Les 330 960 choix ont été vérifiés. Small est désormais utilisé. Ne pas relancer l’évaluation ou le gel.

## Service local de présentation sur le poste équipé

Sur le poste de recherche où les artefacts privés sont déjà installés, ouvrir [l’application de soutenance](http://127.0.0.1:5175/results). Si elle est arrêtée, utiliser

```powershell
.\.venv\Scripts\python.exe -B scripts/lab.py serve --real --final
```

L’API sur 8003 affiche le rapport agrégé vérifié sur 5175 et garde le replay individuel désactivé. L’application de validation sur 5174 reste distincte. Avec les artefacts privés en place, `python -B scripts/review_final.py` contrôle les résultats sans exécuter les politiques. La campagne locale reste en pause.

<details>
<summary>Historique des expériences sur Big avant le test</summary>

L’[audit scientifique](docs/audit_scientifique.md), le [gel v0.4](docs/gel_replay.md) et le [plan conservé](docs/evaluation_protocol.md) précèdent le test. Les mentions de fermeture ci-dessous concernent ces étapes historiques.

**Profil, catégorie et répétitions · 29 décembre 2026.** La [comparaison sur Big](docs/tau_separation.md) montre que les temps de V2 varient surtout selon la catégorie. À poids fixés, les corrections personnelles testées ne réduisent pas l’erreur globale. Sur 768 autres profils et trois graines, diviser par deux la contribution de l’exposition dans Q réduit de 9,76 points la répétition simulée et coûte 0,81 % en NDCG@10. Aucun entraînement ni changement du service. Small fermé.

**Résultats τ V2 · 29 décembre 2026.** Les [trois entraînements AHSA sur Big](docs/tau_v2_results.md) sont vérifiés. La MSE de V2 baisse de 0,445 % face à 30 s fixes et de 0,235 % face aux temps appris par catégorie. Les temps atteignent une borne dans 96,63 % des couples actifs. L’apport propre de la personnalisation reste à établir. Conserver le [notebook](notebooks/RecLab_Tau_V2_42_Colab.ipynb) et son [guide](docs/colab_tau_v2.md) pour la reproduction. Aucun changement des quinze politiques ni ouverture de Small.

**Personnalisation de τ · 29 décembre 2026.** La [comparaison sur Big](docs/tau_sensitivity.md) évalue quatorze réglages à poids fixes. La tête v1 donne pratiquement les mêmes erreurs qu’un temps fixe de 15 s. Limiter le décalage fait varier les temps sans bénéfice prédictif robuste. Aucun nouvel entraînement. Small reste fermé.

**Résultat de τ v1 · 29 décembre 2026.** Sur la validation Big, 99,9903 % des temps de récupération restent à 15 secondes après modification d’AdamW. Le [bilan de la graine 42](docs/tau_validation.md) détaille les deux époques et le contrôle sur CPU. Les quinze politiques sont préservées. Conserver le [notebook](notebooks/RecLab_Tau_42_Colab.ipynb) et son [guide](docs/colab_tau.md) pour la reproduction. Small reste fermé.

**Pilote de τ · 29 décembre 2026.** Le [rapport des deux variantes](docs/tau_pilot.md) sépare l’exemption de décroissance AdamW du changement de score à l’inférence. Le pilote court ne reproduit pas le blocage. Sur 384 profils, diviser par deux le terme direct de E7 réduit de 9,95 points la répétition immédiate. Le coût relatif est de 0,73 % en NDCG@10. Les quinze références restent en place.

**Diagnostic de l’exposition · 29 décembre 2026.** [Pourquoi E7 répète les thèmes](docs/exposure_diagnostic.md) montre que le score favorise les thèmes récents. Les temps de récupération sont à la borne de 15 secondes pour deux graines sur trois sur les catégories actives de Big validation. Masquer la dernière exposition déplace une partie des répétitions. Aucun réentraînement.

**Résultats du 29 décembre 2026 · P7** · Les [neuf ablations Colab](docs/ablations_big.md) sont importées et évaluées. Dans [Résultats](http://127.0.0.1:5174/results), sélectionner `full-ablations` pour le classement et ouvrir « Ablations · sessions simulées sur Big » pour la diversité. Le [notebook](notebooks/RecLab_Ablations_Colab.ipynb) et le [guide](docs/colab_ablations.md) servent à la reproduction. Aucune relance nécessaire.

AHSA-CQL gagne 0,94 % en NDCG@10 face à CQL et répète davantage de thèmes en simulation avec historique (34,15 % contre 15,19 %). E3 obtient la répétition la plus faible (14,97 %). Les différences entre E7 et E6 ne permettent pas d’affirmer un gain global du partage hiérarchique.

</details>

**Première visite depuis GitHub** · [Installer le projet](#installation-locale) · [Reprendre le travail avec un agent](docs/PROMPT_REPRISE.md) · [Consulter les tâches P0–P11](docs/progress.md#audit-initial-et-checklist)

Pour récupérer les sources et le rapport depuis GitHub, utiliser

```shell
git clone https://github.com/EZZHAR-Mohammed/RS.git
cd RS
python scripts/verify_submission.py
```

Les données KuaiRec et les médias sont conservés séparément. Les liens vers `127.0.0.1` fonctionnent après le lancement du service sur la machine concernée.

Pour travailler sur **P7 sans entraînement**, suivre les [contrôles pour un clone neuf](docs/REPRISE_AGENT.md#sur-un-clone-neuf). La démo synthétique optionnelle utilise `scripts/lab.py setup` sur une machine de développement dédiée. La section suivante décrit les services déjà configurés sur le PC d’origine.

## Projet

**28 décembre 2026** · [Revue de la validation Big sur les six modèles Colab](docs/big_validation.md). Ouvrir [Résultats](http://127.0.0.1:5174/results) et choisir `full-main`. Sur le poste d’origine, `python scripts/review_big.py` dans l’environnement activé contrôle l’export sans entraînement. Les données, le ZIP et les checkpoints ne sont pas distribués avec Git.

Laboratoire local de recommandation séquentielle de vidéos courtes. **[Ouvrir le Live Video Feed](http://127.0.0.1:5174/feed)** pour essayer les 14 clips sous licence libre, leurs crédits et l’inspecteur AHSA-CQL. Le [pilote KuaiRec](docs/pilot.md) compare des modèles sur la validation Big. Le transfert vers ces films tiers est exploratoire. Les MP4 originaux ne sont pas fournis par KuaiRec. Les interactions de démo restent séparées de la recherche.

Le [parcours de soutenance](docs/demo.md) présente les huit espaces. [Entraînement](http://127.0.0.1:5174/training) suit la campagne complète sur trois graines. La [comparaison finale](docs/resultats_small.md) porte sur six de ces poids et deux références.

## Reprendre sur le PC d’origine

**[Transmission à l’agent suivant](docs/REPRISE_AGENT.md)** · [Prompt à copier](docs/PROMPT_REPRISE.md) · [Preuves et checklist](docs/progress.md). Le propriétaire a arrêté la campagne locale le 22 décembre à 20 h 17. Conserver la pause, le suivi arrêté et les checkpoints jusqu’à sa demande explicite de reprise. Les services de consultation restent utilisables.

Pour vérifier le code actuel sans remplacer les serveurs actifs, lancer `.\.venv\Scripts\python.exe scripts/lab.py check --real --e2e`. Les tests ouvrent des ports temporaires, utilisent les modèles existants et le catalogue local, puis ferment les services de test. La page Résultats propose `full-ablations`, `full-main`, `pilot-main`, `pilot-ablations` et `pilot-e0` lorsque les artefacts correspondants sont valides.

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
| Présentation avec synthèse Small | [5175](http://127.0.0.1:5175) | [8003/docs](http://127.0.0.1:8003/docs) |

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

Sur le poste d’origine, suivre les [vérifications du bilan](docs/resultats_small.md#preuves-et-conservation). La préparation peut réécrire les fichiers gelés. Préserver les entrées et les sorties de l’expérience.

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
- Sur le PC d’origine, `artifacts/exports/full-main` et `artifacts/diagnostics/full-v1` sont déjà réservés aux sorties Colab. Le suivi local refuse de les écraser. Une éventuelle campagne ultérieure devra utiliser d’autres identifiants. Le suivi n’ouvre jamais Small. Les résultats du pilote restent dans `artifacts/exports/pilot-main` et `pilot-ablations` sous le même répertoire parent.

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

Avec la recherche locale active et les rapports du pilote, dont `pilot-e0`. Si `full-main` est présent, le parcours vérifie aussi les six modèles Colab, l’export Big et la simulation contextuelle. Si `full-ablations` est présent, il vérifie les quinze entraînements, les écarts entre variantes et la simulation des cinq politiques.

```powershell
$env:RECLAB_E2E='pilot'
npm.cmd --prefix frontend run e2e
$env:FIXTURE_MODE='false'
python -m pytest -q backend/tests/test_films.py
$env:FIXTURE_MODE='true'
```

Sous Linux, remplacer les affectations PowerShell par `export TEST_WORKER=1` et `export RECLAB_E2E=fixture` ou `export RECLAB_E2E=pilot`. Les captures sont dans `artifacts/qa/fixture` et `artifacts/qa/real`.

Voir aussi [avancement et preuves](docs/progress.md), [décisions](docs/decisions.md), [API](docs/API.md), [bibliographie](docs/literature_matrix.md) et [spécification](PROJECT_SPEC.md). Le projet reste en développement. Aucune conclusion sur le test final ni sur la rétention en production.
