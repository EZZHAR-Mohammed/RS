# RecLab AI · reprise du 22 décembre 2026 · édition GitHub

Travaille en français depuis la racine du dépôt RS ouvert. Lis intégralement `AGENTS.md`, `PROJECT_SPEC.md` et cette transmission. Consulte ensuite le début de [progress.md](progress.md), la checklist P0–P11, [decisions.md](decisions.md) et [evaluation_protocol.md](evaluation_protocol.md). Les transmissions 1743 et 1846 sont des archives locales. En cas de différence, privilégie les dernières demandes du propriétaire et les preuves mesurées.

**Priorité après les contrôles en lecture seule — P7.** Préparer et tester sur données synthétiques la synthèse appariée des trois graines du replay. Le code actuel exporte une graine à la fois. Le contrôle des profils et des politiques dans Simulation est déjà implémenté et testé. Le propriétaire maintient la campagne PC à l’arrêt. Aucune dépendance aux poids complets pour cette première tâche.

Pour transmettre cette session, copier [le prompt de reprise](PROMPT_REPRISE.md). Les dernières preuves sont en tête du [journal](progress.md), les statuts dans la [checklist P0–P11](progress.md#audit-initial-et-checklist).

## Sur un clone neuf

1. Vérifier `git status --short --branch`, `git remote -v` et la racine du dépôt. Travailler dans une branche dédiée. Si le dépôt a été obtenu par téléchargement ZIP, utiliser la racine extraite pour la lecture et les tests. Préférer un clone pour contribuer par Git.
2. Les dossiers `artifacts/`, `data/` et `.local/`, ainsi que les films et les checkpoints du propriétaire ne sont pas distribués. Leur absence est normale. Les mesures du [journal](progress.md) concernent le PC d’origine. Les autorisations de calcul et de téléchargement accordées sur ce PC ne se transmettent pas à une autre machine.
3. Pour P7, créer l’environnement Python 3.11 selon le [README](../README.md#installation-locale), l’activer, installer PyTorch CPU et `requirements.lock`. S’arrêter avant `scripts/lab.py setup`. Les commandes suivantes fonctionnent sans données réelles, sans PostgreSQL et sans entraînement.

```shell
python -m ruff check .
python -m pytest -q ai_engine/tests/test_after_campaign.py ai_engine/tests/test_protocol.py -k "not test_judge_compares_fitted_static_reference"
```

Le test du juge écarté ici requiert le modèle synthétique `demo-cql`. Pour le parcours complet avec une démo synthétique, voir le README. Pour démarrer le développement, aller directement à la [première tâche P7](#première-tâche-à-implémenter). Les contrôles des serveurs et du checkpoint ci-dessous s’appliquent au poste d’origine.

## État à préserver sur le PC d’origine

- Le propriétaire a demandé la pause des calculs sur son PC à 20 h 17. **Aucune reprise de la campagne ou du suivi sans nouvelle demande explicite.** Les anciennes autorisations de calcul ne lèvent pas cette pause. Le suivi arrêté affiche `interrupted`, ce qui est attendu. Les services de consultation sont indépendants.
- 0/6 entraînements complets locaux terminés. Le premier, `full-E7-42`, a fini préentraînement et juge. Reprise dans AHSA, époque 1, à 2 879 456 événements train. La dernière ligne de progression est en avance de 57 521 événements sur le checkpoint. Préserver le répertoire entier, le fichier `cancel.flag` et les journaux. SHA-256 de `artifacts/runs/full-E7-42/checkpoint_last.pt` à la pause, `30b2497966eb92f3986dc204cdd6f33f7aed6441fc446d24ea91097f984d209f`.
- La signature inclut `ai_engine/rec_lab/training/`, `models/`, `data/`, `reward.py`, `common.py`, les paramètres et les partitions. Conserver ces sources et `configs/full.yaml` à l’identique. Éviter le formatage global. Si reprise autorisée ultérieurement, contrôler les processus, les empreintes et les éventuels calculs Colab avant de suivre le README.
- La signature des 14 sources d’entraînement dans la copie Git vaut `5f8dabc131f8c96a9044e6fd936a4cabe7753cb6ded4fa652b75d7319b5706ea`. Elle correspond à `full-E7-42/checkpoint_last.pt`. Le manifeste historique du pilote E7-42 indique une autre version du code. Comparer chaque checkpoint à sa propre provenance. Le fichier `.gitattributes` préserve les fins de ligne de ces sources sur Windows et Linux.
- Colab est indépendant. Le propriétaire a communiqué les sorties de `colab-fixture-E7-2026` et `colab-pilot-E7-2026` sur T4. Le pilote réel a pris 27,79 s sur 10 000 lignes train et 1 024 de validation. Aucun accès au Drive ni résultat complet confirmé. La graine technique 2026 ne remplace aucune des graines 42, 73 et 101. Conserver les fichiers `artifacts/colab/` et les dossiers de runs séparés. Ne pas transférer de données ni lancer de service payant.
- Le test reste fermé. Aucune lecture de récompense Small, activation du replay réel ou commande de gel avant revue des six modèles et de leur validation. Décision du propriétaire, après la validation Big, conserver toutes les vidéos admissibles des 1 379 profils ayant au moins 20 actions, plafond 128 et horizon 20. On obtient 52 533 paires et 20 à 106 actions par profil. Les six modèles requis sont les paires E2 et E7 pour chacune des trois graines.
- Le propriétaire a demandé la première publication du code sur [GitHub](https://github.com/EZZHAR-Mohammed/RS). Préserver les fichiers locaux. L’autorisation porte sur cette publication initiale. Les modifications suivantes pourront être proposées par branche ou fork puis pull request avec l’accord du contributeur.

## Contrôles en lecture seule sur le PC d’origine

```powershell
# Depuis la racine du dépôt d’origine déjà vérifiée
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8='1'
git -c "safe.directory=$((Get-Location).Path.Replace('\','/'))" status --short --branch
Get-CimInstance Win32_Process | Where-Object {
  $_.Name -match 'python|ffmpeg|node' -and $_.CommandLine -match 'campaign.py|ai_engine.rec_lab.cli|films.py|ffmpeg|uvicorn|backend.app.worker|vite'
} | Select-Object ProcessId,ParentProcessId,CommandLine | Format-List
& $py scripts/after_campaign.py --check
Get-Content artifacts/campaign.json,artifacts/after_campaign.json
Get-FileHash artifacts/runs/full-E7-42/checkpoint_last.pt
Test-Path data/processed/real/frozen.json
foreach ($port in 5174,5173) {
  $url = "http://127.0.0.1:$port"
  try {
    Invoke-RestMethod "$url/health" -TimeoutSec 5
    Invoke-RestMethod "$url/api/v1/feed/options" -TimeoutSec 5
    (Invoke-RestMethod "$url/api/v1/videos" -TimeoutSec 5).Count
    (Invoke-RestMethod "$url/api/v1/evaluation/aggregates" -TimeoutSec 5).export_id
  } catch { Write-Warning "$url indisponible" }
}
```

Réel 5174 → 8002, fixture 5173 → 8000, PostgreSQL local 55432. Le service historique 8001 n’est pas utilisé. Si les ports sont libres, `& $py scripts/lab.py serve --real` et `& $py scripts/lab.py serve` permettent de démarrer les services dans deux terminaux. Ne pas relancer de serveur actif. Ne pas exécuter setup, pilot, acquisition ou préparation sur ce poste pour une simple vérification.

**Écart connu entre le disque et le serveur.** Au contrôle de 20 h 36, 5174 sert l’ancienne API sur 8002. Deux rapports seulement, `pilot-main` et `pilot-ablations`, et absence du champ `replay_contract` dans `/health`. Le contrôle automatique a refusé l’arrêt du processus Uvicorn. Les services existants ont été conservés. La commande `& $py scripts/lab.py check --real --e2e` a testé la version actuelle sur des ports temporaires et les a libérés. Au prochain démarrage ordinaire du serveur réel, vérifier les trois rapports dont `pilot-e0`, `replay=false` et `replay_contract=null`. Ne pas réentraîner E0 si seul le serveur est ancien.

## Première tâche à implémenter

1. Lire `ai_engine/rec_lab/evaluation/compare.py` pour la structure des exports par graine, `metrics.py` pour les indicateurs et `validation.py` pour la fonction `summarize`. Voir `configs/replay.yaml` et `configs/evaluation.yaml`. L’agrégation Big existante et le futur rapport de replay sont des objets distincts.
2. Commencer par un test avec trois petits exports synthétiques en répertoire temporaire, puis une fonction d’agrégation autonome. Entrées prévues par graine, `manifest.json`, `users.json`, empreintes et identifiants de politiques. Reconstituer les quatre politiques E2, E7, Popularity et Greedy dérivée du E2 correspondant. Aligner les profils par identifiant même si leur ordre change.
3. Vérifier les sommes de contrôle, les trois graines uniques 42, 73 et 101, le mode, le simulateur, le protocole, le masque, l’horizon, la référence et les paires. Refuser les mélanges de pilotes, d’essais Colab et de rapports incomplets. Tester notamment une graine dupliquée, un profil manquant, une référence incorrecte et un fichier modifié.
4. Calculer les écarts à E2 à graine et profil identiques. Pour chaque indicateur, moyenner les trois graines au sein du profil puis rééchantillonner les profils avec 1 000 tirages pour l’IC à 95 %. Reporter aussi l’écart-type entre graines. Distinguer zéro, absence de mesure et absence de support. Documenter les effectifs par métrique et le dénominateur de couverture du catalogue. Tester les chiffres attendus sur un exemple calculable à la main.
5. Brancher ensuite l’export, l’API et l’écran Résultats avec une provenance distincte de Big. Tester les états sans rapport et les comparaisons incompatibles. Réserver toute sortie scientifique réelle aux exécutions après gel. La première preuve attendue est une suite Pytest autonome, sans accès à Small réel, sans écriture dans les runs et sans entraînement.

## Livrables réutilisables

- [Fil réel](http://127.0.0.1:5174/feed) et [parcours de soutenance](demo.md). Le catalogue Commons de 14 films est converti, contrôlé et importé avec les crédits, 14 vignettes, quatre pistes audio et les vecteurs dans `artifacts/live`. Vérification seule par `& $py scripts/films.py --verify`. Le plafond autorisé de 1 Go de médias reste inchangé. Les utilisateurs de la fixture voient 12 animations.
- En Live, le pilote E7-42 est conditionné par les métadonnées des clips. Son transfert hors domaine reste expérimental. Aucun remplacement automatique par un run complet. Scores pré-action, alternatives, inspecteur, historique, pause, geste tactile, retour idempotent et suppression en cascade PostgreSQL testés. Voir [API.md](API.md) et [data_dictionary.md](data_dictionary.md).
- [Résultats](http://127.0.0.1:5174/results) sur validation Big. Les 12 exécutions de recherche ont leurs manifestes dans `artifacts/runs/pilot-*`. Rapports `artifacts/exports/pilot-main` et `pilot-ablations`. Contrôles GRU4Rec et SASRec dans `artifacts/sequential/pilot-e0`. Temps et dimensions dans `artifacts/forwards`. Les intervalles appariés du juge dans `artifacts/diagnostics/pilot-v1/readiness.json` incluent zéro. Voir [pilot.md](pilot.md).
- [Brouillon](paper/draft.pdf) de quatre pages inspectées et sources dans `docs/paper`. `scripts/paper.py` produit les mesures du pilote, le tableau E0, le graphique des écarts à CQL et les diagnostics du juge. Conserver le statut provisoire tant que les résultats complets, les limites, le format et les auteurs ne sont pas validés. Douze pages maximum.
- Simulation et [contrat du replay](API.md#contrat-du-replay) dans `backend/app/replay.py`, `backend/app/simulation.py`, `frontend/src/Simulation.tsx`. Tests positifs avec un masque fictif et refus HTTP 403 sur la vraie API. Le replay final n’a pas été lancé.
- Windows, Python 3.11, PyTorch CPU, Node 24, npm.cmd. La configuration des six services Compose a été analysée. L’exécution du moteur Docker et la CI distante restent à prouver.

## Contrôles sans relancer d’entraînement sur le PC d’origine

```powershell
& .\.venv\Scripts\ruff.exe check .
$env:FIXTURE_MODE='true'
& $py -m alembic -c backend/alembic.ini check
& $py -m pytest -q backend/tests/test_replay_gate.py backend/tests/test_app.py ai_engine/tests/test_after_campaign.py ai_engine/tests/test_protocol.py
$env:FIXTURE_MODE='false'
& $py -m pytest -q backend/tests/test_films.py
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
& $py scripts/lab.py check --real --e2e
```

Les suites complètes de fixture incluent des apprentissages synthétiques. Le parcours réel ci-dessus teste le lecteur et la recherche sur les artefacts existants. Il crée des sessions de test et des décisions de simulation dans PostgreSQL. Les tests de fermeture supposent le replay réel fermé. Dernier passage réussi de 31 tests Python ciblés, 4 tests PostgreSQL en mode réel, 5 tests Vitest, typage, build et 5 tests Edge. Journaux sous `artifacts/qa/*replay-guard.log`. Mettre à jour les preuves dans `docs/progress.md` après chaque incrément.

## Après la synthèse P7

- Pendant la pause, poursuivre P9–P11 avec les exports et tests de reproductibilité, la vérification du démarrage Compose si un moteur est disponible et la revue des comparaisons scientifiques. Vérifier les limites P1–P5 dans la checklist, dont la licence de redistribution, la datation des métadonnées et les budgets de comparaison.
- Si le propriétaire fournit des sorties Colab, commencer par leur provenance, leurs manifestes et leurs empreintes, sans écraser les runs locaux. Le temps du pilote ne permet pas de déduire la durée des six entraînements.
- Une fois les six entraînements complets compatibles disponibles, contrôler la validation Big `full-main`, les diagnostics `full-v1`, les ablations et la reproductibilité. Relire le protocole avant tout gel. Après les évaluations réelles seulement, compléter les tableaux, figures, limites, PDF et démonstration de soutenance. La liste complète reste dans `PROJECT_SPEC.md`.
