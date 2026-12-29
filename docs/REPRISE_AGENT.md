# RecLab AI · reprise du 29 décembre 2026

**P7 · PASS pour le protocole retenu.** Le propriétaire a autorisé la première lecture des retours après le [gel v0.4](gel_replay.md). Le [bilan Small](resultats_small.md) fait foi. Les trois graines, quatre politiques, 1 379 profils et 330 960 décisions sont vérifiés. Compromis E7 contre E2 avec +0,358 % de visionnage historique brut, −1,265 % d’ILD et +10,48 points de répétition. Les mentions de fermeture antérieures à l’ouverture sont historiques. Aucun entraînement, nouveau gel ou nouveau replay. Small ne peut plus être considéré comme inédit.

**Remise universitaire du 29 décembre 2026.** L’[article de neuf pages](paper/article.pdf) fait office de rapport. Mohammed EZZHAR et Oussama EZZAHRI ont indiqué la FST de Marrakech, Université Cadi Ayyad. Les [sources et commandes](paper/README.md), la [synthèse en français](memoire.pdf), les [diapositives](soutenance.pdf) et le [parcours de démonstration](demo.md) accompagnent le rapport. La commande `python scripts/verify_submission.py` contrôle les agrégats seuls sur le dépôt public ou les agrégats et les poids dans le ZIP académique. Pour le service complet sur ce PC, utiliser `python scripts/lab.py serve --real --final`. Vérifier Docker sur un poste équipé.

Lire [AGENTS.md](../AGENTS.md), [PROJECT_SPEC.md](../PROJECT_SPEC.md) et ce document en entier. Consulter ensuite le [rapport Big](big_validation.md), le [protocole](evaluation_protocol.md), les [décisions en vigueur](decisions.md) et la [checklist P0–P11](progress.md#audit-initial-et-checklist). Les relais datés du 22 décembre et les anciennes entrées du journal sont historiques. Le [message à copier](PROMPT_REPRISE.md) suffit pour ouvrir la conversation suivante.

## Choisir la bonne copie

| Situation | Marche à suivre |
|---|---|
| PC d’origine avec le travail en cours | Préserver les artefacts de recherche. Contrôler la branche, le statut Git et les fichiers du gel avant tout changement. |
| ZIP académique | Extraire le dossier RecLab-AI et ouvrir Resultats.html. Les poids retenus et les résultats agrégés y sont fournis, sans données individuelles. Les anciennes archives de reprise sont historiques. |
| Clone GitHub seul | La branche main intègre le rapport et les résultats agrégés. Vérifier la présence de docs/paper/article.pdf et scripts/verify_submission.py. Le commit historique e976d9e est antérieur à ces travaux. |

La copie actuelle doit inclure `docs/gel_replay.md`, `ai_engine/tests/test_replay_plan.py`, `ai_engine/rec_lab/evaluation/replay_summary.py`, `docs/audit_scientifique.md`, `docs/tau_separation.md`, `scripts/tau_v2_separation.py`, `scripts/review_tau_separation.py`, `scripts/replicate_half_exposure.py`, `scripts/review_half_replication.py`, `ai_engine/tests/test_tau_separation.py`, `docs/tau_v2_results.md`, `scripts/receive_tau_v2.py`, `scripts/review_tau_v2.py`, `scripts/probe_tau_v2_profile.py`, `scripts/tau_v2_within_category.py`, `ai_engine/tests/test_receive_tau_v2.py`, `notebooks/RecLab_Tau_V2_42_Colab.ipynb`, `docs/colab_tau_v2.md`, `scripts/colab_tau_v2.py`, `scripts/build_colab_tau_v2.py`, `scripts/colab_tau_v2_notebook.txt`, `ai_engine/tests/test_colab_tau_v2.py`, `docs/tau_sensitivity.md`, `scripts/tau_sensitivity.py`, `scripts/tau_offset_sources.py`, `scripts/review_tau_sensitivity.py`, `ai_engine/tests/test_tau_sensitivity.py`, `docs/tau_validation.md`, `scripts/review_colab_tau.py`, `scripts/probe_tau_offset.py`, `notebooks/RecLab_Tau_42_Colab.ipynb`, `docs/colab_tau.md`, `docs/tau_pilot.md`, `docs/exposure_diagnostic.md`, `docs/ablations_big.md`, `docs/big_validation.md`, `docs/contextual_validation.md`, les modules `contextual.py`, `context_contract.py`, `context_summary.py` et `replay_summary.py` dans `ai_engine/rec_lab/evaluation/`, les scripts `tau_pilot.py`, `evaluate_tau_pilot.py`, `review_tau_pilot.py`, `exposure_{train,levels,lags,tau}.py`, `review_exposure.py`, `import_ablations.py`, `ablation_ranks.py`, `ablation_context.py`, `ablation_report.py`, `review_ablations.py`, `import_colab.py`, `judge_support.py`, `review_big.py`, `context_probe.py`, `context_rollout_probe.py`, `big_rank_probe.py`, `summarize_rank_probe.py` et leurs tests. Les changements touchent aussi la CLI, la validation, l’API, l’interface et leurs tests. Un simple `git diff` omet les fichiers non suivis. Préserver l’ensemble. Le propriétaire a autorisé la publication du projet pour cette remise.

## Revue de Big

**Dernier constat** · À catégorie identique, les différences entre profils représentent 0,0204 % de la variance totale du logarithme des temps. Les corrections de centrage testées augmentent la MSE globale. Le contrôle du score E7 sur 768 profils distincts du premier pilote réduit les répétitions simulées de 9,76 points au prix de 0,81 % en NDCG@10. Le résultat reste exploratoire. Aucun remplacement de la tête E7 par V2 dans Q.

**Bilan V2** · V2 réduit la MSE sur les événements de validation de 0,445 % face à 30 s fixes et de 0,235 % face au témoin par catégorie, graine 42. Le résultat dépend du délai et 96,63 % des couples actifs restent sur une borne. Distinguer ce gain prédictif de l’effet propre du profil et de la répétition dans Q. Les diagnostics complémentaires portent sur les mêmes poids après sélection. Le remplacement du profil courant par un profil moyen uniquement dans τ laisse la MSE pratiquement inchangée. Les différences entre moyennes de catégories représentent 99,9617 % de la variance de log(τ) sur les couples actifs.

**Sensibilité avant V2** · V1 est pratiquement identique à 15 s fixes. La constante de position et l’historique long contribuent au décalage. La limitation progressive déplace la médiane à 34 s. Face à 30 s fixes, le faible écart de MSE dépend de la pondération. Le centrage sur le train augmente la MSE malgré une meilleure MAE. Les comparaisons ne démontrent aucun gain robuste de la personnalisation de τ. Lire les deux pondérations et les limites dans le [rapport](tau_sensitivity.md).

**Contrôle initial de τ v1** · Sur la graine 42, exempter la base de la décroissance AdamW porte celle-ci à 97,87 s mais 99,9903 % des couples actifs restent au minimum et la MAE n’améliore pas E7. Le décalage commun `user(z)` est le terme dominant du blocage. Les contrôles à poids fixés restent exploratoires. L’archive n’ajoute aucune politique CQL.

**Pilote précédent** · Le [pilote de τ](tau_pilot.md) est terminé. Six entraînements courts séparés ont comparé les deux réglages d’AdamW. Aucune des deux conditions n’atteint les bornes de τ dans ce budget. Le coefficient 0,5 sur le score d’exposition réduit les répétitions de E7 à une et deux positions sur 384 profils. Il coûte 0,73 % en NDCG@10 et laisse 9,14 points de répétition immédiate en plus face à E2. Les quinze références restent inchangées.

**Diagnostic initial** · E7 et E6 ont des temps de récupération au minimum de 15 secondes sur tous les nœuds actifs aux graines 42 et 101 de Big validation. E7 à la graine 73 est sur une borne dans 92,06 % des cas. La prédiction du thème récent est récompensée par le terme conservateur sur l’échantillon du train. L’essai sans dernière exposition dans Q déplace une partie des répétitions à distance deux. Voir les [limites et le contrôle proposé](exposure_diagnostic.md). Aucun changement de politique appliqué.

Le [rapport du 29 décembre](ablations_big.md) compare E2, E3, E6, E7 et E8 sur les mêmes 6 884 profils et trois graines. Avec historique, E3 répète le moins les thèmes (14,97 %), devant E2 (15,19 %). E8 est premier en NDCG@10 (0,112367) et répète le plus (34,25 %). E7 répète à 34,15 %, une baisse de 0,098 point face à E8. Aucun gain net du partage hiérarchique face à E6 sur le classement global ou la répétition. La [simulation initiale](contextual_validation.md) reste consultable.

**Diagnostic complémentaire terminé.** Sur les [trajectoires recalculées](contextual_validation.md#trajectoires-sans-terme-direct-dexposition), l’essai sans terme direct d’exposition atteint 14,22 % de répétition et 0,91635 d’ILD avec historique. Chaque décision change l’état suivant. Le visionnage prédit passe de 0,35562 pour E7 à 0,35361 pour l’essai. Ces résultats post hoc ne décrivent ni une ablation entraînée ni un gain de rétention. Le [classement de la variante sur Big](big_validation.md#classement-sans-terme-direct-dexposition) est également vérifié. Son NDCG@10 de 0,110715 se situe 0,53 % sous E2 et 1,45 % sous E7. Les 77 240 événements avec un thème revu en 60 secondes expliquent l’avantage global de E7 face à E2 sur les actions observées. Ne pas recalculer ces expériences pour une simple reprise.

Le ZIP privé `RecLab-Ablations-09-sur-09-3e89df27d350.zip` et les neuf manifestes d’origine ont été contrôlés le 29 décembre. Le [rapport](ablations_big.md) conserve l’empreinte locale, les durées, les limites et les commandes. L’index est interne au ZIP. Ne pas le confondre avec le ZIP de reprise ou les [six modèles initiaux](big_validation.md).

1. **Classement.** Sur 6 884 profils, 1 156 061 événements de validation et 128 candidats, le NDCG@10 moyen passe de 0,111303 pour E2 à 0,112348 pour E7. Le gain de 0,94 % est présent aux trois graines. Le HR@10 recule légèrement à la graine 42. Big a servi à sélectionner les poids. Les intervalles sont descriptifs à graines fixes.
2. **Coût et attribution.** E7 demande environ 41 % de temps d’entraînement supplémentaire face à E2. Les neuf entraînements E3, E6 et E8 ont pris au total 12 h 44 min 45 s. E1, E4, E5, GRU4Rec et SASRec restent au budget du [pilote](pilot.md).
3. **Simulateur.** La MAE globale du juge est de 0,22514 contre 0,20988 pour la référence statique. L’erreur est plus faible sur les vidéos vues au train et beaucoup plus élevée sur les nouvelles. Cette ventilation est post hoc. Les simulations contextuelles sont exploratoires. Les résultats Big ne démontrent pas un gain de rétention ou de diversité.

### Décision appliquée

- La [règle de lecture conjointe](evaluation_protocol.md#analyse-appariée-et-règle-de-lecture-à-valider) a été appliquée. Maintenir `REPLAY_UNLOCKED` désactivé.

- Conserver le [bilan de séparation](tau_separation.md), les quinze politiques et les trois têtes V2. Le diagnostic d’exposition à 0,5 reste hors replay.

- Revoir le gain de classement de E7 face à E2, le compromis de E3, le faible effet de la pénalité (E7 face à E8) et le partage parent–enfant (E7 face à E6). Les résultats de E8 face à E3 diffèrent selon la répétition d’un thème dans les 60 secondes. Garder les quinze poids. Distinguer les variantes entraînées du diagnostic post hoc.
- Le périmètre fixé comprend E2 et E7 sur trois graines, Greedy et Popularity. Ne pas y substituer une variante issue des diagnostics de Big.
- Consigner toute nouvelle décision et sa date dans [decisions.md](decisions.md). Ne plus sélectionner ou optimiser sur ces observations.

Le support vérifié lors du gel comprend 1 379 profils et 52 533 paires après la validation Big. Chaque profil a 20 à 106 vidéos admissibles, avec plafond de 128 et horizon de 20 décisions sans remplacement. Les critères principaux retenus sont le ratio brut moyen et la diversité ILD. Les résultats sont fournis dans le [CSV agrégé](paper/small_metrics.csv) et le rapport.

## Contrôles locaux

Sur le PC d’origine, depuis la racine sous PowerShell. Les commandes suivantes n’entraînent rien. Ne pas afficher le contenu de `.local/reclab.env`.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
git -c "safe.directory=$((Get-Location).Path.Replace('\','/'))" status --short --branch
& $py -B scripts/after_campaign.py --check
& $py -B -m ai_engine.rec_lab.cli review-replay --real
& $py -B scripts/review_final.py
Get-FileHash artifacts/runs/full-E7-42/checkpoint_last.pt
Get-FileHash data/processed/real/frozen.json
(Get-ChildItem artifacts/runs -Directory -Filter 'colab-full-*').Name
```

Résultats attendus au relais, `paused full-E7-42 0 / 6` pour la campagne CPU, suivi `interrupted`, quinze répertoires Colab. La commande de revue renvoie `frozen_file_present=true` et `small_checked=false`. Comparer le SHA-256 de `data/processed/real/frozen.json` à `7253ab471dd4c20f59699dbcb1b52494ab4c01cce2518031b836138cc3f396c1`. En cas d’écart, préserver les fichiers et diagnostiquer la divergence sans recréer le gel. Aucun accès aux retours de test.

Lire `& $py -B scripts/review_tau_pilot.py tau-decay-v1` sur le PC d’origine pour vérifier le pilote sans entraînement. Attendu, 384 profils, 68 166 événements, 136 intervalles et 3 600 décisions contrôlées. Ne pas relancer les six essais à la reprise.

Pour vérifier les diagnostics déjà produits, utiliser `& $py -B scripts/review_exposure.py`. Attendu, 960 actions et 51 intervalles vérifiés. Consulter [le rapport](exposure_diagnostic.md) pour les limites. Éviter de recalculer les diagnostics à la reprise.

Pour le contrôle des ablations, utiliser `& $py -B scripts/review_ablations.py`. Attendu sur le PC d’origine, 1 156 061 événements, 6 884 profils, 77 240 réexpositions, 84 intervalles globaux, 40 par groupe, 144 sessions vérifiées, 2 880 décisions et 90 intervalles simulés.

La commande suivante relit environ 2 Go de traces de la validation Big initiale. Elle contrôle les poids, les empreintes et les statistiques par profil sans lire les retours Small.

```powershell
& $py -B scripts/review_big.py
```

Attendu en fin de sortie, 13 872 732 traces, 6 884 profils, 234 moyennes par graine au total et 78 agrégats. En cas d’échec, commencer par vérifier la copie des sources et des artefacts. Le contrôle compare les empreintes de `validation.py` et `metrics.py` à celles de l’export. Modifier les manifestes pour contourner l’échec invaliderait la preuve.

### Services et pgAdmin

```powershell
$url = 'http://127.0.0.1:5174'
Invoke-RestMethod "$url/health" -TimeoutSec 5 | Select-Object mode,dataset_ready,worker,replay,replay_contract
(Invoke-RestMethod "$url/api/v1/evaluation/aggregates" -TimeoutSec 20).export_id
(Invoke-RestMethod "$url/api/v1/evaluation/readiness" -TimeoutSec 10).id
(Invoke-RestMethod "$url/api/v1/evaluation/contextual" -TimeoutSec 20).export_id
(Invoke-RestMethod "$url/api/v1/evaluation/replay" -TimeoutSec 5).Count
```

Le 29 décembre, le service de validation Big sur 5174 répond en mode `real`, avec `replay=false`, `replay_contract=null` et zéro synthèse de replay. Les rapports sont `full-ablations`, `full-main`, `pilot-main`, `pilot-e0` et `pilot-ablations`. Les diagnostics sont `full-v1` et `pilot-v1`. En simulation, `colab-v1` contient 72 mesures et `full-ablations` en contient 90. Ouvrir [Résultats](http://127.0.0.1:5174/results), sélectionner `full-ablations` puis `NDCG@10` et ouvrir « Écarts entre variantes ».

La fermeture du serveur n’efface pas les résultats. Si la consultation est nécessaire et les ports 5174 et 8002 sont libres, lancer `& $py scripts/lab.py serve --real` dans un terminal dédié. La fixture utilise 5173 et 8000. Le serveur PostgreSQL dédié se trouve sur `127.0.0.1:55432`, base `postgres`, schéma `public`. La [requête pgAdmin](big_validation.md#consultation-dans-pgadmin) permet de vérifier un sous-ensemble des résultats. Le projet utilise 12 évaluations et 234 lignes de métriques pour `full-main`. Les [résultats des ablations](ablations_big.md#consulter-et-reproduire) occupent 15 évaluations et 162 lignes supplémentaires pour le classement.

## Artefacts à préserver

Sur le PC d’origine, conserver aussi `data/processed/real/frozen.json` et `artifacts/handoff/gel-prive-v04-20261229.zip`. Ces fichiers ne figurent pas dans le ZIP de code. Voir les [empreintes et précautions](gel_replay.md).

| Élément | Emplacement et précautions |
|---|---|
| Entraînements sur Tesla T4 | Quinze dossiers `artifacts/runs/colab-full-{E2,E3,E6,E7,E8}-{42,73,101}/`. Conserver `manifest.colab.json`, `manifest.json`, `checkpoint_best.pt` et `checkpoint_last.pt`. Import déjà effectué pour inférence et évaluation. La reprise CUDA n’a pas été testée. La graine technique 2026 reste séparée. |
| Comparaison des cinq variantes | `artifacts/ablation_ranks/full-ablations-v1/`, `artifacts/exports/full-ablations/` et `artifacts/contextual/full-ablations/` avec son dossier `summary/`. Le répertoire de rangs sans suffixe `-v1` est un essai interrompu. |
| Exposition | `artifacts/exposure_probes/{training-signal-v1,fixed-warm-v1,lag-warm-v1,tau-val-v1}/`. Préserver les traces, protocoles, synthèses et manifestes. |
| Pilote de τ | `artifacts/tau_pilots/tau-decay-v1/` et `artifacts/tau_evaluations/tau-decay-v1/`. Sorties isolées des quinze références et du service Live. |
| Contrôle de τ v1 | Conserver le ZIP privé `tau-v1-20261229T150459Z-1-001.zip` et `artifacts/tau_audits/colab-tau-E7-42-v1/`. Lire `report.json`, `manifest.json` et `source/epochs.json`. Diagnostic complémentaire dans `artifacts/tau_audits/colab-tau-E7-42-v1-offset/report.json`. Aucun import par les outils des campagnes précédentes. |
| Personnalisation de τ | `artifacts/tau_audits/tau-sensitivity-42-v1/`. Consulter `report.json` et `offset_sources.json`. Vérification sur les traces privées par `python -B scripts/review_tau_sensitivity.py --verify`. Le fichier `summary.json` est intermédiaire. |
| Pilote τ V2 | Conserver `tau-v2-20261229T165306Z-1-001.zip` et `artifacts/tau_audits/colab-tau-42-v2/`. Lire `report.json`, `validation.json`, `mean_profile.json` et `mean_profile_full.json`. Vérification du rapport principal par `python -B scripts/review_tau_v2.py --verify`. Ne pas passer par les importeurs CQL. |
| Séparation et répétitions | Lire les deux fichiers `report.json` sous `artifacts/tau_audits/tau-separation-42-v3/` et `artifacts/tau_evaluations/half-confirm-768-v1/`. Vérification par `python -B scripts/review_tau_separation.py --verify` et `python -B scripts/review_half_replication.py`. Les deux premiers essais de séparation sont incomplets. |
| Replay final | Conserver les dossiers privés `artifacts/exports/small-v04-{42,73,101}`, `artifacts/replays/small-v04` et le gel. Empreintes complètes dans le [rapport](resultats_small.md). La synthèse est lue depuis les fichiers par l’API. Les choix individuels de Small ne sont pas indexés dans PostgreSQL. |
| Résultats P7 | `artifacts/exports/full-main/` contient le manifeste, les tableaux, les résultats par profil et les traces. `artifacts/diagnostics/full-v1/` contient `readiness.json` et `catalogue.json`. Les latences mesurées sont dans `artifacts/forwards/<run>/summary.json`. Les commandes de reproduction du rapport concernent une autre copie préparée sans exports existants. |
| Simulation sur Big | `artifacts/contextual/colab-v1/` et son fichier `exposure_probe.json` décrivent les résultats initiaux et les choix à historique fixé. `artifacts/contextual_probes/e7-no-direct-v1/` conserve les trajectoires modifiées, les mesures par profil, `aggregate.json`, `results.csv`, `protocol.json` et `manifest.json`. Ce diagnostic est consultable dans le rapport local. |
| Classement de la variante | `artifacts/ranking_probes/e7-no-direct-v1/` et `summary/aggregate.json`, `summary/results.csv`, `summary/profiles.npz`. Les contrôles reproduisent les 3 468 183 rangs E2 de `full-main`. Les fichiers sont distincts de l’export d’origine et de la simulation. |
| Campagne CPU | Depuis le 22 décembre à 20 h 17, conserver `artifacts/runs/full-E7-42/`, son `cancel.flag`, ses journaux et son dernier checkpoint. SHA-256 `30b2497966eb92f3986dc204cdd6f33f7aed6441fc446d24ea91097f984d209f`. L’état sauvegardé est à 2 879 456 événements dans AHSA, époque 1. Le journal le dépasse de 57 521 événements. Aucune reprise de la campagne ni de son suivi sans nouvelle demande. |
| Provenance | Préserver `ai_engine/rec_lab/{training,models,data}/`, `reward.py`, `common.py`, `configs/full.yaml`, les partitions et leurs fins de ligne. Signature des 14 sources de la campagne CPU en pause, `5f8dabc131f8c96a9044e6fd936a4cabe7753cb6ded4fa652b75d7319b5706ea`. Les empreintes Colab tiennent compte des adaptations CUDA. |
| Démonstration Live | Les 14 films Commons et le pilote `pilot-E7-42` sont séparés de la recherche. Aucun basculement automatique vers Colab. Voir le [parcours de démonstration](demo.md), le [contrat HTTP](API.md) et le [dictionnaire SQL](data_dictionary.md). |

Ne pas relancer l’acquisition, la préparation, l’import Colab, `setup`, `pilot` ou la validation pour une simple reprise. Ne pas lancer `freeze`, `evaluate --real`, activer `REPLAY_UNLOCKED` ou interroger des retours de test. Le rapport Big utilise uniquement la partition `val`. Le test Big reste réservé. Le test Small a été consulté.

## Sur un clone neuf

Le dépôt de code exclut les données brutes, les traces par profil, les secrets, les médias et les poids. L’archive académique ajoute une sélection explicite d’agrégats et les 15 meilleurs checkpoints, avec manifestes. Le [rapport des ablations](ablations_big.md) et les rapports [de classement](big_validation.md) et [de simulation](contextual_validation.md) contiennent les mesures agrégées nécessaires à la discussion. Les signaler comme mesures du poste d’origine. Les deux ZIP Colab des entraînements restent privés sur le PC d’origine.

Pour contrôler le code, suivre [l’installation Python du README](../README.md#installation-locale) avec Python 3.11, PyTorch CPU et `requirements.lock`. S’arrêter avant `scripts/lab.py setup`. Depuis la racine avec l’environnement activé, ces contrôles ne nécessitent ni PostgreSQL ni poids ni entraînement.

```shell
python -m ruff check .
python -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_after_campaign.py ai_engine/tests/test_protocol.py ai_engine/tests/test_replay_summary.py ai_engine/tests/test_replay_plan.py ai_engine/tests/test_colab_eval.py ai_engine/tests/test_colab_ablations.py ai_engine/tests/test_contextual.py ai_engine/tests/test_context_rollout_probe.py ai_engine/tests/test_big_rank_probe.py ai_engine/tests/test_ablations.py ai_engine/tests/test_exposure_probes.py ai_engine/tests/test_tau_pilot.py ai_engine/tests/test_colab_tau.py ai_engine/tests/test_review_colab_tau.py ai_engine/tests/test_tau_sensitivity.py ai_engine/tests/test_colab_tau_v2.py ai_engine/tests/test_receive_tau_v2.py ai_engine/tests/test_tau_separation.py -k "not test_judge_compares_fitted_static_reference and not shared_validation and not batched_policy and not rank_probe_fixture and not fixture_ranks_and_trajectories and not tau_fixture_reload and not colab_tau_fixture"
```

Les onze tests exclus nécessitent les données ou poids de la fixture. Sur un clone incomplet, récupérer d’abord la version P7 auprès du propriétaire. N’utiliser aucune donnée privée sans autorisation. Une copie ZIP ouverte dans un dossier neuf ne contient pas l’historique Git.

## Contrôles complémentaires et suite

Ces commandes concernent le PC équipé de PostgreSQL, de la fixture et des artefacts réels. Les tests créent des sessions et des décisions temporaires. Ils ne font pas partie des contrôles en lecture seule.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:FIXTURE_MODE = 'true'
& $py -m alembic -c backend/alembic.ini check
& $py -m pytest -q backend/tests/test_replay_gate.py backend/tests/test_app.py ai_engine/tests/test_after_campaign.py ai_engine/tests/test_protocol.py ai_engine/tests/test_replay_summary.py ai_engine/tests/test_colab_eval.py ai_engine/tests/test_contextual.py ai_engine/tests/test_context_rollout_probe.py ai_engine/tests/test_big_rank_probe.py backend/tests/test_contextual_report.py
$env:FIXTURE_MODE = 'false'
& $py -m pytest -q backend/tests/test_films.py
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
& $py scripts/lab.py check --real --e2e
```

Les [vérifications du 29 décembre](progress.md) incluent les tests ciblés des ablations et le parcours Edge sur Big. Captures du dernier contrôle dans `artifacts/qa/real-ablations/`. Les [preuves du 28 décembre](progress.md) couvrent 59 tests Python ciblés en mode fixture, 4 tests PostgreSQL en mode réel, 7 tests Vitest, le typage, la compilation et 5 parcours Edge. Les captures sont dans `artifacts/qa/real`. La suite complète de tests peut entraîner des modèles synthétiques.

La version de référence est [article.tex](paper/article.tex). Le brouillon et le générateur du pilote restent historiques. Après contrôle local des exports, `python -B scripts/final_tables.py` régénère les mesures et la figure, `tectonic docs/paper/article.tex` compile l’article et `node frontend/scripts/render-defense.mjs` génère les deux PDF français à partir des sources. P10 et P11 restent partiels tant que la reproductibilité sur un poste neuf et la validation éditoriale restent ouvertes.
