# Revue de la validation Big · 28 décembre 2026

**Mise à jour du 29 décembre.** Le [rapport des ablations sur Big](ablations_big.md) étend cette comparaison à E3, E6 et E8 aux trois graines. Les résultats initiaux restent disponibles sous `full-main`.

**AHSA-CQL classe légèrement mieux la vidéo observée que CQL sur les trois graines en NDCG@10.** Le gain relatif moyen est de 0,94 %. La proportion de vidéos retrouvées dans le top 10 augmente de 0,124 point de pourcentage en moyenne, avec un léger recul sur la graine 42. L’erreur de prédiction du visionnage diminue très peu. Le temps d’entraînement cumulé augmente de 41 %.

**La [variante sans terme direct d’exposition](#classement-sans-terme-direct-dexposition) perd cet avantage.** Son NDCG@10 se situe 0,53 % sous CQL et 1,45 % sous AHSA-CQL. Les trois graines donnent le même ordre de classement. La baisse de répétition en simulation s’accompagne donc d’un compromis sur la capacité à retrouver la prochaine vidéo observée.

Le propriétaire a demandé de garder **Small fermé jusqu’à la revue commune de Big**. Cette validation a servi à choisir les checkpoints. Elle ne permet pas de conclure à un gain de rétention, de diversité ou de satisfaction sur une séquence de recommandations. E7 combine l’exposition et une récompense modifiée. L’écart à E2 ne mesure donc pas à lui seul l’effet du partage hiérarchique.

## Lecture des résultats

Les six modèles ont appris sur les 9 248 492 interactions train de Big. La validation porte sur 1 156 061 interactions de 6 884 profils. Chaque politique classe la vidéo observée parmi 128 candidates, avec 127 autres vidéos du train et départage identique. Une valeur élevée est préférable pour le classement. Une erreur faible est préférable pour le ratio de visionnage normalisé.

| Politique | NDCG@10 | HR@10 | MAE | RMSE |
|---|---:|---:|---:|---:|
| Popularité | 0,043043 | 8,9203 % | — | — |
| Greedy | 0,060158 | 9,7826 % | 0,202700 | 0,249702 |
| CQL · E2 | 0,111303 | 21,3944 % | 0,202700 | 0,249702 |
| AHSA-CQL · E7 | 0,112348 | 21,5182 % | 0,202319 | 0,249533 |

Greedy et E2 utilisent la même tête de prédiction du visionnage. E2 classe les vidéos avec Q. La popularité ne prédit aucun ratio. HR et Recall coïncident ici car chaque panneau comporte une seule cible observée. Le NDCG donne davantage de poids aux premières positions.

| Écart E7 moins E2 | Graine 42 | Graine 73 | Graine 101 | Moyenne | IC apparié à 95 % | Écart-type des graines |
|---|---:|---:|---:|---:|---|---:|
| NDCG@10 | +0,000316 | +0,001712 | +0,001108 | +0,001045 | [+0,000928 à +0,001161] | 0,000700 |
| HR@10 en fraction | −0,000035 | +0,002134 | +0,001615 | +0,001238 | [+0,001048 à +0,001415] | 0,001132 |
| MAE | −0,000048 | −0,000975 | −0,000119 | −0,000381 | [−0,000397 à −0,000363] | 0,000516 |
| RMSE | −0,000010 | −0,000398 | −0,000099 | −0,000169 | [−0,000184 à −0,000153] | 0,000203 |

Chaque profil pèse autant. Les écarts sont calculés avant arrondi par graine et par profil, puis moyennés sur les trois graines. Le bootstrap rééchantillonne les profils 1 000 fois. Les intervalles sont descriptifs et conditionnels aux trois graines fixes. Ils ne couvrent pas toute l’incertitude liée à de nouveaux entraînements. Le [protocole](evaluation_protocol.md) détaille les calculs.

### Exposition et erreur de prédiction

Cette ventilation exploratoire donne à chaque **événement** le même poids. Elle compare la prédiction de base à la prédiction corrigée dans E7. Les groupes de délais et ceux de nouveauté sont deux découpages distincts. Le délai mesure le temps écoulé depuis la dernière racine partagée dans tout l’état disponible, soit jusqu’à **100 interactions passées**. Le module AHSA calcule quant à lui l’exposition sur les 20 dernières positions.

**Rectification du 29 décembre.** La description précédente indiquait 20 positions pour ce tableau. Le [code de validation](../ai_engine/rec_lab/evaluation/validation.py) utilise tout l’historique fourni par [Transitions.state](../ai_engine/rec_lab/data/batches.py). Avec la fenêtre de 20 positions des [diagnostics V2](tau_v2_results.md), 64 190 événements classés ici au-delà de 60 s n’ont plus de racine commune. Les deux fenêtres donnent 77 240 événements récents. Les chiffres publiés et les poids restent inchangés.

| Groupe | Événements | MAE de base | MAE corrigée |
|---|---:|---:|---:|
| Délai de 60 secondes au plus | 77 240 | 0,159557 | 0,157464 |
| Délai supérieur à 60 secondes | 611 017 | 0,170615 | 0,169921 |
| Aucune racine partagée | 467 804 | 0,211323 | 0,211323 |
| Vidéo vue au train | 1 075 147 | 0,178820 | 0,178382 |
| Vidéo absente du train | 80 914 | 0,286389 | 0,284971 |

La correction réduit davantage l’erreur sur les expositions rapprochées. Elle ne démontre pas un effet causal de fatigue. Les comparaisons E3, E6 et E8 sur le train complet sont désormais disponibles dans le rapport du 29 décembre.

## Classement sans terme direct d’exposition

L’[essai sur sessions simulées](contextual_validation.md#trajectoires-sans-terme-direct-dexposition) a motivé un contrôle sur la validation Big. La variante conserve les poids de E7 et classe les vidéos avec la composante état–vidéo de Q. L’entrée directe d’exposition du critique vaut zéro. Ce contrôle réutilise les historiques observés et les cibles de Big. Il ne fait intervenir ni trajectoires simulées ni juge. Le classement est évalué après examen des résultats initiaux, sur les données ayant servi à choisir les poids.

### Résultats du contrôle

| Mesure globale | CQL · E2 | AHSA-CQL · E7 | Variante | Variante − E2 | Variante − E7 |
|---|---:|---:|---:|---:|---:|
| NDCG@5 | 0,085135 | 0,086095 | 0,084535 | −0,000599 | −0,001560 |
| **NDCG@10** | **0,111303** | **0,112348** | **0,110715** | **−0,000588** | **−0,001633** |
| NDCG@20 | 0,140750 | 0,141699 | 0,140021 | −0,000729 | −0,001678 |
| HR@5 | 13,2426 % | 13,3403 % | 13,1483 % | −0,0943 pt | −0,1921 pt |
| HR@10 | 21,3944 % | 21,5182 % | 21,3027 % | −0,0918 pt | −0,2155 pt |
| HR@20 | 33,1194 % | 33,2014 % | 32,9709 % | −0,1486 pt | −0,2305 pt |

| NDCG@10 | Graine 42 | Graine 73 | Graine 101 | IC à 95 % de la moyenne des écarts |
|---|---:|---:|---:|---|
| Variante | 0,111680 | 0,107296 | 0,113169 | — |
| Variante − E2 | −0,000951 | −0,000513 | −0,000301 | [−0,000646 à −0,000528] |
| Variante − E7 | −0,001266 | −0,002225 | −0,001409 | [−0,001747 à −0,001513] |

Les écarts utilisent les valeurs avant arrondi. Le NDCG@10 de la variante baisse pour 4 016 profils face à E2, augmente pour 2 671 et reste identique à la précision retenue pour 197. Les intervalles rééchantillonnent les 6 884 profils 1 000 fois après moyenne sur les trois graines. Les résultats restent descriptifs, conditionnels aux poids retenus.

### Quand le terme d’exposition aide au classement

| Cible de validation | Événements | Profils | NDCG@10 E2 | NDCG@10 E7 | NDCG@10 variante |
|---|---:|---:|---:|---:|---:|
| Thème revu en 60 s | 77 240 | 5 584 | 0,171536 | 0,197036 | 0,167085 |
| Autres événements | 1 078 821 | 6 884 | 0,108396 | 0,107798 | 0,108031 |
| Vidéo vue au train | 1 075 147 | 6 884 | 0,119301 | 0,120340 | 0,118627 |
| Vidéo absente du train | 80 914 | 6 773 | 0,013405 | 0,013934 | 0,013457 |

Les deux premières lignes et les deux dernières constituent deux découpages distincts. Le premier identifie un thème revu si la vidéo cible partage une racine connue avec une des 20 actions précédentes dans les 60 dernières secondes. Les cas sans correspondance connue restent dans « Autres événements ». Le second indique si la vidéo cible figure au train. Chaque ligne donne le même poids aux profils ayant au moins une observation dans le groupe. Sur les vidéos absentes du train, l’intervalle de la différence variante − E2 inclut zéro [−0,000033 à +0,000142].

Les retours rapides à un même thème représentent **6,68 % des événements**. Ils expliquent le gain moyen de E7 face à E2 dans ce classement. Pour retrouver l’écart global, pondérer au sein de chaque profil et graine les écarts des deux groupes par leur fraction des événements du profil. Un groupe vide contribue zéro. Après moyenne, les retours rapides contribuent **+0,001605** et les autres événements **−0,000560**, soit **+0,001045** au total. La contribution des autres événements change de signe selon la graine.

E7 retrouve donc mieux certaines répétitions du journal. En simulation, il en génère aussi davantage. Le journal reflète les expositions historiques et les actions observées. Ce résultat ne permet pas de conclure que proposer davantage de répétitions améliore la satisfaction. La variante reste un diagnostic distinct. Conserver les six modèles et discuter de E8, E3 puis E6 avant toute modification du protocole final.

### Reproduire le contrôle de classement

Avec les six poids et `artifacts/exports/full-main/` déjà vérifiés, lancer les deux scripts depuis la racine avec un nom de sortie neuf. Le premier [calcule les rangs](../scripts/big_rank_probe.py) et le second [vérifie et compare les résultats](../scripts/summarize_rank_probe.py). Garder les numéros de profils et les traces hors Git.

```powershell
python -B scripts/big_rank_probe.py full-main e7-no-direct-reproduction
python -B scripts/summarize_rank_probe.py e7-no-direct-reproduction
```

Sur le PC d’origine, `artifacts/ranking_probes/e7-no-direct-v1/` contient les 32 partitions de rangs et les empreintes. Le dossier `summary/` contient `profiles.npz`, `results.csv`, `aggregate.json` et le manifeste. Le contrôle a pris 273,76 s sur CPU, puis 63,45 s pour la vérification et la synthèse. Les empreintes des candidats et des événements coïncident avec celles de `full-main`. Les 3 468 183 rangs E2 correspondent aux traces initiales. Les rangs E7 proviennent de ces mêmes traces, contrôlées par empreinte et appariées par graine, profil, position et vidéo. Le rapport de l’interface conserve les quatre politiques initiales.

## Contrôle du simulateur contextuel

Le juge prédit le retour des actions simulées indépendamment des critiques Q. On le compare à la moyenne du train par tranche de durée nominale. L’analyse par présence au train a été ajoutée après le contrôle global. Les valeurs sont des MAE par profil moyennées sur trois graines.

| Vidéos | Profils | Juge contextuel | Référence statique | IC à 95 % de l’écart juge moins référence |
|---|---:|---:|---:|---|
| Toutes | 6 884 | 0,22514 | 0,20988 | [+0,01429 à +0,01634] |
| Vues au train | 6 884 | 0,19333 | 0,20782 | [−0,01488 à −0,01408] |
| Absentes du train | 6 773 | 0,46469 | 0,22461 | [+0,23660 à +0,24419] |

Le juge a une erreur globale supérieure à la référence. Il prédit mieux les vidéos déjà présentes au train, qui constituent le catalogue du simulateur, et beaucoup moins bien les nouvelles. La simulation reste exploratoire. Toute comparaison d’engagement avec retours observés doit attendre la revue et une autorisation d’ouverture de Small. Seuls les identifiants, les horodatages et la popularité train ont servi au décompte du support de Small.

## Provenance et durée

Archive locale `colab-artifacts-20261228T182640Z-1-001.zip`, SHA-256 `6c184392919116a706cedd5d7c9ad6a315dabb877b9e0770b56c732635c2bf13`. L’import vérifie les 69 entrées, les CRC, les 64 partitions train et validation, la configuration, le catalogue et les sources, adaptations CUDA du générateur Colab comprises. Les différences de manifestes tiennent à la licence renseignée sur Colab, à l’empreinte locale des titres et aux fins de ligne. La copie d’origine `manifest.colab.json` reste intacte. Le manifeste local conserve les empreintes d’origine sous `origin`. Les poids sont réservés à l’évaluation et à l’inférence. La reprise CUDA n’a pas été testée.

| Graine | CQL sur T4 (s) | AHSA-CQL sur T4 (s) | CQL CPU p50 / p95 (ms) | AHSA-CQL CPU p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| 42 | 4 008,64 | 5 602,15 | 5,69 / 9,10 | 6,45 / 9,22 |
| 73 | 3 967,26 | 5 626,08 | 5,63 / 9,39 | 6,94 / 10,82 |
| 101 | 4 001,97 | 5 653,56 | 5,14 / 7,55 | 6,54 / 9,31 |

Les six entraînements cumulent 28 859,66 secondes sur Tesla T4. Les passages CPU locaux mesurent un état fixe et 128 candidats, 40 répétitions après le premier passage, hors requête HTTP. La validation complète sur CPU a pris 957,96 secondes.

## Vérifier sur le PC d’origine

Depuis la racine avec l’environnement Python activé, lancer `python scripts/review_big.py` pour contrôler les six poids, les empreintes de l’export, les 13 872 732 traces, les 234 moyennes par graine et les 78 agrégats avec intervalles et dispersions. Ce contrôle lit les fichiers de validation sans relancer le calcul de scores. Pour consulter l’interface, lancer `python scripts/lab.py serve --real` si nécessaire puis ouvrir [Résultats](http://127.0.0.1:5174/results) et choisir `full-main`.

- Les checkpoints et manifestes sont dans `artifacts/runs/colab-full-{E2,E7}-{42,73,101}/`. Les passages CPU sont dans `artifacts/forwards/<run>/summary.json`.
- Le dossier `artifacts/exports/full-main/` contient le manifeste, `results.csv`, `results.json`, `aggregate.json`, `validation.json`, `users.json` et `traces.jsonl`. Empreinte du protocole Big `48bad50e8b14ae7319cc7731083e8247077b8154202b2e8e3bc328fce5895d88`.
- Les diagnostics se trouvent dans `artifacts/diagnostics/full-v1/readiness.json` et `catalogue.json`.
- Dans pgAdmin sur le PC d’origine, ouvrir le serveur local du port `55432`, base `postgres`, schéma `public`. Les tables `training_runs`, `training_metrics`, `checkpoints`, `evaluation_runs` et `evaluation_results` indexent les résultats. Les fichiers volumineux restent sur disque.

### Reproduire sur une copie préparée sans export existant

Il faut disposer des données préparées compatibles et de l’archive vérifiée. Les scripts refusent les collisions. Les identifiants `full-main` et `full-v1` sont déjà utilisés sur le poste d’origine. Les commandes ci-dessous documentent la reproduction sous PowerShell avec l’environnement activé. Sous Linux, utiliser un tableau Bash et `export FIXTURE_MODE=false`.

```powershell
$runs = 'colab-full-E2-42 colab-full-E7-42 colab-full-E2-73 colab-full-E7-73 colab-full-E2-101 colab-full-E7-101'.Split(' ')
python scripts/import_colab.py colab-artifacts-20261228T182640Z-1-001.zip
python -m ai_engine.rec_lab.cli inspect --real --runs $runs
python -m ai_engine.rec_lab.cli readiness --real --runs colab-full-E2-42 colab-full-E2-73 colab-full-E2-101 --output full-v1
python scripts/judge_support.py
python -m ai_engine.rec_lab.cli validate --real --runs $runs --output full-main
python scripts/review_big.py
$env:FIXTURE_MODE='false'
python -m backend.app.index
```

### Consultation dans pgAdmin

Sur la base existante, cette requête en lecture seule sélectionne 42 des 234 résultats de `full-main`. Elle fonctionne sans réimportation ni nouvelle validation.

```sql
SELECT e.seed, r.group_key, r.metric_name, r.metric_value, r.lower_ci, r.upper_ci, r.n
FROM public.evaluation_runs AS e
JOIN public.evaluation_results AS r ON r.evaluation_run_id = e.id
WHERE e.config->>'export_id' = 'full-main'
  AND r.metric_name IN ('NDCG@10', 'HR@10', 'MAE', 'delta_NDCG@10')
ORDER BY e.seed, r.metric_name, r.group_key;
```
