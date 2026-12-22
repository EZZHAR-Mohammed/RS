# Pilote CPU sur KuaiRec 2.0

Le 22 décembre 2026, douze entraînements courts et six contrôles supervisés ont produit des checkpoints rechargeables. Cette étape explore des hypothèses sur **Big validation**, déjà utilisée pour sélectionner les poids. Elle ne fournit aucune estimation sur un test indépendant.

## Résultats principaux

Chaque profil contribue à poids égal. La MAE et la RMSE portent sur la prédiction du Watch Ratio normalisé de l’action observée. Le classement porte sur la prochaine vidéo parmi 128 candidates. Les chiffres viennent de `artifacts/exports/pilot-main/aggregate.json`.

| Politique | MAE ↓ | RMSE ↓ | HR@10 ↑ | NDCG@10 ↑ |
|---|---:|---:|---:|---:|
| Popularity | indisponible | indisponible | 0,07233 | 0,03780 |
| Greedy | 0,23593 | 0,27342 | 0,06073 | 0,02975 |
| E2 CQL | 0,23593 | 0,27342 | 0,07746 | 0,03327 |
| E7 AHSA-CQL | 0,23439 | 0,27243 | 0,07494 | 0,03232 |

E2 et Greedy utilisent la même tête de prédiction de base. Le premier classe selon Q et le second selon cette prédiction. Pour E7, la prédiction de visionnage tient compte de l’exposition. La valeur Q n’est jamais interprétée comme un ratio.

L’écart E7 moins E2 est de **−0,00154** en MAE, avec un intervalle bootstrap descriptif à 95 % de [−0,00328, −0,00028]. En NDCG@10, l’écart atteint **−0,00095**, avec un intervalle de [−0,00249, 0,00035]. La variabilité entre graines reste importante, avec des écarts-types du NDCG@10 de 0,00851 pour E2 et 0,00706 pour E7. Le pilote ne démontre aucun avantage de classement. Popularity a la plus grande moyenne de NDCG@10 dans cette comparaison. La diversité des trajectoires et l’engagement à horizon 20 restent à évaluer.

## Contrôles séquentiels supervisés E0

Dans `artifacts/sequential/pilot-e0`, les adaptations de GRU4Rec (GRU simple) et SASRec (deux couches d’attention causale à deux têtes) utilisent les mêmes caractéristiques candidates et le même échantillon que `pilot-main`. La procédure vérifie les empreintes du panneau de 128 candidats et de la validation, les six jeux de poids et les 36 mesures. Les six essais ont pris 103,99 s cumulées en incluant les contrôles de recharge.

|Contrôle|HR@10|NDCG@10|Écart à E2 en NDCG@10|IC apparié à 95 % de l’écart|
|---|---:|---:|---:|---|
|GRU4Rec adapté|0,11386|0,05219|+0,01892|[0,01194 à 0,02614]|
|SASRec adapté|0,11137|0,04845|+0,01518|[0,00848 à 0,02297]|

Les deux contrôles dépassent les quatre politiques du tableau principal en NDCG@10 moyen sur ces 53 profils. Ils choisissent directement la meilleure des deux époques sur cette métrique. E2 et E7 choisissent les poids selon la perte de chaque phase et classent par Q. Cette différence de critère et la réutilisation de la validation limitent la comparaison. Les contrôles ne produisent ni prédiction de durée ni valeur Q. L’intervalle bootstrap reflète l’incertitude entre profils à graines fixées.

## Variantes, graine 42 uniquement

Les ablations de `artifacts/exports/pilot-ablations/aggregate.json` réutilisent les essais E2 et E7 de la graine 42. Elles ne constituent pas une réplication indépendante.

| Variante | Modification | MAE | NDCG@10 | Durée du run en s |
|---|---|---:|---:|---:|
| E1 | DQN hors ligne, α nul | 0,23944 | 0,03342 | 20,34 |
| E2 | CQL avec récompense de base | 0,23944 | 0,04130 | 20,61 |
| E3 | Bonus de diversité seul | 0,23944 | 0,04142 | 17,05 |
| E4 | Exposition des racines, τ fixe | 0,23726 | 0,03788 | 19,05 |
| E5 | Trois niveaux, τ fixe | 0,23752 | 0,03772 | 17,94 |
| E6 | τ personnalisé, incréments indépendants | 0,23738 | 0,03820 | 25,18 |
| E7 | Incréments hiérarchiques et régularisation | 0,23741 | 0,03822 | 22,68 |
| E8 | E7 avec β nul | 0,23741 | 0,03822 | 19,67 |

Le partage parent–enfant ne procure ici aucun gain net face à E6. Les 33 observations dont le nœud connu le plus rare compte au plus 100 expositions dans le train complet ne suffisent pas pour conclure sur la longue traîne. Les six événements sans nœud connu sont traités séparément. Le support employé est global par nœud. Une analyse par couple utilisateur–catégorie reste à faire. La validation comprend 88 observations de vidéos absentes du train. Les variantes E7 et E8 partagent la tête de prédiction, ce qui explique leurs erreurs identiques.

## Budget et provenance

- Intel Core i5-1135G7, Windows, Python 3.11.0, PyTorch 2.10.0+cpu, un thread de calcul. Le temps cumulé mesuré dans les douze fichiers `summary.json` atteint 230,91 s. Le maximum du pic de mémoire résidente par processus est de 353 734 656 octets. Ces durées incluent la préparation du lot et l’initialisation dans `train`, hors création initiale du dataset, import de Python et évaluation.
- Graines 42, 73, 101 respectivement. E2 a pris 20,61 s, 14,85 s et 15,11 s. E7 a pris 22,68 s, 19,55 s et 18,89 s. À la graine 42, seconde époque CQL, les durées médiane et p95 par lot complet sont 13,3 et 16,3 ms pour E2, 18,7 et 28,9 ms pour E7, après cinq lots de chauffe. Les deux validations comparées ont pris 4,83 s et 5,57 s.
- Les checkpoints stockent 68 824 paramètres, dont 34 681 pour l’encodeur, 3 171 pour Q, 6 203 pour AHSA et 24 769 pour le simulateur indépendant. Ce total inclut les modules inactifs selon la variante. E2 n’utilise pas AHSA à l’inférence. Le simulateur ne participe pas au classement.
- Dossiers `artifacts/runs/pilot-E2-42/` à `pilot-E7-101/` selon la matrice ci-dessus. Chaque dossier contient `checkpoint_best.pt`, `checkpoint_last.pt`, `manifest.json`, `config.yaml`, `logs.jsonl`, `metrics.parquet` et `summary.json`. Les sources d’entraînement sont identifiées par empreinte, le dépôt n’ayant pas encore de commit. Le code de validation est identifié séparément.
- Chaque export contient `manifest.json`, `traces.jsonl`, `users.json`, `validation.json`, `aggregate.json`, `results.json` et `results.csv`. Les diagnostics par interaction et par strate de `validation.json` ont une pondération différente des moyennes par profil du tableau. Le détail des graines réside dans les deux fichiers `results`. Les traces et les données individuelles restent locales.

## Reproduire les mesures

Pour réutiliser les checkpoints et créer un export indépendant, choisir un identifiant encore libre. La seconde exécution du pilote principal a produit six fichiers identiques octet pour octet. Le manifeste contient aussi le temps propre à chaque exécution. La copie de contrôle se trouve dans `artifacts/qa/pilot-recheck/`.

```shell
python -m ai_engine.rec_lab.cli verify --real
python -m ai_engine.rec_lab.cli validate --real --runs pilot-E2-42 pilot-E7-42 pilot-E2-73 pilot-E7-73 pilot-E2-101 pilot-E7-101 --output verification-main
python -m ai_engine.rec_lab.cli validate --real --runs pilot-E1-42 pilot-E2-42 pilot-E3-42 pilot-E4-42 pilot-E5-42 pilot-E6-42 pilot-E7-42 pilot-E8-42 --output verification-ablations
```

Pour entraîner un autre pilote avec un nouvel identifiant, utiliser `python -m ai_engine.rec_lab.cli train --real --model E7 --seed 42 --run-id essai-E7-42`. En cas d’interruption après au moins une époque complète, reprendre exactement la même commande avec `--resume`. Une modification du code, des paramètres ou des empreintes de données bloque la reprise. Le journal incomplet est archivé et la dernière époque non terminée est recalculée. Un run achevé reste intact.

Le [protocole de validation](evaluation_protocol.md) décrit les limitations. Le [README](../README.md) indique la procédure globale sur une installation neuve.
