# Ce que montrent les ablations sur Big · 29 décembre 2026

**Complément expérimental.** Le [diagnostic de l’exposition](exposure_diagnostic.md) mesure les contributions de chaque niveau, le signal du train, les temps de récupération et le déplacement des répétitions après modification de la dernière exposition.

**E7 classe un peu mieux la prochaine vidéo observée que CQL, mais répète beaucoup plus souvent les thèmes dans le simulateur.** Sur les trois graines, E7 gagne 0,94 % en NDCG@10 face à E2. Avec historique, la répétition consécutive passe de 15,19 % à 34,15 %. L’hypothèse d’une réduction globale de la répétition par AHSA-CQL n’est donc pas soutenue dans ce cadre.

Les neuf nouveaux entraînements Colab sont complets. La comparaison couvre désormais cinq variantes et trois graines, soit quinze checkpoints retenus. **Small reste fermé.** Big a déjà servi au choix des poids. Il s’agit d’une analyse de validation, exploratoire, qui ne permet pas de conclure sur la satisfaction des utilisateurs.

## Que change chaque composante ?

- **Le bonus de diversité seul (E3 face à E2)** donne la plus faible répétition avec historique, à 14,97 %, et la meilleure diversité ILD, à 0,91389. Le gain face à CQL reste modeste, de 0,22 point de répétition en moins, avec un coût relatif de 0,225 % en NDCG@10. E3 a été entraîné. Les 14,22 % du [diagnostic post hoc sur E7](contextual_validation.md#trajectoires-sans-terme-direct-dexposition) concernent une intervention différente, au moment de la sélection.
- **L’exposition dans le critique Q (E8 face à E3)** accompagne le plus grand changement à bonus identique. Le NDCG@10 augmente de 0,001314 et la répétition simulée de 19,28 points. Le sens est le même aux trois graines. E8 arrive premier en moyenne sur le classement et dernier sur la répétition avec historique.
- **La pénalité de saturation dans la récompense (E7 face à E8)** réduit la répétition de 0,098 point et F de 0,0000193. Cet effet reste trop faible pour compenser l’écart entre E8 et E3. La différence de NDCG@10, −0,000018 en moyenne, change de signe selon la graine.
- **Le partage parent–enfant et sa régularisation (E7 face à E6)** ne montrent pas de bénéfice net sur le classement global ou la répétition. Les intervalles de ces deux écarts incluent zéro. La faible baisse moyenne d’ILD vient surtout de la graine 73. Ces observations ne suffisent pas à conclure à l’équivalence des deux méthodes.

**Pourquoi classement et diversité évoluent-ils en sens opposés ?** Les vidéos dont un thème est réapparu dans les 60 dernières secondes expliquent l’avantage de classement. Sur ces 77 240 événements (5 584 profils), E8 dépasse E3 de 0,026911 en NDCG@10. Sur les autres événements, E8 perd 0,000397. Ce découpage exploratoire décrit la capacité à retrouver des choix déjà observés dans le journal. Il ne mesure pas les conséquences d’une politique qui proposerait davantage de vidéos similaires. Les moyennes par profil de chaque groupe ne s’additionnent pas directement.

## Classement sur Big

| Modèle | NDCG@5 | NDCG@10 | NDCG@20 | HR@10 | Écart relatif de NDCG@10 à E2 |
|---|---:|---:|---:|---:|---:|
| E2 · CQL | 0,085135 | 0,111303 | 0,140750 | 21,3944 % | référence |
| E3 · CQL + diversité | 0,084914 | 0,111053 | 0,140450 | 21,3494 % | −0,225 % |
| E6 · Temps indépendants | 0,086042 | 0,112332 | 0,141706 | 21,5208 % | +0,925 % |
| E7 · AHSA-CQL | 0,086095 | 0,112348 | 0,141699 | 21,5182 % | +0,939 % |
| E8 · AHSA sans pénalité | 0,086109 | 0,112367 | 0,141721 | 21,5212 % | +0,955 % |

Les seuils 5, 10 et 20 portent sur 128 candidats, cible observée incluse. HR et Recall coïncident ici avec une seule cible. Le NDCG donne plus de poids aux premières positions. Les six mesures sont dans l’export, avec les écarts à E2.

## Sessions simulées avec historique

| Modèle | ILD ↑ | Même thème à la suite ↓ | Retour en 60 s ↓ | Pénalité F ↓ | Visionnage prédit | Couverture |
|---|---:|---:|---:|---:|---:|---:|
| E2 | 0,91322 | 15,19 % | 48,42 % | 0,004821 | 0,35411 | 49,58 % |
| E3 | 0,91389 | 14,97 % | 48,22 % | 0,004785 | 0,35392 | 49,42 % |
| E6 | 0,89208 | 34,11 % | 53,87 % | 0,006175 | 0,35556 | 50,69 % |
| E7 | 0,89177 | 34,15 % | 53,99 % | 0,006221 | 0,35562 | 50,66 % |
| E8 | 0,89166 | 34,25 % | 54,03 % | 0,006240 | 0,35564 | 50,68 % |

## Sessions simulées à vide

| Modèle | ILD ↑ | Même thème à la suite ↓ | Retour en 60 s ↓ | Pénalité F ↓ | Visionnage prédit | Couverture |
|---|---:|---:|---:|---:|---:|---:|
| E2 | 0,90842 | 16,45 % | 51,28 % | 0,006462 | 0,37611 | 43,98 % |
| E3 | 0,90854 | 16,36 % | 51,23 % | 0,006390 | 0,37638 | 44,11 % |
| E6 | 0,89761 | 31,75 % | 54,77 % | 0,007499 | 0,37680 | 44,71 % |
| E7 | 0,89753 | 31,87 % | 54,85 % | 0,007531 | 0,37677 | 44,60 % |
| E8 | 0,89743 | 31,94 % | 54,88 % | 0,007550 | 0,37677 | 44,63 % |

La diversité ILD et les répétitions portent sur les thèmes racines connus. Une vidéo ne peut pas être retenue deux fois. La couverture mesure la fraction des 8 989 vidéos du train sélectionnée sur tous les profils, en moyenne sur les trois graines. Les mesures sur les catégories plus profondes, leur support, l’entropie et le temps par décision figurent dans la synthèse des simulations.

## Comparaisons appariées

Chaque ligne soustrait la seconde variante de la première. Pour la répétition, les valeurs sont en points de pourcentage. Les trois premières colonnes numériques montrent la variabilité entre entraînements. Les écarts sont calculés avant arrondi.

| NDCG@10 sur Big | 42 | 73 | 101 | Moyenne | IC à 95 % |
|---|---:|---:|---:|---:|---|
| E3 − E2 | −0,000222 | −0,000227 | −0,000301 | −0,000250 | [−0,000301 à −0,000205] |
| E8 − E3 | +0,000534 | +0,001987 | +0,001420 | +0,001314 | [+0,001194 à +0,001437] |
| E7 − E8 | +0,000004 | −0,000048 | −0,000010 | −0,000018 | [−0,000028 à −0,000008] |
| E7 − E6 | +0,000002 | +0,000050 | −0,000004 | +0,000016 | [−0,000009 à +0,000040] |
| E7 − E2 | +0,000316 | +0,001712 | +0,001108 | +0,001045 | [+0,000928 à +0,001161] |

| Même thème à la suite avec historique | 42 | 73 | 101 | Moyenne | IC à 95 % |
|---|---:|---:|---:|---:|---|
| E3 − E2 | −0,273 | −0,155 | −0,231 | −0,219 | [−0,289 à −0,145] |
| E8 − E3 | +24,656 | +9,368 | +23,811 | +19,279 | [+19,128 à +19,423] |
| E7 − E8 | −0,041 | −0,174 | −0,078 | −0,098 | [−0,119 à −0,075] |
| E7 − E6 | +0,001 | +0,100 | −0,001 | +0,033 | [−0,012 à +0,076] |
| E7 − E2 | +24,343 | +9,040 | +23,502 | +18,961 | [+18,811 à +19,107] |

| Diversité ILD avec historique | 42 | 73 | 101 | Moyenne | IC à 95 % |
|---|---:|---:|---:|---:|---|
| E3 − E2 | +0,000956 | +0,000595 | +0,000456 | +0,000669 | [+0,000526 à +0,000812] |
| E8 − E3 | −0,025197 | −0,014527 | −0,026967 | −0,022230 | [−0,022648 à −0,021796] |
| E7 − E8 | +0,000073 | +0,000149 | +0,000111 | +0,000111 | [+0,000056 à +0,000168] |
| E7 − E6 | −0,000001 | −0,000939 | +0,000010 | −0,000310 | [−0,000415 à −0,000203] |
| E7 − E2 | −0,024168 | −0,013783 | −0,026400 | −0,021450 | [−0,021886 à −0,021035] |

| Pénalité F avec historique | 42 | 73 | 101 | Moyenne | IC à 95 % |
|---|---:|---:|---:|---:|---|
| E3 − E2 | +0,0000119 | −0,0000515 | −0,0000682 | −0,0000359 | [−0,0000524 à −0,0000194] |
| E8 − E3 | +0,0003974 | +0,0016800 | +0,0022868 | +0,0014548 | [+0,0014148 à +0,0014962] |
| E7 − E8 | −0,0000013 | −0,0000513 | −0,0000055 | −0,0000193 | [−0,0000278 à −0,0000109] |
| E7 − E6 | −0,0000001 | +0,0001369 | −0,0000003 | +0,0000455 | [+0,0000289 à +0,0000636] |
| E7 − E2 | +0,0004080 | +0,0015773 | +0,0022131 | +0,0013995 | [+0,0013619 à +0,0014383] |

## Portée des contrôles

Chaque modèle a été évalué sur les mêmes 6 884 profils aux graines 42, 73 et 101. Les intervalles à 95 % proviennent de 1 000 tirages de profils avec remise après moyenne sur les trois graines fixes. Les comparaisons utilisent uniquement les profils communs aux deux méthodes. Les intervalles décrivent les variations entre profils, sans correction pour comparaisons multiples. Ils ne couvrent pas l’incertitude sur un nouvel entraînement.

- **Classement.** Les 32 partitions couvrent 17 340 915 rangs, avec comparaison directe de 92 160 rangs au calcul de référence. Les empreintes des cibles et des candidats concordent avec `full-main`. Les six mesures de E2 et E7 pour chaque profil et chaque graine concordent à 10⁻¹² près. Une seconde lecture des traces reproduit les 54 agrégats, les 30 intervalles de comparaison globaux et les 40 intervalles par groupe. Le classement a pris 1 299,25 secondes sur CPU avant agrégation.
- **Simulation.** Les 206 520 sessions de vingt décisions totalisent 4 130 400 choix. Les traces initiales de E2 et E7 ont été contrôlées et réutilisées. Pour E3, E6 et E8, 2 478 240 choix supplémentaires ont été calculés en 1 120,24 secondes sur CPU avant agrégation. Le contrôle indépendant porte sur 144 sessions de ces trois variantes, soit 2 880 choix, prédictions et pénalités, et les 90 intervalles entre variantes. Voir le [protocole](evaluation_protocol.md) et les [conditions de simulation](contextual_validation.md).
- **Limites.** Le juge E2 commun prédit le ratio normalisé. Son erreur absolue moyenne globale de 0,22514 dépasse celle de la référence statique, 0,20988. Les politiques partagent le même estimateur de F issu de E7, appliqué avant le choix. Cette mesure interne ne démontre pas une fatigue humaine. Le léger gain prédit de visionnage de E7 face à E2 ne démontre aucune amélioration de rétention.

## Décision proposée pour la revue

Conserver E2 et E7 comme comparaison principale prévue et E3, E6 et E8 comme ablations explicatives. Aucune relance de ces quinze entraînements n’est nécessaire. Examiner ensemble l’objectif de diversité et les limites de la simulation avant de décider du protocole final. Aucun gel, changement du périmètre de replay ou accès au test ne découle de ce rapport.

## Durées observées et provenance

Les durées proviennent des manifestes d’entraînement sur Tesla T4. Les neuf nouveaux calculs ont pris **12 h 44 min 45 s** au total, contre une estimation de 12 h 42. Les quinze calculs cumulent 20 h 45 min 45 s. Les durées excluent la validation comparative sur PC.

| Variante | Graine 42 (s) | Graine 73 (s) | Graine 101 (s) | Total |
|---|---:|---:|---:|---:|
| E2 | 4 008,64 | 3 967,26 | 4 001,97 | 3 h 19 min 38 s |
| E3 | 3 999,35 | 4 034,66 | 4 056,12 | 3 h 21 min 30 s |
| E6 | 5 651,66 | 5 666,75 | 5 779,73 | 4 h 44 min 58 s |
| E7 | 5 602,15 | 5 626,08 | 5 653,56 | 4 h 41 min 22 s |
| E8 | 5 545,42 | 5 616,72 | 5 534,53 | 4 h 38 min 17 s |

Chaque checkpoint contient 68 824 paramètres, dont 34 681 pour l’encodeur, 24 769 pour le juge, 6 203 pour AHSA et 3 171 pour le critique. E2 et E3 n’entraînent pas le module AHSA et ne l’utilisent pas pour la sélection. Les 68 824 paramètres décrivent le contenu sauvegardé. Le coût effectif des variantes diffère.

Les six [références initiales](big_validation.md) et les neuf ablations utilisent les mêmes 32 partitions train et 32 partitions de validation, soit 9 248 492 événements train et 1 156 061 événements de validation. Le moteur, le catalogue et les configurations coïncident. Le budget est de deux époques par phase, avec des lots de 192 et le meilleur checkpoint choisi sur la validation. L’encodeur et le juge sont identiques à graine égale. E7 et E8 partagent aussi exactement les paramètres AHSA.

Archive reçue le 29 décembre 2026, `RecLab-Ablations-09-sur-09-3e89df27d350.zip`, 7 483 470 octets. SHA-256 local `4da6c67a0569c046860f6a44d940269bd76c7ca153b5e9d2c01f6c6e6795ef75`. Le contrôle porte sur la liste fermée de 105 fichiers et l’index, les CRC et empreintes, les sources CUDA, les journaux JSON et Parquet, les effectifs et les poids de chaque phase. L’index est interne au ZIP. Il n’y a pas d’empreinte externe fournie séparément. Les manifestes d’origine sont conservés à côté des versions locales. Le chargement CPU est réservé à l’inférence et à l’évaluation.

## Consulter et reproduire

Sur le PC d’origine, ouvrir [Résultats](http://127.0.0.1:5174/results) et choisir `full-ablations`. La rubrique « Écarts entre variantes » affiche les différences par graine. Le rapport de classement est séparé de celui des simulations.

| Contenu | Emplacement |
|---|---|
| Poids, meilleur état et dernier checkpoint | `artifacts/runs/colab-full-{E2,E3,E6,E7,E8}-{42,73,101}/` |
| Rangs des cibles par partition | `artifacts/ablation_ranks/full-ablations-v1/` |
| Classement, lignes par graine, comparaisons par groupe | `artifacts/exports/full-ablations/{aggregate.json,results.csv,validation.json}` |
| Historique et résultats simulés | `artifacts/contextual/full-ablations/` et `summary/{aggregate.json,results.csv}` |

Avec l’environnement Python activé, `python -B scripts/review_ablations.py` relit les résultats du PC sans relancer les entraînements. Les traces privées restent hors Git. Pour une reproduction sur une copie préparée avec les six références, `full-main` et `colab-v1` déjà vérifiés, utiliser les commandes suivantes dans un espace sans les nouvelles sorties.

```powershell
python -B scripts/import_ablations.py RecLab-Ablations-09-sur-09-3e89df27d350.zip
python -B scripts/ablation_ranks.py full-ablations-v1
python -B scripts/ablation_report.py ranking full-ablations-v1
python -B scripts/ablation_context.py full-ablations
python -B scripts/ablation_report.py context full-ablations
python -B scripts/review_ablations.py
$env:FIXTURE_MODE = 'false'
$env:REPLAY_UNLOCKED = '0'
python -B -m backend.app.index
```

Dans pgAdmin, utiliser la base locale `postgres` du port 55432 pour consulter les scores de classement par graine.

```sql
SELECT e.seed, r.group_key, r.metric_name, r.metric_value, r.lower_ci, r.upper_ci, r.n
FROM public.evaluation_runs AS e
JOIN public.evaluation_results AS r ON r.evaluation_run_id = e.id
WHERE e.config->>'export_id' = 'full-ablations'
  AND r.metric_name IN ('NDCG@10', 'HR@10')
ORDER BY r.metric_name, e.seed, r.group_key;
```
