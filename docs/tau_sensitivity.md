# τ personnalisé face à des temps fixes sur Big

**29 décembre 2026 · P7 partielle · analyse exploratoire sans entraînement.** La tête τ v1 à la graine 42 donne pratiquement les mêmes erreurs qu’un temps fixe de 15 secondes. Plusieurs réglages débloquent la variation des temps. Aucun ne démontre un avantage global et robuste de la personnalisation. Les quinze politiques de référence sont conservées. Ni Q ni les paramètres appris ne changent. Les tests finaux restent fermés.

## Origine du décalage négatif

Pour la tête reçue dans le [ZIP Colab](tau_validation.md), le logarithme du temps avant bornage vaut `global_log + user(z) + catégorie + interaction(z, catégorie)`. Le vecteur d’état `z` combine un historique court, une moyenne pondérée de l’historique long et une projection affine de la position dans l’épisode. La couche `user` est linéaire sans biais explicite. Elle projette néanmoins la constante de la couche `budget` de l’encodeur. Le même terme est ainsi ajouté à toutes les catégories de l’état.

| Contribution moyenne à user(z), en unités logarithmiques | Échantillon train | Échantillon validation | Validation complète |
|---|---:|---:|---:|
| Constante projetée de la couche de position | −1,907 | −1,907 | −1,907 |
| Part variable avec la position dans les 20 décisions | −0,235 | −0,244 | −0,244 |
| Historique court après pondération | +0,109 | −0,214 | −0,214 |
| Historique long après pondération | −2,948 | −0,956 | −0,958 |
| **Somme** | **−4,981** | **−3,322** | **−3,323** |
| États avec au moins une catégorie active | 91 707 | 89 417 | 1 051 538 |

Chaque état actif compte une fois. La moyenne pondérée par le nombre de catégories actives vaut −3,316 sur la validation complète, comme au contrôle précédent. La base log(97,87) est à 1,876 du seuil log(15). En l’absence des autres termes, la constante de −1,907 suffit à atteindre le minimum. Si on la retire seule, 40,76 % des couples état–catégorie restent au minimum. Le reste du décalage a donc aussi un effet important.

Sur les échantillons, la contribution à l’historique long des représentations de vidéos après pondération passe de −2,965 à −1,021. C’est la principale source arithmétique du changement entre train et validation. Cette contribution inclut la pondération temporelle et la porte de fusion. Elle ne permet pas d’isoler un changement de catalogue ou de préférence. Soustraire la moyenne du train décale donc la validation vers des durées élevées.

## Pourquoi le modèle peut rester bloqué

À l’intérieur des bornes, un τ plus grand ralentit la décroissance de l’exposition passée. Avec cette tête, cela peut seulement diminuer la prédiction de visionnage pour une vidéo partageant une catégorie. En dehors des bornes, la dérivée du bornage est nulle. Un écart de prédiction ne peut alors plus modifier τ par ce chemin pour le couple en question.

- Sur 1 156 061 événements de validation, 531 994 (46,02 %) n’ont aucune catégorie active partagée avec la vidéo observée dans les 20 dernières positions. Changer τ y laisse la prédiction identique.
- Sur les 624 067 événements restants, **245 seulement** ont au moins une catégorie commune avec un temps brut dans les bornes pour v1. Ce nombre est un plafond pour les événements à gradient local non nul. Il est distinct des 2 204 couples actifs au-dessus de 15 s du premier contrôle, qui comptait aussi les catégories absentes de la vidéo observée.
- Au dernier checkpoint, dans l’échantillon train, ce plafond est de 15 événements sur 98 304. Avec le décalage neutralisé, il passe à 58 742. L’expérience ne reconstitue pas les gradients des premières mises à jour.

Sur le train échantillonné, on remplace le décalage par −0,05 puis +0,05 et on divise la différence de MSE par 0,10. La pente locale est positive pour les 7 634 retours à un thème en 60 s (+8,61 × 10⁻⁶), négative pour les 51 108 retours plus tardifs (−7,59 × 10⁻⁷) et légèrement positive au total (+2,74 × 10⁻⁷). Autour de zéro, le critère quadratique favorise donc localement une réduction du décalage en moyenne sur cet échantillon. Ce diagnostic est compatible avec le blocage observé. Il ne prouve pas la cause historique du déplacement des poids.

## Comparaison à poids fixes sur les actions observées

Les colonnes MAE et MSE donnent l’erreur absolue et l’erreur quadratique moyennes du visionnage normalisé, par événement. Une erreur inférieure est préférable. La perte de sélection de v1 est la MSE plus une régularisation inchangée de 3,89 × 10⁻¹⁰ dans les quatorze réglages. E7-42 d’origine utilise une tête différente et figure séparément comme référence.

| Réglage de τ | Médiane en s | Part à 15 s | MAE | MSE |
|---|---:|---:|---:|---:|
| τ v1 | 15,00 | 99,990259 % | 0,184124413 | 0,058143194 |
| Décalage × 0,5 | 15,00 | 71,140926 % | 0,184124579 | 0,058143601 |
| Décalage × 0,25 | 29,17 | 0,570187 % | 0,184122371 | 0,058147261 |
| Limitation progressive | 33,97 | 0,005082 % | 0,184119487 | 0,058148292 |
| Sans constante de position | 16,49 | 40,761814 % | 0,184125132 | 0,058144954 |
| Sans constante ni part variable de position | 20,43 | 22,451864 % | 0,184125496 | 0,058146331 |
| Centrage train | 357,05 | 0,069254 % | 0,184095628 | 0,058162032 |
| Sans décalage | 67,95 | 0,000049 % | 0,184114364 | 0,058153267 |
| Par catégorie seule | 70,54 | 0,000000 % | 0,184114413 | 0,058153480 |
| Profil moyen du train | 68,13 | 0,000000 % | 0,184114465 | 0,058153152 |
| Fixe 15 s | 15,00 | 100,000000 % | 0,184124414 | 0,058143194 |
| Fixe 30 s | 30,00 | 0,000000 % | 0,184118838 | 0,058148454 |
| Fixe 60 s | 60,00 | 0,000000 % | 0,184114775 | 0,058153815 |
| Fixe 180 s | 180,00 | 0,000000 % | 0,184102768 | 0,058159961 |
| E7-42 d’origine | 15,00 | 100,000000 % | 0,184099267 | 0,058136398 |

Les lignes avec coefficients multiplient uniquement `user(z)`. La limitation progressive utilise `log(2) × tanh(user(z) / log(2))` et borne ainsi son facteur multiplicatif entre ½ et 2. Le centrage retire la moyenne calculée sur les états actifs de l’échantillon train. La ligne sans décalage conserve l’interaction profil–catégorie. La ligne par catégorie retire en plus cette interaction. Le profil moyen remplace le vecteur personnel dans l’interaction par la moyenne train, avec décalage nul. Dans tous les cas l’encodeur, la sensibilité à l’exposition et l’action observée restent identiques. La seule variante atteignant 3 600 s est celle avec centrage, sur 31 couples. Les médianes non fixes sont estimées sur 2 048 classes logarithmiques.

## La personnalisation apporte-t-elle un gain ?

Écarts par événement en millionièmes d’erreur, calculés comme la première condition moins la seconde. Les intervalles descriptifs à 95 % proviennent de 1 000 tirages appariés de profils avec remise, graine 2026. Chaque tirage conserve tous les événements du profil. Les ratios sont recalculés sur les événements tirés. Un écart négatif favorise la première condition.

| Comparaison | Δ MAE [IC 95 %] | Δ MSE [IC 95 %] |
|---|---:|---:|
| v1 − fixe 15 s | −0,0016 [−0,0084, +0,0031] | +0,0009 [−0,0004, +0,0026] |
| Décalage × 0,25 − fixe 30 s | +3,53 [−1,02, +11,60] | −1,19 [−2,58, +1,07] |
| Limitation progressive − fixe 30 s | +0,65 [−0,86, +3,29] | −0,16 [−0,70, +0,73] |
| Sans décalage − fixe 60 s | −0,41 [−0,99, +0,37] | −0,55 [−0,77, −0,28] |
| Sans décalage − par catégorie seule | −0,05 [−0,44, +0,47] | −0,21 [−0,38, +0,02] |
| Sans décalage − profil moyen du train | −0,10 [−0,38, +0,28] | +0,11 [−0,04, +0,30] |
| Centrage train − fixe 180 s | −7,14 [−8,95, −5,39] | +2,07 [+1,47, +2,70] |

Le petit avantage quadratique de la tête sans décalage face à 60 s ne suffit pas à l’attribuer au profil. À catégorie et sensibilité comparables, les intervalles de la comparaison avec le profil moyen contiennent zéro. Une comparaison de temps différents mélange l’effet de leur niveau et celui de la personnalisation. Le centrage a la meilleure MAE mais la plus forte MSE des quatorze réglages. Les 77 240 retours en 60 s représentent 90,7 % du surcroît de MSE de la tête sans décalage face à v1.

La pondération change certaines conclusions. En attribuant le même poids à chaque profil, la limitation progressive face à 30 s donne un Δ MSE de −0,69 [−1,00, −0,40] millionième et un Δ MAE de −0,18 [−0,89, +0,49]. L’effet sur la MSE reste minime et dépend de l’agrégation. Les résultats par délai, sur les catégories rares et avec les deux pondérations figurent dans le rapport JSON. Les intervalles sont exploratoires, sans correction des comparaisons multiples. Ils ne couvrent pas la variation entre graines. La validation a déjà servi au choix d’époque. Les constantes remplacent τ en inférence sur la même tête, elles ne correspondent pas à des modèles réentraînés à temps fixe.

**Recommandation pour la revue.** Conserver le résultat négatif de v1. Ne pas engager CQL ou d’autres graines sur cette variante. Si l’objectif est de tester un nouvel apprentissage, comparer d’abord, à budget identique, une tête avec limitation progressive et une tête à 30 s fixes. Cette valeur est un témoin proche de la médiane de 34 s de la première condition, retenu pour la discussion après examen de Big. Un témoin par catégorie aiderait à isoler la personnalisation. Définir avant tout calcul les critères de perte, la pondération et le budget. Aucune modification adoptée. Ces prédictions ne mesurent ni le classement, ni la diversité, ni la rétention.

## Preuves locales

Les poids de [τ v1](tau_validation.md) restent en lecture seule. Le [script principal](../scripts/tau_sensitivity.py) vérifie le ZIP reçu, la signature, les 32 partitions de chaque split et l’ordre des événements de validation. À chaque lot, il compare le calcul optimisé à la tête AHSA intacte. Le [contrôle des contributions](../scripts/tau_offset_sources.py) tire 3 072 événements sans remise dans chacune des 32 partitions du train et de la validation, avec la graine 2026 plus l’indice de partition. Le même échantillon train fournit le centrage. Les historiques causaux sont conservés. Le [calcul des intervalles](../scripts/review_tau_sensitivity.py) vérifie les empreintes, les effectifs et les erreurs de sept conditions déjà disponibles.

Les sorties privées se trouvent dans `artifacts/tau_audits/tau-sensitivity-42-v1/`. Lire `report.json` pour les résultats et `offset_sources.json` pour les contributions. `summary.json` est une synthèse intermédiaire, remplacée pour la lecture par `report.json`, avec médianes fixes exactes et comparaisons à 30 s incluses. Les 32 traces agrégées par profil, `manifest.json`, `protocol.json` et `train.json` restent sur le PC. SHA-256 de `report.json` vérifié par recalcul, `812b1632eff1e4331dafcee026c64ccd5d2594f896575d1c393b134779abbafb`.

Sur le poste équipé, la commande de contrôle relit les traces sans refaire l’inférence.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/review_tau_sensitivity.py --verify
```

Pour reproduire intégralement dans une copie équipée de Big, de l’archive Drive et des références, utiliser une destination initialement absente. Les scripts refusent l’écrasement. Le premier calcul a pris 191,4 secondes sur CPU, hors décomposition complémentaire et bootstrap. Créer `cancel.flag` dans le dossier de résultats pour interrompre les parcours de données.

```powershell
& $py -B scripts/tau_sensitivity.py
& $py -B scripts/tau_offset_sources.py
& $py -B scripts/review_tau_sensitivity.py
```
