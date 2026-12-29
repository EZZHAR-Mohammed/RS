# Sessions simulées sur Big · 28 décembre 2026

**Mise à jour du 29 décembre.** Consulter les [cinq variantes entraînées](ablations_big.md). E3 répète un thème dans 14,97 % des transitions avec historique. L’essai à 14,22 % décrit ici est une modification de E7 à l’inférence. Le [diagnostic des répétitions](exposure_diagnostic.md) compare aussi les retours à une, deux et trois positions.

**Sur les trois graines, AHSA-CQL répète plus souvent les thèmes et propose moins de diversité dans une session que CQL.** Avec un historique initial, la fréquence des répétitions consécutives passe de 15,19 % à 34,15 %. Le gain de visionnage prédit est très faible. Ces observations vont à l’encontre de l’objectif de réduction de la répétition.

Le [gain de classement sur Big](big_validation.md) et ce résultat peuvent coexister. Retrouver une vidéo observée parmi 128 candidates est une tâche différente de la composition de 20 recommandations successives. Les deux expériences utilisent les mêmes six modèles Colab. Aucun entraînement supplémentaire. Le test final Small reste fermé.

**Un [essai complémentaire](#trajectoires-sans-terme-direct-dexposition) aide à comprendre cette hausse.** Lorsque le score de sélection ignore le terme direct d’exposition, la répétition avec historique descend à 14,22 %. Le visionnage prédit recule légèrement. Le [contrôle sur Big](big_validation.md#classement-sans-terme-direct-dexposition) montre aussi un recul de 0,53 % du NDCG@10 face à CQL.

## Résultats par session

Moyennes des profils puis des trois graines. Les écarts sont calculés avant arrondi sur les profils communs. Les variations de fréquence sont exprimées en points de pourcentage. Un thème désigne ici une catégorie racine. Deux vidéos distinctes peuvent partager un thème.

| Départ à vide | CQL | AHSA-CQL | Écart E7 − E2 | IC apparié à 95 % de l’écart |
|---|---:|---:|---:|---:|
| Diversité ILD ↑ | 0,90842 | 0,89753 | −0,01090 | [−0,01121 à −0,01060] |
| Même thème à la suite ↓ | 16,45 % | 31,87 % | +15,42 pts | [+15,28 à +15,56] |
| Thème revu en 60 s ↓ | 51,28 % | 54,85 % | +3,57 pts | [+3,48 à +3,66] |
| Pénalité AHSA estimée ↓ | 0,00646 | 0,00753 | +0,00107 | [+0,00104 à +0,00110] |
| Visionnage normalisé prédit ↑ | 0,37611 | 0,37677 | +0,00066 | [+0,00050 à +0,00082] |
| Entropie des thèmes en bits | 3,31562 | 3,22816 | −0,08746 | [−0,08978 à −0,08536] |

| Avec historique du train | CQL | AHSA-CQL | Écart E7 − E2 | IC apparié à 95 % de l’écart |
|---|---:|---:|---:|---:|
| Diversité ILD ↑ | 0,91322 | 0,89177 | −0,02145 | [−0,02189 à −0,02103] |
| Même thème à la suite ↓ | 15,19 % | 34,15 % | +18,96 pts | [+18,81 à +19,11] |
| Thème revu en 60 s ↓ | 48,42 % | 53,99 % | +5,58 pts | [+5,48 à +5,68] |
| Pénalité AHSA estimée ↓ | 0,00482 | 0,00622 | +0,00140 | [+0,00136 à +0,00144] |
| Visionnage normalisé prédit ↑ | 0,35411 | 0,35562 | +0,00151 | [+0,00137 à +0,00166] |
| Entropie des thèmes en bits | 3,35397 | 3,19334 | −0,16063 | [−0,16334 à −0,15772] |

Avec historique, les écarts de répétition au niveau racine sont de +24,34, +9,04 et +23,50 points pour les graines 42, 73 et 101. L’ampleur varie fortement. Le même sens apparaît aux niveaux 2 et 3, avec des écarts appariés de +18,18 et +16,70 points. Au niveau 3, seuls 4 369 profils sur 6 884 ont des transitions comparables pour les deux modèles aux trois graines. Les vidéos elles-mêmes ne se répètent jamais par construction.

### Autres références et couverture

Avec historique, les valeurs suivantes mettent en évidence deux compromis. Popularité obtient le plus haut ILD et Greedy le plus haut visionnage prédit. AHSA-CQL utilise une gamme plus large de vidéos sur l’ensemble des profils tout en répétant davantage les thèmes au sein de chaque session.

| Politique | ILD | Même thème à la suite | Visionnage prédit | Couverture du catalogue |
|---|---:|---:|---:|---:|
| Popularité | 0,92315 | 10,59 % | 0,35106 | 24,51 % |
| Greedy | 0,88621 | 15,37 % | 0,46198 | 27,66 % |
| CQL | 0,91322 | 15,19 % | 0,35411 | 49,58 % |
| AHSA-CQL | 0,89177 | 34,15 % | 0,35562 | 50,66 % |

## Pourquoi vérifier le rôle de l’exposition

Dans [le critique](../ai_engine/rec_lab/models/cql.py), le score Q additionne une composante état–vidéo et un terme linéaire sur les trois niveaux d’exposition. La pénalité de saturation intervient dans [la récompense d’entraînement](../ai_engine/rec_lab/reward.py). Elle ne contraint pas le signe des coefficients du critique.

| Graine E7 | Racine | Niveau 2 | Niveau 3 |
|---|---:|---:|---:|
| 42 | +0,3640 | +0,1804 | +0,0047 |
| 73 | +0,1112 | +0,1328 | −0,0238 |
| 101 | +0,2413 | +0,3241 | −0,0636 |

Les deux premiers coefficients sont positifs pour toutes les graines. À composante état–vidéo constante, davantage d’exposition à ces niveaux augmente donc le score de sélection. Pour examiner ce mécanisme, un diagnostic **post hoc** a reproduit les 826 080 choix E7, puis recalculé chaque choix en annulant seulement le terme direct d’exposition. Les poids, candidats et historiques d’origine sont restés inchangés.

| Diagnostic par décision | À vide | Avec historique |
|---|---:|---:|
| Choix modifiés sur 413 040 | 120 017 (29,06 %) | 146 268 (35,41 %) |
| Décisions avec catégories comparables | 391 588 | 411 534 |
| Thème revu en 60 s avec le score initial | 54,82 % | 53,95 % |
| Thème revu en 60 s sans le terme direct | 30,49 % | 26,23 % |

Les pourcentages de ce diagnostic portent sur les décisions comparables, alors que les tableaux principaux donnent le même poids à chaque profil. Le diagnostic maintient le parcours E7 réel du simulateur après chaque comparaison. Il ne prédit pas la trajectoire complète d’une politique modifiée et ne remplace pas une ablation entraînée.

## Méthode et limites

- **Population et candidats.** Les 6 884 identifiants de validation Big servent à tirer des panneaux déterministes parmi les 8 989 vidéos du train. Les politiques partagent 128 candidats initiaux par graine et profil. L’ordre du tirage départage les égalités. Les vidéos déjà retenues sont exclues. Aucune interaction de test n’entre dans le calcul.
- **Initialisation.** À vide, l’identifiant ne sert qu’au tirage du panneau. Avec historique, reprendre au plus les 20 dernières interactions de la dernière session du train, soit 8,57 en moyenne, avec les délais historiques entre ces événements. Les vidéos de ce préfixe sont exclues du panneau. Les vingt choix suivants sont simulés avec un budget neuf. Le premier délai après le préfixe utilise le ratio normalisé du dernier événement du train. Ce scénario est une continuation hypothétique. Les deux scénarios peuvent avoir des nombres de candidats admissibles différents.
- **Retour et temps.** Le juge indépendant de E2 de la même graine prédit le ratio normalisé après chaque choix. Le temps simulé avance de ce ratio multiplié par la durée nominale du train, plus deux secondes. Le juge a une MAE de 0,19333 contre 0,20782 pour la référence statique sur les vidéos connues. Son erreur globale est plus élevée, surtout sur les nouvelles vidéos. Son comportement après plusieurs prédictions successives reste incertain. Aucun visionnage brut, aucune fatigue ressentie ni rétention réelle ne sont mesurés.
- **Indicateurs.** L’ILD mesure la distance moyenne de Jaccard sur les ensembles de racines des paires de vidéos générées. La répétition par niveau exige au moins un préfixe commun entre deux choix successifs. Les paires sans catégorie connue du niveau concerné sont exclues. Le retour à 60 secondes exige une racine commune avec l’une des 20 dernières expositions dans ce délai, préfixe compris. Les actions sans racine ou sans aucun antécédent catégorisé sont exclues de ce calcul. La pénalité F est la baisse prédite du ratio par la tête AHSA de E7 de même graine, sur l’état pré-action de chaque politique. Elle est interne au modèle. La couverture est la fraction du catalogue train choisie au moins une fois sur l’ensemble des profils, moyennée entre graines.
- **Incertitude.** Les écarts utilisent les profils avec des mesures disponibles pour chaque politique aux trois graines. Les 1 000 tirages de bootstrap portent sur les moyennes par profil à graines fixes. Les intervalles ne couvrent ni les variations de futurs entraînements, ni les erreurs structurelles du simulateur. Les comparaisons sont exploratoires.

## Trajectoires sans terme direct d’exposition

Le [second diagnostic](../scripts/context_rollout_probe.py) reprend les six poids et les panneaux de candidats de la comparaison initiale. Pour chaque choix, E7 conserve son encodeur et la partie état–vidéo du score Q. Seule l’entrée d’exposition du critique est mise à zéro. La tête AHSA continue à calculer la pénalité F sur l’état précédant l’action. La vidéo choisie, le retour du juge et le délai modifient l’état suivant. Chaque session peut donc suivre son propre parcours pendant 20 décisions.

La colonne « Essai » désigne cette règle de sélection expérimentale. Les écarts et leurs intervalles appariés à 95 % prennent CQL comme référence sur 6 884 profils communs aux trois graines, avant arrondi.

| Avec historique | CQL | AHSA-CQL | Essai | Essai − CQL | IC à 95 % de l’écart |
|---|---:|---:|---:|---:|---:|
| Diversité ILD ↑ | 0,913225 | 0,891774 | 0,916349 | +0,003125 | [+0,002936 à +0,003303] |
| Même thème à la suite ↓ | 15,19 % | 34,15 % | 14,22 % | −0,96 pt | [−1,04 à −0,88] |
| Thème revu en 60 s ↓ | 48,42 % | 53,99 % | 47,65 % | −0,77 pt | [−0,83 à −0,70] |
| Pénalité AHSA estimée ↓ | 0,004821 | 0,006221 | 0,004567 | −0,000254 | [−0,000278 à −0,000227] |
| Visionnage normalisé prédit ↑ | 0,354114 | 0,355625 | 0,353606 | −0,000508 | [−0,000607 à −0,000401] |

| Départ à vide | CQL | AHSA-CQL | Essai | Essai − CQL | IC à 95 % de l’écart |
|---|---:|---:|---:|---:|---:|
| Diversité ILD ↑ | 0,908424 | 0,897527 | 0,911827 | +0,003404 | [+0,003212 à +0,003588] |
| Même thème à la suite ↓ | 16,45 % | 31,87 % | 15,37 % | −1,09 pt | [−1,17 à −0,99] |
| Thème revu en 60 s ↓ | 51,28 % | 54,85 % | 50,40 % | −0,88 pt | [−0,96 à −0,81] |
| Pénalité AHSA estimée ↓ | 0,006462 | 0,007531 | 0,006035 | −0,000427 | [−0,000457 à −0,000397] |
| Visionnage normalisé prédit ↑ | 0,376107 | 0,376767 | 0,375940 | −0,000168 | [−0,000293 à −0,000038] |

**Ce qui change.** Avec historique, E7 répète davantage que CQL pour 6 875 profils sur 6 884 en moyenne sur les trois graines. L’essai réduit cette fréquence par rapport à E7 pour 6 879 profils. Le gain face à CQL est beaucoup plus modeste. La répétition baisse pour 3 459 profils, augmente pour 2 118 et reste identique pour 1 307. Les écarts moyens face à CQL sont de −0,78, −1,49 et −0,63 point pour les graines 42, 73 et 101. La diversité, le retour à 60 secondes et F évoluent également dans le sens attendu aux trois graines.

**Ce qui reste incertain.** Le taux de 26,23 % du premier diagnostic mesure un choix isolé sur les historiques de E7. Sur les trajectoires modifiées, les choix ultérieurs rencontrent d’autres antécédents et le taux de retour à 60 secondes atteint 47,65 %. Le visionnage prédit baisse en moyenne face à CQL, avec un écart de signe différent selon la graine. La couverture avec historique atteint 49,63 % pour l’essai contre 50,66 % pour E7 et 49,58 % pour CQL. À vide, elle atteint 44,08 % pour l’essai. Le terme direct explique une grande partie de la répétition dans ces simulations. La pénalité d’entraînement et le partage hiérarchique restent à examiner séparément. La fatigue ressentie demeure inconnue.

## Questions étudiées le 29 décembre

Le [classement de la variante sur Big](big_validation.md#classement-sans-terme-direct-dexposition) a été vérifié sans entraînement. E7 d’origine dépasse CQL de 0,94 % en NDCG@10. L’essai se situe 0,53 % sous CQL. E7 retrouve mieux les vidéos dont le thème vient de réapparaître dans le journal. Cela aide à comprendre le compromis entre reproduction du journal et diversité en simulation. Garder la variante comme diagnostic exploratoire hors du protocole final.

| Ordre initial | Comparaison à entraînement complet | Question |
|---|---|---|
| 1 | E8 face à E7 | Que change le retrait de la pénalité F dans la récompense, en gardant l’exposition dans Q ? |
| 2 | E3 face à E8, puis à E2 | Que change l’exposition à bonus de diversité égal ? Quel est l’effet du bonus seul ? |
| 3 | E6 face à E7 | Quelle est la contribution du partage parent–enfant et de sa régularisation ? |

Le [notebook Colab](colab_ablations.md) a produit les neuf modèles attendus. Les calculs ont duré 12 h 44 min 45 s sur T4, contre une estimation de 12 h 42. [Résultats des trois comparaisons](ablations_big.md). Small reste fermé jusqu’à la revue, au choix du protocole et à l’accord explicite du propriétaire.

## Reproduction

[Résultats](http://127.0.0.1:5174/results) présente les mesures dans « Sessions simulées · Big ». Les fichiers locaux sont sous `artifacts/contextual/colab-v1/`. Le manifeste vérifie les empreintes des traces compressées, du protocole et des profils. Le dossier `summary/` contient les mesures par profil, `results.csv`, `aggregate.json` et leur manifeste. Le diagnostic séparé figure dans `exposure_probe.json`. Conserver les traces individuelles hors Git.

Les commandes ci-dessous nécessitent les six checkpoints vérifiés et les partitions préparées. Pour une nouvelle exécution sous PowerShell, utiliser un identifiant inédit. Les scripts refusent d’écraser un export.

```powershell
$py = '.\.venv\Scripts\python.exe'
$runs = 'colab-full-E2-42 colab-full-E7-42 colab-full-E2-73 colab-full-E7-73 colab-full-E2-101 colab-full-E7-101'.Split(' ')
$id = 'colab-reproduction-01'
& $py -B -m ai_engine.rec_lab.cli contextual --real --runs $runs --output $id
& $py -B -m ai_engine.rec_lab.cli summarize-contextual --real --output $id
& $py -B scripts/context_probe.py $id
& $py -B scripts/context_rollout_probe.py $id e7-no-direct-reproduction
```

L’exécution de référence a simulé 165 216 sessions de 20 décisions en 439,88 secondes sur CPU, hors agrégation et diagnostic. Empreinte du protocole contextuel `0ff4b723688b546dcabe7f04292236ca39ab27347550dbfdcde2e4096ca1e770`. Les sorties de Big, du replay et du Live restent séparées.

Le second diagnostic a produit 41 304 sessions supplémentaires, soit 826 080 décisions en 135,81 secondes sur CPU, agrégation comprise. Les fichiers locaux sont dans `artifacts/contextual_probes/e7-no-direct-v1/`. Les 18 mesures et les comparaisons sont dans `aggregate.json` et `results.csv`. Les fichiers NPZ contiennent les six traces et les mesures par profil. Conserver `protocol.json` et `manifest.json` avec la référence `colab-v1`. Ce diagnostic reste séparé des quatre politiques dans l’interface.

Pour reproduire ce seul diagnostic à partir des traces déjà présentes, utiliser `& $py -B scripts/context_rollout_probe.py colab-v1 e7-no-direct-reproduction` avec un nom de sortie disponible.
