# Test final de RecLab AI sur KuaiRec Small

**29 décembre 2026 · Test exécuté et contrôlé · Protocole v0.4.** Au terme de 20 choix, les vidéos sélectionnées par AHSA-CQL ont un ratio de visionnage historique légèrement plus élevé que celles de CQL. Leur diversité thématique est plus faible. La règle fixée avant ouverture donne un **compromis** (`trade_off`). Aucun des deux modèles ne l’emporte sur les deux critères.

[Voir les résultats dans l’application locale](http://127.0.0.1:5175/results) · [84 lignes de mesures et intervalles](paper/small_metrics.csv) · [Article](paper/article.pdf) · [Mémoire](memoire.md) · [Démo](demo.md)

## Réponse principale

Pour 1 379 profils appariés aux trois graines sur les deux critères, une hausse est favorable. Les deux intervalles ajustés excluent zéro, dans des directions opposées.

| Critère | CQL E2 | AHSA-CQL E7 | E7 − E2 | IC ajusté à 97,5 % | Variation relative |
|---|---:|---:|---:|---:|---:|
| Ratio brut moyen | 0,931854 | 0,935188 | +0,003334 | [+0,001331 à +0,005270] | +0,358 % |
| Diversité ILD | 0,859421 | 0,848550 | −0,010871 | [−0,011762 à −0,009996] | −1,265 % |

Le gain relatif de 0,358 % correspond à environ 0,33 point sur une échelle où 1 représente une lecture de durée égale à celle de la vidéo. Un ratio brut peut dépasser 1. Cette mesure ne permet pas de convertir l’écart en minutes ou en satisfaction. Elle reste sensible aux très longues lectures. Le ratio normalisé, plafonné d’après le train, augmente aussi légèrement de 0,000575, IC descriptif à 95 % [+0,000251 à +0,000933].

| Écart E7 − E2 | Graine 42 | Graine 73 | Graine 101 | Écart-type entre graines |
|---|---:|---:|---:|---:|
| Ratio brut | +0,002973 | +0,001869 | +0,005161 | 0,001675 |
| ILD | −0,012423 | −0,004839 | −0,015350 | 0,005425 |
| Répétition de racine, en points | +13,29 | +4,35 | +13,79 | 5,31 |

Le sens reste le même. L’amplitude de la baisse de diversité et de la hausse de répétition varie beaucoup. Les intervalles conditionnent sur ces trois modèles de chaque famille. Ils ne quantifient pas la variabilité de futurs entraînements.

## Ce qu’apportent les deux références

| Politique | Ratio brut | Ratio normalisé | ILD | Même thème à la suite | Couverture moyenne |
|---|---:|---:|---:|---:|---:|
| Popularity | 0,91116 | 0,39009 | **0,88897** | **16,50 %** | **99,42 %** |
| Greedy | **1,10505** | **0,42159** | 0,77562 | 27,71 % | 75,60 % |
| CQL | 0,93185 | 0,39248 | 0,85942 | 19,54 % | 90,56 % |
| AHSA-CQL | 0,93519 | 0,39305 | 0,84855 | 30,01 % | 89,83 % |

Greedy maximise la prédiction immédiate d’E2 et obtient le plus fort visionnage historique avec la plus faible ILD. Popularity couvre presque toutes les vidéos sur l’ensemble des profils. Les choix disponibles diffèrent selon le profil et chaque politique doit remplir 20 places. Cette couverture ne se transpose donc pas à un catalogue ouvert.

**La répétition thématique augmente de 10,48 points avec E7** (IC descriptif à 95 % de +10,20 à +10,75). On passe d’environ une transition sur cinq à trois sur dix. L’entropie moyenne diminue de 0,0591 bit. La répétition au deuxième niveau augmente de 12,12 points. Au troisième, les moyennes individuelles reposent sur 1 282 profils pour E2 et 1 310 pour E7. Leur écart apparié est de +12,45 points sur 1 260 profils communs. Aucune vidéo ne revient dans une même session grâce au retrait après chaque choix.

Le [CSV](paper/small_metrics.csv) fournit tous les écarts appariés à CQL, les moyennes par graine dans l’ordre 42, 73, 101 et leur écart-type d’échantillon, les effectifs, les retours cumulés et actualisés, l’entropie, les répétitions, les latences et les intervalles descriptifs à 95 %. Les deux dernières colonnes sont réservées aux deux contrastes principaux. Les lignes `delta_` se lisent directement, surtout lorsque les dénominateurs varient.

## Ce qui a été mesuré

1. Le [gel](gel_replay.md) précède l’accord d’ouverture donné le 29 décembre. Les mentions « fermé » des documents historiques et du [texte gelé](evaluation_protocol.md) décrivent leur état à cette date. Leurs octets sont conservés.
2. La sélection conserve les paires postérieures à la validation Big avec vidéo connue du train et au moins 20 choix par profil. Les 52 533 paires admissibles portent sur 918 vidéos, de 20 à 106 par profil. Les quatre politiques partent à vide, partagent le masque et le départage par profil et graine. Les 12 profils qui épuisent exactement le catalogue restent inclus. Pour eux, la moyenne brute et l’ILD dépendent seulement de l’ensemble sélectionné.
3. Chaque politique fait 20 choix sans remise. Après la sélection, le simulateur révèle le retour historique fixe de la paire. Le ratio normalisé entre dans l’état et le temps avance de la durée nominale multipliée par le ratio brut, plus deux secondes. Aucun juge prédictif dans ce test. Le même retour ne peut pas changer avec l’ordre des vidéos.
4. L’ILD est la moyenne des distances de Jaccard entre ensembles de racines connues, sur au plus 190 paires par session. La répétition porte sur deux positions voisines renseignées. Les mesures manquantes restent absentes. La couverture divise les vidéos distinctes choisies par les 918 admissibles puis moyenne les graines.
5. Pour chaque critère, on moyenne les trois écarts dans chaque profil, puis les profils à poids égal. Les 1 000 rééchantillonnages appariés avec remise utilisent la graine 2026. Les quantiles 1,25 % et 98,75 % appliquent la correction de Bonferroni à deux critères, pour un risque familial nominal de 5 %. Aucun seuil pratique de non-infériorité ni score composite.

## Preuves et conservation

- 1 379 profils × 4 politiques × 3 graines = **16 548 sessions**. Les **330 960 décisions** sont des sélections sur un support partagé. Ce nombre ne représente pas autant de nouvelles observations indépendantes.
- Le script [review_final.py](../scripts/review_final.py) compare les poids et les manifestes, vérifie la synthèse, relit les traces et recalcule le masque respecté à chaque étape, la cohérence des retours d’une même paire, les effectifs, la couverture, le ratio brut, l’ILD et la répétition des racines. Il reproduit les deux effets et les bornes ajustées à 10⁻¹² près. Les 16 fichiers de l’archive privée du gel sont identiques. Les trois exports ont chacun 91 lignes avant agrégation.
- Les trois processus mono-fil se sont chevauchés sur le CPU i5-1135G7. Durées mesurées par l’évaluateur de 941,26 s, 896,40 s et 895,25 s respectivement. Le premier lanceur séquentiel a terminé la graine 42 puis a rencontré le répertoire de la graine 73 déjà en cours. Le garde-fou `FileExistsError` dans `compare.evaluate` a arrêté cette boucle avant tout second calcul. Les deux processus autonomes ont terminé normalement. Les trois manifestes distincts ont été agrégés une seule fois. Les médianes de calcul moyennées par session valent 3,68 ms pour E2 et 4,23 ms pour E7. Les latences dépendent de la charge locale et excluent la lecture du retour.
- Gel local `data/processed/real/frozen.json` de SHA-256 `7253ab471dd4c20f59699dbcb1b52494ab4c01cce2518031b836138cc3f396c1`. Exports privés sous `artifacts/exports/small-v04-{42,73,101}/`. Synthèse `artifacts/replays/small-v04/aggregate.json` de SHA-256 `bcb07357ec5e90a21ec4a8b48d88e7c15087979de3bcbf8130d13a64fc010296` et manifeste voisin. Ne partager aucune trace ni table par profil.
- Pour vérifier localement les résultats sans rejouer de politique, exécuter `python -B scripts/review_final.py` puis `python -B scripts/final_tables.py`. La seconde commande régénère le CSV et les tableaux et la figure en LaTeX à partir des agrégats et manifestes. Pour compiler le document, utiliser `tectonic docs/paper/article.tex`.

**Small a été consulté.** Ne plus l’utiliser comme test inédit pour choisir un modèle, corriger τ, ajuster le poids de l’exposition ou sélectionner une graine. Les observations ne démontrent ni réduction de fatigue, ni effet causal de l’ordre, ni rétention à long terme. Toute nouvelle validation confirmatoire exige un autre support indépendant.
