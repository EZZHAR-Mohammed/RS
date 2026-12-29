# Contrôle de τ sur Big · résultat du 29 décembre 2026

**P7 reste partielle.** Le contrôle AHSA de la graine 42 est terminé. Exempter la base globale de la décroissance AdamW ne suffit pas à retrouver des temps de récupération personnalisés. Conserver la tête à titre expérimental. Je déconseille de poursuivre cette variante avec CQL ou les graines 73 et 101. Les quinze politiques de référence restent inchangées. Aucun test final n’a été ouvert.

## Ce que mesure le contrôle

Le [notebook](colab_tau.md) conserve l’encodeur et le juge de E7-42, réinitialise la tête AHSA et retire la décroissance AdamW sur `global_log` seulement. Les autres paramètres gardent 0,01. Le propriétaire a exécuté deux époques sur Tesla T4 avec PyTorch 2.14.1+cu130. Le calcul a pris 1 265,09 secondes, environ 21 min 05 s hors préparation et transfert. Le notebook enregistre 96 372 mises à jour par lots de 192 ou moins.

Les 32 partitions d’apprentissage et les 32 de validation correspondent à la campagne initiale sur KuaiRec Big. Elles contiennent respectivement 9 248 492 et 1 156 061 événements. Les 6 884 profils de validation donnent 1 051 538 états avec au moins une catégorie active. Chaque catégorie de l’historique des 20 dernières positions compte une fois par état, parents compris, hors remplissage. Cela donne 22 626 807 couples état–catégorie. La tolérance relative aux bornes est de 10⁻⁶.

| Mesure de validation | E7-42 d’origine | τ v1 époque 1 | τ v1 époque 2 retenue |
|---|---:|---:|---:|
| Base globale avant personnalisation, en secondes | 6,69 | 119,01 | 97,87 |
| Part à 15 s | 100 % | 99,8295 % | 99,9903 % |
| Couples au-dessus de 15 s | 0 | 38 578 | 2 204 |
| Part à 3 600 s | 0 % | 0 % | 0 % |
| Quantiles 5 %, 50 %, 95 % en secondes | 15, 15, 15 | 15, 15, 15 | 15, 15, 15 |
| États dont toutes les catégories sont à 15 s | 1 051 538 | 1 032 033 | 1 049 754 |
| Erreur absolue moyenne par événement | 0,18409927 | 0,18413391 | 0,18412441 |
| Biais moyen de prédiction | +0,00110914 | +0,00104439 | +0,00112576 |
| Erreur sur catégories rares, 5 017 événements | 0,23542313 | 0,23526305 | 0,23518406 |
| Erreur sur thème revu en 60 s, 77 240 événements | 0,15669552 | 0,15721581 | 0,15707206 |

Le critère prévu, erreur quadratique moyenne plus régularisation hiérarchique, sélectionne l’époque 2 avec 0,05814320 contre 0,05815010 à l’époque 1. L’époque 1 est documentée par le journal et l’état de reprise. Seule l’époque 2 dispose de poids exportés, identiques aux derniers poids. La base globale est l’exponentielle de l’ordonnée à l’origine avant les autres termes et les bornes. Elle peut donc être inférieure à 15 s.

L’erreur absolue moyenne (MAE) porte sur le visionnage normalisé. Une valeur plus basse est préférable. L’écart par événement entre v1 retenue et E7-42 vaut +0,00002515. Les catégories rares ont un support minimal connu au train d’au plus 100. Un thème récent désigne une racine partagée avec une des 20 positions passées depuis au plus 60 secondes. Ces deux sous-groupes peuvent se recouvrir.

## Recalcul sur CPU et origine du blocage

Les 32 partitions de validation ont été relues en 174 s environ sur le poste d’origine, avec PyTorch 2.10.0+cpu. Le contrôle reproduit les effectifs et les compteurs de bornes de la référence et de l’époque 2 à l’identique. La perte vaut 0,05814319. Les écarts de MAE et de biais par rapport à Colab sont inférieurs à 10⁻⁶ dans les trois groupes. Avec le même poids pour chaque profil, l’écart de MAE v1 moins référence vaut +0,00000423. L’intervalle descriptif à 95 % [−0,00000306, +0,00001382] inclut zéro. Les 1 000 rééchantillonnages appariés de profils utilisent la graine 2026. Ils ne mesurent pas l’incertitude entre entraînements.

Le modèle [AHSA](../ai_engine/rec_lab/models/saturation.py) additionne quatre termes avant de borner le logarithme de τ. Sur les couples actifs, la moyenne est de **4,584** pour la base, **−3,316** pour le décalage `user(z)` commun aux catégories d’un état, **−0,402** pour la composante hiérarchique et **+0,013** pour l’interaction entre profil et catégorie. La somme moyenne de 0,879 se situe très en dessous du seuil log(15) ≈ 2,708. Le vecteur `z` dépend de l’historique et de la position dans la session. Ce décalage peut donc changer au cours d’une session.

| Calcul à poids fixés, un changement par ligne | Part à la borne basse |
|---|---:|
| Tête v1 telle que livrée | 99,9903 % |
| Base ramenée à 180 s | 99,4902 % |
| Sans composante hiérarchique | 99,9075 % |
| Sans interaction profil–catégorie | 99,9954 % |
| Sans décalage commun `user(z)` | 0,0000486 % |

La décomposition retrouve bien le τ effectif du modèle. Le décalage commun explique l’essentiel du blocage arithmétique à ces poids. Ce constat ne permet pas d’attribuer la trajectoire d’apprentissage à une cause unique.

Des contrôles supplémentaires sur la même tête remplacent τ par une constante à l’inférence. Pour 15, 30, 60 et 180 secondes, les MAE par événement valent respectivement 0,18412441, 0,18411884, 0,18411477 et 0,18410277. Le résultat de v1 est pratiquement identique au premier contrôle. Ces essais exploratoires n’entraînent aucune variante et ne servent pas à sélectionner une nouvelle constante.

## Que se passe-t-il si on neutralise le décalage commun ?

Un [second calcul sur CPU](../scripts/probe_tau_offset.py) annule uniquement les poids de `user(z)` sur une copie de v1 et garde l’interaction profil–catégorie. Les 1 156 061 événements, leur ordre et les 6 884 profils ont été contrôlés à nouveau. La prédiction est recalculée sur les actions observées. Les quantiles s’appuient sur les mêmes 2 048 classes logarithmiques que le notebook.

| Mesure | v1 retenue | Copie sans décalage commun |
|---|---:|---:|
| Couples à 15 s | 22 624 603 | 11 |
| Couples à 3 600 s | 0 | 0 |
| Quantiles 5 %, 50 %, 95 % en secondes | 15, 15, 15 | 46,84, 67,95, 102,32 |
| MAE par événement | 0,18412441 | 0,18411436 |
| MAE sur catégories rares | 0,23518406 | 0,23510884 |
| MAE sur thème revu en 60 s | 0,15707206 | 0,15698438 |
| Perte de validation | 0,05814319 | 0,05815327 |

La dispersion réapparaît, mais la MAE reste légèrement au-dessus de E7-42 d’origine. La perte ayant servi à la sélection se dégrade. La différence moyenne de MAE par profil entre cette copie et v1 vaut −0,00000086, avec un intervalle descriptif à 95 % de [−0,00000571, +0,00000373]. Cette expérience ne démontre ni une meilleure personnalisation ni un gain en classement, diversité ou répétition. Aucun score Q n’a été réentraîné ou évalué ici.

**Suivi terminé le 29 décembre.** Le [diagnostic à poids fixes](tau_sensitivity.md) compare quatorze réglages avant toute décision de nouvel entraînement. La suite de ce paragraphe décrit la recommandation initiale.

**Suite proposée pour la revue.** Garder les quinze références et le résultat négatif. Avant tout autre calcul Colab, préciser comment contraindre le décalage commun lors de l’apprentissage et comment comparer la tête à un témoin à τ fixe, sur le même budget et avec le même encodeur. Suivre simultanément la perte, la MAE et les deux bornes. Une dispersion de τ seule ne démontre pas une amélioration prédictive. La validation Big a déjà servi à la sélection et à plusieurs diagnostics sur une seule graine pour v1. Small reste fermé.

## Provenance et reproduction

Le contrôle a vérifié les deux inventaires ZIP, les CRC, les six copies identiques, l’index, le manifeste, la signature du protocole, le code embarqué, les poids de référence, les lignes d’époque, les groupes d’AdamW, les pas enregistrés et le calendrier. Les empreintes des archives ont été calculées à réception. Aucune empreinte transmise séparément ne permet d’authentifier leur origine indépendamment. Les deux variantes connues des métadonnées locales sont gérées par le [générateur](../scripts/build_colab_ablations.py).

| Fichier ou référence | SHA-256 |
|---|---|
| `tau-v1-20261229T150459Z-1-001.zip` | `3b427050b0c89b0ea41b6533845fcc202b75b9de58af80e795a95e75919a5b57` |
| `tau-v1/exports/RecLab-Tau-E7-42-cc3d17626a4b.zip` | `9dcf0a461c2e17750fa3c8864272657e9895e95dba7f01c7fbaf45226e90acb6` |
| Poids E7-42 d’origine | `f84b47ef03eaece86e250c5daa2bfc38487d9e778013823db53d55f0aa8bf924` |
| `ahsa_best.pt` | `8654cf656de85196b95d42bd229f6b7c739cced6e6298817c9e6a01e2c7a3b02` |
| Événements de validation dans l’ordre de `full-main` | `a9a606cf4478ee5665eca048f2e73ff60c0d34c83c143c6881de48555a47e039` |

Le [script de contrôle](../scripts/review_colab_tau.py) s’exécute à la racine du poste d’origine avec les données Big et les références Colab. La première commande a servi à l’audit. Pour reproduire le calcul, utiliser la seconde avec un dossier neuf. Un dossier existant est refusé. Déposer un fichier `cancel.flag` dans la destination permet d’arrêter la lecture entre deux lots.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/review_colab_tau.py
& $py -B scripts/review_colab_tau.py --dest artifacts/tau_audits/verification-independante
```

Le répertoire privé `artifacts/tau_audits/colab-tau-E7-42-v1/` contient les sept fichiers de l’export dans `source/`, le rapport agrégé `report.json` et les empreintes dans `manifest.json`. La tête ne peut pas être servie seule comme politique. L’archive de transmission du code exclut les données, ces poids et le ZIP privé.

Après l’audit initial, `python -B scripts/probe_tau_offset.py` a produit le diagnostic complémentaire `artifacts/tau_audits/colab-tau-E7-42-v1-offset/report.json`. Il référence le rapport parent par son empreinte. Le script refuse une destination déjà présente. Pour le reproduire sur une autre copie équipée des données, conserver les mêmes chemins relatifs.
