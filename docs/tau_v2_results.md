# Résultats des trois têtes AHSA sur Big · 29 décembre 2026

**P7 reste partielle.** Sur la graine 42, V2 obtient l’erreur quadratique moyenne la plus faible face aux deux témoins entraînés. Le gain relatif est de **0,445 % face à 30 s fixes** et de **0,235 % face à la tête par catégorie**. Les intervalles appariés de ces deux écarts sont entièrement négatifs. En revanche, **96,63 % des temps de V2 atteignent une borne**. Une meilleure prédiction de visionnage ne démontre ni une récupération physiologique ni une amélioration du classement. Aucun critique Q n’a été entraîné avec ces têtes.

## Résultats du protocole annoncé

Le [notebook et son protocole](colab_tau_v2.md) réutilisent l’encodeur et le juge E7-42 gelés. Les 32 partitions train couvrent 9 248 492 interactions de 7 176 profils. Les 32 partitions de validation couvrent 1 156 061 interactions de 6 884 profils. Deux époques et 96 372 mises à jour par tête. Le temps cumulé des trois calculs sur Tesla T4 est de 3 435,68 s, soit environ **57 min 16 s**, hors préparation et export. PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18.

| Tête | Époque retenue | MSE par événement ↓ | MAE par événement ↓ | MSE par profil ↓ | Temps T4 |
|---|---:|---:|---:|---:|---:|
| AHSA-V2 | 1 | 0,057893865 | 0,182936785 | 0,065918349 | 21 min 08 s |
| AHSA-Fixe 30 s | 2 | 0,058152363 | 0,184190462 | 0,066101971 | 16 min 08 s |
| AHSA-Catégorie | 2 | 0,058030499 | 0,183509723 | 0,066043893 | 20 min 00 s |

La sélection utilise la première époque qui minimise la MSE de validation avec régularisation hiérarchique. La comparaison principale utilise la MSE sans cette régularisation. La MAE est l’erreur absolue moyenne sur le visionnage normalisé. La pondération par événement donne plus de poids aux profils actifs. Les moyennes par profil donnent le même poids à chaque personne.

| Écart V2 moins témoin | Estimation | Intervalle descriptif à 95 % |
|---|---:|---:|
| MSE par événement face à Fixe | −0,00025850 | [−0,00030461, −0,00017819] |
| MSE par événement face à Catégorie | −0,00013663 | [−0,00017975, −0,00006174] |
| MSE par profil face à Fixe | −0,00018362 | [−0,00019710, −0,00016952] |
| MSE par profil face à Catégorie | −0,00012554 | [−0,00013715, −0,00011307] |
| MAE par événement face à Fixe | −0,00125368 | [−0,00137774, −0,00104927] |
| MAE par événement face à Catégorie | −0,00057294 | [−0,00068470, −0,00038170] |

Les 1 000 tirages avec remise de profils sont appariés, graine de bootstrap 2026. Les intervalles décrivent la variabilité entre profils pour ces poids. La variabilité entre entraînements reste inconnue. La validation Big a déjà servi à choisir les variantes et les époques. Les deux témoins ont été réentraînés, contrairement aux [modifications de τ à poids fixes](tau_sensitivity.md). La tête par catégorie apprend les temps hiérarchiques sans décalage personnel ni interaction dans τ. La prédiction de sensibilité tient compte de l’état dans les trois têtes.

## Bornes aux deux époques

Chaque couple état–catégorie est compté une fois dans les 20 dernières positions de l’historique, ancêtres inclus et remplissage exclu. Cela représente 22 626 807 couples dans 1 051 538 états actifs. Les quantiles utilisent 2 048 classes logarithmiques et la tolérance relative aux bornes est de 10⁻⁶. Les pourcentages ne représentent pas des proportions d’utilisateurs.

| Tête | Époque | MSE | À 15 s | À 3 600 s | Médiane en s |
|---|---:|---:|---:|---:|---:|
| V2 | **1** | 0,057893865 | 78,7377 % | 17,8935 % | 15 |
| V2 | 2 | 0,057914687 | 74,6841 % | 15,8657 % | 15 |
| Fixe | 1 | 0,058152955 | 0 % | 0 % | 30 |
| Fixe | **2** | 0,058152363 | 0 % | 0 % | 30 |
| Catégorie | 1 | 0,058151138 | 0 % | 0 % | 189,87 |
| Catégorie | **2** | 0,058030499 | 0 % | 10,9575 % | 1 478,65 |

La [version v1](tau_validation.md) plafonnait à 99,9903 % au minimum. Dans V2 retenue, 17 815 819 couples atteignent le minimum et 4 048 737 le maximum. Seuls 762 251 couples, soit 3,37 %, se situent entre les bornes. La seconde époque réduit ce blocage à 90,55 % aux deux bornes combinées, mais sa MSE se dégrade. L’époque 1 reste sélectionnée.

## Contrôle des prédictions sur le PC

Le parcours complet en inférence sur CPU a pris 262 s. Les 6 884 profils, les effectifs par profil et les empreintes ordonnées des 32 partitions concordent. Le plus grand écart absolu entre MSE globale CPU et Colab est inférieur à 1,7 × 10⁻¹⁰. L’écart maximal sur les moyennes d’erreurs par profil est inférieur à 3,63 × 10⁻⁷. Le CPU compte un couple V2 de plus au minimum, soit 17 815 820 sur 22 626 807. Les autres compteurs de bornes concordent. Les tableaux principaux reprennent les chiffres Colab. Les intervalles ont été reproduits séparément à partir des checkpoints et des prédictions locales.

| Groupe de validation Big | Événements | MSE V2 | MSE Fixe | MSE Catégorie |
|---|---:|---:|---:|---:|
| Thème commun revu en 60 s au plus | 77 240 | 0,04675164 | 0,04635720 | 0,04634866 |
| Thème commun revu après plus de 60 s | 546 827 | 0,05079193 | 0,05139414 | 0,05113771 |
| Aucune racine commune dans les 20 dernières positions | 531 994 | 0,06681155 | 0,06681155 | 0,06681155 |
| Au moins une catégorie connue de support train ≤ 100 | 5 017 | 0,08297568 | 0,08297127 | 0,08297531 |

Les trois premiers groupes forment une partition. Le groupe rare peut recouper chacun d’eux. Le délai est celui de la dernière exposition à une racine commune. Le gain global de V2 vient des retours après plus de 60 s. La MSE se dégrade sur les retours rapides. Sans racine commune, les trois prédictions coïncident. La MSE par profil est strictement inférieure pour V2 sur 4 646 profils face au témoin fixe et 4 372 face au témoin par catégorie, sur 6 884 au total.

## Quel terme fait varier τ ?

Ces contrôles après sélection modifient uniquement le calcul de τ dans des copies de la tête V2. Ils conservent le même encodeur et les mêmes prédictions de sensibilité à l’exposition. Aucun apprentissage supplémentaire.

| Contrôle sur la validation complète | À 15 s | À 3 600 s | MSE |
|---|---:|---:|---:|
| V2 retenue | 78,7377 % | 17,8935 % | 0,057893865 |
| Sans le décalage commun limité | 75,9516 % | 18,0248 % | 0,057893925 |
| Sans le produit entre représentation du profil et vecteur de catégorie | 0 % | 0 % | 0,058168326 |

L’interaction profil–catégorie explique le passage aux bornes dans les poids retenus. La retirer augmente la MSE. Cela ne prouve pas que la variation entre profils soit utile. Une interaction peut aussi produire une valeur presque constante par catégorie.

Pour séparer ces deux effets, le [contrôle du profil moyen](../scripts/probe_tau_v2_profile.py) remplace l’état personnel par la moyenne des états actifs du train **uniquement dans le calcul de τ**. L’état courant reste utilisé dans le reste du réseau. Les deux échantillons déterministes sont ceux du diagnostic v1, soit 3 072 événements par partition, 98 304 événements par split, graine 2026 plus l’indice de partition. Le calcul de la moyenne utilise 91 707 états actifs du train. Les résultats suivants concernent seulement le sous-ensemble de validation, avec 6 764 profils.

- V2 donne une MSE de **0,057996201** et la copie avec profil moyen **0,057996193**. La différence V2 moins copie est de +8,19 × 10⁻⁹. L’intervalle descriptif apparié à 95 % [−6,11 × 10⁻⁹, +2,62 × 10⁻⁸] inclut zéro.
- Dans 4 823 couples actifs sur 1 921 657, soit 0,251 %, le rapport entre les deux temps atteint au moins deux dans un sens ou l’autre. Ce seuil descriptif ne mesure pas toutes les petites différences.

### Contrôle sur toute la validation

Le [second passage](../scripts/tau_v2_within_category.py) conserve le même profil moyen calculé exclusivement sur le train. Les 1 156 061 événements de validation incluent l’échantillon précédent. Ce contrôle utilise la même validation que la sélection des poids.

| Calcul du temps dans V2 | MSE par événement | MAE par événement |
|---|---:|---:|
| Profil courant | 0,057893865 | 0,182936786 |
| Profil moyen train | 0,057893812 | 0,182936750 |

L’écart de MSE V2 moins profil moyen vaut **+5,34 × 10⁻⁸**, avec un intervalle descriptif à 95 % [−2,10 × 10⁻⁹, +1,27 × 10⁻⁷]. En pondérant les profils à égalité, l’écart est de +1,79 × 10⁻⁷ [+4,38 × 10⁻⁹, +4,09 × 10⁻⁷], un très faible avantage au profil moyen. Seuls 56 460 des 22 626 807 temps actifs changent d’un facteur au moins deux (0,250 %).

Sur les 325 nœuds actifs de la taxonomie, la variance totale de log(τ) est de 4,45127. La moyenne des variances au sein de chaque catégorie, pondérée par les effectifs de couples actifs, vaut 0,00170649. **La variation interne aux catégories représente 0,0383 % de la variance totale et les différences entre leurs moyennes 99,9617 %.** La variation interne mélange les différences entre personnes et les changements d’état au fil des sessions. Ce pourcentage ne mesure pas une part causale du gain de MSE.

**Conclusion pour la revue.** V2 est la meilleure tête prédictive parmi les trois entraînements du pilote. Les temps obtenus se comportent surtout comme des durées propres à chaque catégorie. L’apport de la personnalisation de τ reste à établir. Conserver ce résultat et les quinze politiques. Je déconseille d’engager un entraînement CQL sur cette base avant la revue. Une question de recherche pour la suite est de savoir si une composante personnelle centrée par catégorie améliore la prédiction par rapport à un effet de catégorie comparable. Aucune mesure de répétition, de diversité ou de rétention ne découle de ces expériences. Small reste fermé. Le [contrôle complet](tau_separation.md) distingue désormais les écarts entre profils et les changements d’état au sein de chaque catégorie, puis examine séparément les répétitions avec le critique E7 historique. Small reste fermé.

## Provenance, reproduction et reprise

L’archive Drive contient l’export et 18 fichiers copiés séparément. Les 18 paires sont identiques octet par octet. Les deux inventaires, les CRC, l’index, les manifestes, les signatures des programmes, les poids gelés des témoins, les groupes de l’optimiseur, les pas, le calendrier et les deux époques ont été contrôlés. Les empreintes des ZIP ont été calculées à réception. Le propriétaire n’a pas transmis de SHA-256 par un canal séparé. Ces vérifications portent sur la cohérence, sans authentification externe.

| Élément | SHA-256 |
|---|---|
| `tau-v2-20261229T165306Z-1-001.zip` | `de60591656e71e3c86f2dae1ee80c91f3a208655ebe973ef30f8e41c92c5dd25` |
| `RecLab-Tau-V2-42-146f4bc896b7.zip` | `1aff6f1201c01b4060aa4db11ff8e793b6b07b20633d6f0e76ab78ac76243065` |
| `v2/ahsa_best.pt` | `1ef480dd7ff0a1cf49b6666745def6cb100baca51d6cd03bd131c5029b506b7c` |
| `fixed30/ahsa_best.pt` | `ae5ed2f923ae15511e06883f74d66908d12afede311f29a4fc3c1bbad5db132b` |
| `category/ahsa_best.pt` | `1009d8af10de75cf997598a8e99fe883c4d2fa59ff6bcbd1866bd1cb27ae61b2` |
| Initialisation de la prédiction, commune aux trois journaux Colab | `9a67aeb81f1998e9cc84c51d26aba6cc01d56862a8ec01e9d1a295b3b7f241a1` |

Le notebook se régénère à l’identique. L’initialisation sur CPU sous PyTorch 2.10.0 ne produit pas la même empreinte qu’en Colab. Les poids initiaux de prédiction ne sont pas exportés séparément. Les paramètres temporels communs restés gelés dans les deux témoins sont identiques entre témoins et à moins de 1,50 × 10⁻⁸ de leur initialisation locale. Les contrôles de prédiction utilisent directement les poids reçus. Seules les époques sélectionnées sont recalculées. L’époque 1 des deux témoins est documentée dans les journaux.

Le [programme de réception](../scripts/receive_tau_v2.py) accepte la copie Drive ou son ZIP interne. Le [programme de vérification](../scripts/review_tau_v2.py) contrôle les résultats et recalcule les intervalles. Sous `artifacts/tau_audits/colab-tau-42-v2/`, `source/` conserve les 20 fichiers, `validation.json` et `profiles.npz` les mesures CPU, `manifest.json` les empreintes et `report.json` la synthèse. Les poids et les traces par profil restent privés.

Sur le PC d’origine, la commande suivante vérifie la synthèse à partir des traces locales, sans réexécuter l’inférence.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/review_tau_v2.py --verify
```

Pour reproduire la réception et l’inférence dans un dossier neuf depuis la racine, avec les données et les poids d’origine disponibles, utiliser les deux commandes ci-dessous. Le premier script refuse une destination existante. Un fichier `cancel.flag` dans la destination arrête la lecture entre deux lots.

```powershell
& $py -B scripts/receive_tau_v2.py --dest artifacts/tau_audits/verification-v2
& $py -B scripts/review_tau_v2.py --dest artifacts/tau_audits/verification-v2
```

Le diagnostic complémentaire sur échantillon est conservé dans `mean_profile.json`. Le script `python -B scripts/probe_tau_v2_profile.py` a utilisé les empreintes historiques de `artifacts/tau_audits/tau-sensitivity-42-v1/offset_sources.json`. Il refuse de remplacer une sortie existante. L’empreinte du rapport principal vérifiée par une seconde lecture est `7404aeac62fb6041be81436d606419254cca89c4fcb97ed5f6c513404aa22d21`. Le passage complet par `python -B scripts/tau_v2_within_category.py` produit `mean_profile_full.json` en conservant le lien vers l’échantillon par son empreinte. Ces deux sorties privées sont séparées de la synthèse principale.
