# Données de RecLab AI

Le projet distingue trois usages des données.

| Besoin | Fichiers nécessaires | Point de départ |
|---|---|---|
| Lire les résultats | Agrégat public, tableaux, figures | [Article](../docs/paper/article.pdf), [CSV des mesures](../docs/paper/small_metrics.csv), [synthèse JSON](../docs/paper/small_summary.json) |
| Tester toute l’application en local | Jeu synthétique généré, médias de test et base dédiée | [Installation locale](../README.md#installation-locale), puis `python scripts/lab.py setup` et `python scripts/lab.py serve` dans une nouvelle installation |
| Reproduire la préparation KuaiRec | KuaiRec 2.0, tables de catégories, encodeur texte et espace de stockage | [Instructions de préparation](../README.md#kuairec-20) et [protocole](../docs/protocol.md) |

Le [téléchargeur du projet](../ai_engine/rec_lab/data/acquire.py) contrôle les tailles et sommes de vérification des trois fichiers officiels de [Zenodo](https://zenodo.org/records/18164998). Voir également le [dépôt des auteurs de KuaiRec](https://github.com/chongminggao/KuaiRec). Le fichier `KuaiRec.zip` représente environ 432 Mo avant décompression. Les mentions de licence de l’archive et de la notice sont documentées dans le protocole. Aucune matrice d’interactions ni trace par profil n’est redistribuée.

Les données originales vont dans `raw/`, les caractéristiques dans `embeddings/` et les partitions calculées dans `processed/real/` ou `processed/fixture/`. Les répertoires sont générés localement. Le dépôt contient les scripts et paramètres nécessaires. La version du jeu utilisée est **KuaiRec 2.0**. KuaiRecV2 désigne un benchmark distinct.

Le [test Small déjà effectué](../docs/resultats_small.md) est réservé à la consultation. Les agrégats permettent de vérifier les chiffres sans exécuter de nouvelle évaluation.
