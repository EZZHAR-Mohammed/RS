# Entraîner les neuf ablations sur Colab

**Mise à jour du 29 décembre 2026.** Les neuf expériences ont été reçues et importées sur le PC. Leur durée cumulée mesurée est de 12 h 44 min 45 s. Consulter [le rapport des ablations](ablations_big.md) avant toute reproduction. Ne pas réexécuter le notebook pour consulter les résultats.

Ouvrir [RecLab_Ablations_Colab.ipynb](../notebooks/RecLab_Ablations_Colab.ipynb) dans Google Colab. Le moteur CUDA et les configurations sont intégrés. L’ancien `RecLab_Colab.ipynb` est réservé aux essais E2/E7.

## Lancement

1. Sur le PC, l’archive privée de données est `artifacts/colab/RecLab-Big.zip` (453 708 095 octets). Si elle existe déjà dans `Mon Drive/RecLab/`, la réutiliser. Sinon, la déposer dans ce dossier privé autorisé. La variable `BIG_ZIP` accepte aussi un autre chemin. Ne pas fournir le ZIP de résultats des six modèles.
2. Importer le fichier `.ipynb` dans [Google Colab](https://colab.research.google.com/), sélectionner un GPU, idéalement une T4. Choisir les paramètres dans la première cellule. Une seule session doit écrire dans le dossier de campagne.
3. **Exécuter toutes les cellules lance par défaut les neuf entraînements.** Autoriser le montage du Drive privé. Pour un contrôle préalable, choisir `ACTION = "Vérifier"`. Pour limiter la première session à une expérience, choisir `LIMITE = 1`.
4. Après une interruption, fermer la session précédente puis relancer le même notebook. Garder les mêmes paramètres et reprendre avec la même version de PyTorch et de CUDA. Une reprise compte pour une expérience dans la limite de session. Les calculs terminés sont vérifiés et ignorés.
5. La dernière cellule affiche le chemin du ZIP et son SHA-256. Pour obtenir à nouveau le ZIP sans lancer d’entraînement, choisir `ACTION = "Exporter"`. Le réglage `TELECHARGER = True` demande également le téléchargement dans le navigateur.

| Réglage | Valeur initiale | Effet |
|---|---|---|
| `ACTION` | `"Entraîner"` | Vérifie les données, lance ou reprend les expériences et exporte les résultats complets disponibles |
| `MODELES` | `"E8,E3,E6"` | Ordre des modèles, sélection possible par exemple `"E8"` |
| `GRAINES` | `"42,73,101"` | Ordre pour chaque modèle |
| `LIMITE` | `0` | Toutes les expériences restantes de la sélection |
| `TELECHARGER` | `False` | L’archive reste dans Drive |

Les références Colab sur T4 ont utilisé PyTorch 2.14.1+cu130 et CUDA 13.0. Un changement de version au démarrage d’un nouveau calcul est signalé et consigné. Chaque checkpoint conserve sa propre signature. Les estimations de 4 h 41 pour E8, 3 h 20 pour E3 et 4 h 41 pour E6 couvrent trois graines par variante. Ce total de 12 h 42 est une extrapolation des [temps mesurés](big_validation.md), hors préparation et interruptions. Les durées mesurées sont détaillées dans le rapport.

## Périmètre et contrôles

Les 64 partitions de transitions, le catalogue et les représentations de vidéos correspondent aux six modèles Colab. Le notebook reconnaît deux versions vérifiées des métadonnées. Il rétablit au besoin le format des manifestes Colab dans une copie temporaire, avec l’empreinte de provenance et le champ des titres d’origine. Les fichiers de données et l’archive source restent intacts.

- **Big train** comprend 9 248 492 événements et 7 176 profils. **Big validation** comprend 1 156 061 événements et 6 884 profils. Les interactions de test Big et Small sont exclues.
- Même configuration `full`, deux époques par phase, lots de 192, 31 autres candidats à l’entraînement, sélection sur perte de validation. Chaque expérience repart de sa graine ou de son propre checkpoint.
- **E8 face à E7** isole la pénalité F de la récompense. L’exposition reste dans Q. **E3 face à E8** étudie la représentation d’exposition à bonus de diversité égal. **E3 face à E2** étudie le bonus seul. **E6 face à E7** étudie le partage parent–enfant et sa régularisation. L’[essai de classement sans terme direct](big_validation.md#classement-sans-terme-direct-dexposition) reste distinct.

## Sorties à conserver

Sous `Mon Drive/RecLab/ablations-v1/`, conserver les dossiers `runs/colab-full-{E8,E3,E6}-{42,73,101}/`. Chaque dossier comprend notamment les poids de chaque phase, `checkpoint_best.pt`, `checkpoint_last.pt`, le manifeste, la configuration et les journaux. Une coupure peut faire perdre les lots depuis la dernière sauvegarde. En cas de dossier incomplet sans checkpoint valide, le conserver à part pour diagnostic. Ne pas relancer dans un dossier occupé par une autre session.

Le ZIP final `exports/RecLab-Ablations-09-sur-09-….zip` contient 105 fichiers de résultats et `index.json`. Une archive partielle ne contient que les expériences terminées. Déposer le ZIP complet à la racine du projet RS et fournir l’empreinte affichée. Le nouvel [importeur des ablations](../scripts/import_ablations.py) vérifie uniquement l’archive auditée le 29 décembre. Le script `scripts/import_colab.py` est réservé au ZIP initial E2/E7 dont l’empreinte est verrouillée. Ne pas lui substituer une nouvelle empreinte.

## Vérification locale du notebook

Sur le poste d’origine, `python -B scripts/build_colab_ablations.py` vérifie la reproduction depuis les six manifestes Colab et les sources de référence. Les [tests autonomes](../ai_engine/tests/test_colab_ablations.py) se lancent avec `python -B -m pytest -q ai_engine/tests/test_colab_ablations.py`. Le notebook contient les sources nécessaires à l’exécution sur Colab. Les données restent privées sur le poste d’origine.

Le 28 décembre 2026, la préparation a été vérifiée sur le vrai ZIP dans une copie temporaire avec montage Drive simulé. Une interruption suivie d’une reprise a reproduit les poids d’une exécution continue pour E8, E3 et E6 sur la fixture CPU. L’exécution sur GPU, la persistance réelle sur Drive et la reprise CUDA restent à vérifier. Aucune nouvelle expérience Big n’a été lancée sur le poste d’origine.
