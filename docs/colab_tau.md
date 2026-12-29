# Colab · AHSA seule sur Big · graine 42

**Calcul terminé et [résultats vérifiés](tau_validation.md).** Aucune relance nécessaire. L’archive de la graine 42 reste séparée des quinze politiques. Les étapes ci-dessous servent à la reproduction.

**[Ouvrir le notebook RecLab_Tau_42_Colab.ipynb](../notebooks/RecLab_Tau_42_Colab.ipynb)**. Le moteur et les configurations sont intégrés. Le propriétaire lance le calcul dans son Drive privé. Le notebook ne contient ni poids ni données du projet.

## Lancer le calcul

1. Ouvrir [Google Colab](https://colab.research.google.com/), importer le fichier `notebooks/RecLab_Tau_42_Colab.ipynb` puis choisir un GPU, idéalement une T4. Les deux entrées privées sont dans le tableau ci-dessous.
2. Garder `ACTION = "Entraîner"`, laisser `POIDS` vide et cliquer sur **Exécution → Tout exécuter**. Autoriser le montage de Drive. Le notebook vérifie toutes les entrées avant de lancer une seule phase AHSA.
3. Compter environ **21 minutes sur T4** d’après les 1 271 secondes de la phase AHSA d’origine. Le montage, le chargement, les mesures supplémentaires, les écritures et les éventuelles interruptions peuvent allonger la durée.
4. Récupérer `Mon Drive/RecLab/tau-v1/exports/RecLab-Tau-E7-42-….zip` et conserver le SHA-256 de la dernière cellule. Placer le ZIP intact à la racine de RS pour la vérification locale. L’option `TELECHARGER = True` demande en plus le téléchargement par le navigateur.

| Entrée | Emplacement dans Mon Drive | Copie sur le PC si nécessaire |
|---|---|---|
| Données des quinze références | `RecLab/RecLab-Big.zip` | `artifacts/colab/RecLab-Big.zip` |
| Meilleur checkpoint de la campagne initiale | `RecLab/colab-artifacts/runs/colab-full-E7-42/checkpoint_best.pt` | `artifacts/runs/colab-full-E7-42/checkpoint_best.pt` |

Si le dossier de la première campagne a été déplacé, le notebook accepte aussi le checkpoint dans `Mon Drive/RecLab/checkpoint_best.pt`. Si un fichier de ce nom existe, conserver les deux fichiers séparément et donner le chemin complet de la bonne copie dans `POIDS`. Le chemin du ZIP se règle avec `BIG_ZIP`. Le checkpoint attendu a une taille de 290 198 octets et le SHA-256 `f84b47ef03eaece86e250c5daa2bfc38487d9e778013823db53d55f0aa8bf924`. Son empreinte est vérifiée avant tout chargement.

## Vérifier, reprendre et exporter

- **Vérifier** contrôle le moteur, les empreintes, les 68 fichiers et les effectifs, puis lit un lot du train et un lot de validation sur CPU. Cette action n’écrit aucun résultat de campagne.
- **Entraîner** crée le dossier `Mon Drive/RecLab/tau-v1/colab-tau-E7-42-v1/`. Le calcul conserve un état toutes les 500 étapes et à la fin de chaque phase. Une interruption peut faire perdre les lots depuis la dernière sauvegarde. Fermer l’ancienne session, garder le même environnement et réexécuter toutes les cellules. Un résultat complet vérifié est réutilisé. En cas d’incompatibilité, préserver le dossier pour le diagnostic.
- **Exporter** relit le calcul terminé sans GPU ni données Big et contrôle l’archive. Elle contient `index.json`, `manifest.json`, `protocol.json`, `summary.json`, `epochs.json`, `ahsa_best.pt` et `checkpoint_last.pt`. Le premier fichier de poids contient uniquement la tête AHSA sélectionnée. Le second conserve aussi l’optimiseur, le calendrier, les générateurs aléatoires et la progression.

## Protocole du contrôle

Le [pilote court](tau_pilot.md) ne reproduisait pas le [blocage des temps de récupération](exposure_diagnostic.md). Le contrôle utilise les mêmes 32 partitions d’apprentissage et 32 de validation que les modèles Colab, soit 9 248 492 et 1 156 061 interactions. Les deux formats audités des manifestes sont reconnus. Le code normalise au besoin une copie temporaire des métadonnées. Le ZIP et les partitions restent inchangés.

La réinitialisation utilise la graine 42 et l’ordre de création E7 du moteur historique. L’encodeur et le juge sont rechargés et gelés. La tête historique est une référence de validation. **La seule modification d’apprentissage est une décroissance AdamW de zéro pour `ahsa.global_log`**. Les autres paramètres AHSA gardent 0,01. Même perte, partage hiérarchique, initialisation à 180 s, bornes, deux époques, lots de 192, taux initial de 0,001 et facteur de 0,95. La sélection utilise la perte de validation minimale. Le contrôle attend 96 372 mises à jour. Aucun entraînement CQL, aucune pondération de Q, aucun test Big ou Small.

À chaque époque, les deux têtes voient les mêmes états de validation. Vérifier les 22 626 807 couples état–catégorie sur 1 051 538 états avec historique actif. La référence historique atteint le minimum sur tous ces couples. Examiner les deux bornes, les quantiles estimés sur 2 048 classes logarithmiques, la MAE et le biais par événement, notamment pour les catégories rares (support train au plus 100) et les thèmes revus en 60 secondes. Une baisse de la proportion au minimum peut masquer une hausse au maximum. La comparaison sur une graine ne valide ni une politique complète ni un gain de diversité.

## Reproduction et contrôle local

Le notebook est généré par `python -B scripts/build_colab_tau.py` sur le PC équipé des références. SHA-256 du fichier livré, `9df6ad950b8856a624ae4d107a6117d85776c2e5121751402ba490606b899662`. Les essais CPU couvrent le mode Vérifier avec les entrées réelles et un montage Drive simulé, ainsi que l’entraînement, deux interruptions, la reprise et l’export sur fixture synthétique. Le propriétaire a exécuté le calcul sur T4. Le [bilan de réception](tau_validation.md) décrit le contrôle des poids, les empreintes et la reproduction de la validation Big sur CPU. Les anciens importeurs restent réservés aux campagnes précédentes.
