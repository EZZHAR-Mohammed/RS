# Colab · trois expériences τ V2 sur KuaiRec Big

**[Voir les résultats des trois expériences](tau_v2_results.md).** Les trois entraînements Colab sont terminés. Conserver le [notebook](../notebooks/RecLab_Tau_V2_42_Colab.ipynb) pour la reproduction. Aucune relance nécessaire.

## Lancer le notebook

1. Importer le fichier dans Google Colab. Choisir un GPU T4 dans **Exécution → Modifier le type d’exécution**.
2. Vérifier ces deux entrées sur le même Drive privé que pour τ v1. Conserver les originaux.

| Entrée | Emplacement sur Drive | Copie locale si nécessaire |
|---|---|---|
| Big | `Mon Drive/RecLab/RecLab-Big.zip` | `artifacts/colab/RecLab-Big.zip` |
| E7-42 d’origine | `Mon Drive/RecLab/colab-artifacts/runs/colab-full-E7-42/checkpoint_best.pt` | `artifacts/runs/colab-full-E7-42/checkpoint_best.pt` |

3. Conserver **Entraîner**, laisser `POIDS` vide, puis choisir **Exécution → Tout exécuter** et autoriser le montage du Drive. Le notebook accepte aussi `Mon Drive/RecLab/checkpoint_best.pt`. Pour un autre emplacement, indiquer le chemin exact dans `BIG_ZIP` ou `POIDS`. L’empreinte attendue du checkpoint est `f84b47ef03eaece86e250c5daa2bfc38487d9e778013823db53d55f0aa8bf924`. Le ZIP des sorties τ v1 reste sur le PC.
4. Prévoir **environ 1 h 03 sur T4**, plus la préparation, les sauvegardes et la comparaison finale. C’est une extrapolation de trois fois les 1 265 s mesurées pour [τ v1](tau_validation.md). Le temps GPU effectif peut varier. Pour contrôler uniquement les entrées sur CPU, choisir **Vérifier**.
5. Quand les deux tableaux apparaissent, télécharger l’unique fichier `Mon Drive/RecLab/tau-v2/exports/RecLab-Tau-V2-42-….zip`. L’option `TELECHARGER` active le téléchargement depuis le navigateur. Déposer le ZIP intact à la racine de RS sur le PC. Conserver séparément le SHA-256 affiché pour comparaison.

## Reprise et sorties

Utiliser une seule session à la fois. Le programme écrit sous `Mon Drive/RecLab/tau-v2/` dans `v2/`, `fixed30/` puis `category/`. Chaque dossier conserve un état toutes les 500 étapes et à chaque changement de phase. Pour une pause volontaire, déposer `cancel.flag` dans `tau-v2/`, attendre l’arrêt puis retirer ce fichier avant la reprise. Une déconnexion peut faire perdre les lots depuis la dernière sauvegarde.

En cas de coupure, reprendre par **Entraîner → Tout exécuter** avec le même environnement logiciel et matériel. Les têtes terminées sont vérifiées et réutilisées. Une incompatibilité arrête la reprise. Préserver le dossier pour diagnostic. **Exporter** relit les trois sorties complètes sans GPU ni données et vérifie le ZIP. L’export ne remplace pas les quinze politiques.

## Comparaison scientifique

Le [diagnostic de sensibilité](tau_sensitivity.md) a motivé le choix des témoins. Même encodeur E7-42 et même juge gelés. Les trois têtes AHSA sont initialisées à neuf avec la graine 42. Les paramètres initiaux de prédiction sont identiques. La sensibilité à l’exposition dépend de l’état dans les trois têtes. La comparaison porte sur la personnalisation de τ.

| Tête | Calcul avant les bornes de 15 et 3 600 secondes |
|---|---|
| AHSA-V2 | Base logarithmique apprise + somme des effets du chemin hiérarchique + interaction profil–catégorie + décalage limité `L × tanh(user(z) / L)`, avec `L = log(2)` |
| AHSA-Fixe | τ vaut exactement 30 s. Seul le réseau de sensibilité est entraîné. |
| AHSA-Catégorie | Base logarithmique apprise + somme des effets du chemin, sans décalage partagé ni interaction avec le profil dans τ |

Les deux bases apprises commencent à 180 s. Le facteur dû au seul décalage partagé reste entre ½ et 2. Les autres composantes peuvent encore amener τ sur une borne. Le témoin fixe à 30 s est proche de la médiane de 34 s du diagnostic à poids fixes. La validation Big a déjà servi à faire ces choix. Cette campagne à une graine est exploratoire.

Le notebook vérifie le moteur, les configurations, les 68 fichiers Big et les poids de référence avant tout entraînement. Les trois expériences utilisent les mêmes 32 partitions train et 32 de validation, soit 9 248 492 et 1 156 061 événements. Deux époques, lots de 192 au plus, 96 372 mises à jour par tête. AdamW à 0,001 puis 0,00095 applique une décroissance de 0,01 sauf sur la base logarithmique. La perte de validation est la MSE augmentée de la régularisation hiérarchique, nulle dans le témoin fixe. La première époque minimisant cette perte est conservée pour chaque tête.

Le critère principal pour comparer les trois têtes sélectionnées est la **MSE par événement** sur le visionnage normalisé. Le bilan comporte aussi la MAE, les moyennes par profil, les bornes, les quantiles et les erreurs sur les événements rares et récents. Les écarts V2 moins témoin sont calculés par événement et par profil sur les 6 884 profils appariés. Les intervalles à 95 % utilisent 1 000 rééchantillonnages de profils avec remise, graine 2026. Ils ne mesurent pas la variabilité entre entraînements. Examiner simultanément les erreurs, les bornes et les limites avant toute décision. Aucune mesure de diversité ou de classement CQL ici. Les tests finaux restent fermés.

## Réception et vérifications

L’archive attendue comprend **20 fichiers**. Chacune des trois expériences fournit `protocol.json`, `epochs.json`, `summary.json`, `manifest.json`, `ahsa_best.pt` et `checkpoint_last.pt`. Au premier niveau figurent `index.json` et `comparison.json`. Les checkpoints de reprise contiennent les sommes d’erreurs par profil utilisées pour le bootstrap. Conserver l’archive privée. Ne pas utiliser les importeurs des campagnes précédentes.

Au retour, vérifier le SHA-256 externe si disponible, l’inventaire et les empreintes internes. Recharger les poids avec la [classe Trial](../scripts/colab_tau_v2.py) et la variante inscrite dans chaque protocole. Contrôler les deux époques, le budget, l’initialisation, les groupes de paramètres, les environnements et l’ordre de validation. L’empreinte des couples effectif de profils et SHA-256 de chaque partition ordonnée est `823611cecc1e2e017a9e9bb28668a42514bc4ece4962f70ebd73d7933ca48000`. Recalculer la validation et les comparaisons avant de conclure. Aucun lancement CQL ou ouverture de Small n’est impliqué par cette réception.

Le [générateur](../scripts/build_colab_tau_v2.py) reproduit le notebook sur le poste équipé des références. SHA-256 du notebook livré, `c86a229b8ac06c560707759b05a3a0fd91331158b8ef3f034763417cb3392114`.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/build_colab_tau_v2.py
& $py -B -m pytest -q -p no:cacheprovider ai_engine/tests/test_colab_tau_v2.py
```

Les onze cellules ont passé la validation Jupyter. Le mode **Vérifier** a réussi sur CPU avec les entrées Big réelles et un montage Drive simulé. Sur fixture synthétique, les trois entraînements, la reprise après quatre interruptions, l’export et le tableau final ont été contrôlés. Le propriétaire a ensuite fourni le ZIP des trois expériences sur T4. Le [bilan de réception](tau_v2_results.md) détaille les contrôles et les limites de la comparaison.
