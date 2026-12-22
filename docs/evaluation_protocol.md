# Protocole de validation v0.2 · test final fermé

Ce document décrit le pilote réalisé, sans valeur de préenregistrement du test final. Aucun `frozen.json` réel n’a été créé. Les hypothèses RQ1–RQ5 restent celles de PROJECT_SPEC v1.0. Les résultats de validation servent au développement. Ils ont aussi déterminé les checkpoints retenus.

## Échantillon et apprentissage

Sur chaque partition Big, prendre les premières interactions par utilisateur, au plus 100 dans le train et 20 en validation. Trier par `hash(user_id,2026)` de DuckDB 1.5.6, puis par identifiant et index chronologique. Garder respectivement 10 000 et 1 024 lignes, soit 100 et 53 utilisateurs. Le dernier profil peut être incomplet. Le découpage écrête les sessions longues et privilégie les débuts de partition. Aucune prétention de représentativité. Les utilisateurs peuvent apparaître dans les deux partitions chronologiques. Les scalers, popularités, durées et supports de catégories proviennent du train Big entier. Seule l’optimisation des poids est limitée au sous-ensemble.

Pour E2 et E7, exécuter les graines 42, 73 et 101. Pour les contrôles E1–E8, graine 42 commune. Même configuration de base dans `configs/ahsa_cql.yaml`, `baseline.yaml` et `data.yaml`. Deux époques par phase, lots de 64, représentation 32, GRU à deux couches sur les 20 dernières interactions, pooling temporel sur 100. La projection utilise les textes MiniLM multilingues gelés et les catégories. Les rangs supervisés utilisent l’action observée et 31 autres candidats. Sélection du minimum de perte de validation par phase.

Les expositions sont recalculées à chaque décision sur 20 événements passés selon le profil causal courant. Les temps sont en secondes. τ fixe vaut 180 s pour E4 et E5. Les autres τ appris sont bornés entre 15 et 3 600 s. E6 utilise des incréments indépendants, E7 et E8 les cumulent sur les préfixes et les régularisent selon le support. La différence de prédiction de visionnage avec et sans exposition n’identifie aucun effet causal.

La récompense de E2 est le ratio normalisé observé. E3–E8 ajoutent 0,1 fois le bonus de diversité, E4–E7 retranchent 0,1 fois la pénalité AHSA. La projection et les têtes de feedback sont gelées pendant l’apprentissage de Q. CQL discret emploie un logsumexp approximé sur 32 actions incluant l’action observée. La cible Double DQN utilise un autre échantillon indépendant. γ vaut 0,95, Polyak 0,005 et α 0,5 sauf E1 où α est nul. L’échantillonnage est sans répétition au sein de chaque panneau. Le catalogue admissible est celui du train complet, sans filtre de date de sortie fiable.

## Validation hors replay

Pour chaque événement, classer l’action observée et 127 autres vidéos du catalogue train. Inclure la cible même pour un nouvel item. Les candidats sont identiques pour les politiques et les graines, avec générateur 2026 et départage aléatoire indépendant 2027. Une empreinte de toute la séquence de candidats contrôle cette égalité. Les observations antérieures de validation peuvent alimenter l’état. La cible courante ne participe pas au calcul de l’état. Popularity classe par nombre d’interactions train et Greedy par la tête supervisée de E2 de même graine.

Calculer HR, Recall et NDCG aux rangs 5, 10, 20. Une seule cible rend HR et Recall identiques. Calculer MAE, RMSE et biais sur le ratio normalisé. Mesurer chaque indicateur par utilisateur, puis moyenner les utilisateurs. Calculer les écarts signés relativement à E2 pour les mêmes profils et graines. Les IC descriptifs à 95 % utilisent 1 000 rééchantillonnages de profils avec remise, graine 2026. Pour la synthèse, moyenner les graines par utilisateur avant bootstrap. Rapporter séparément l’écart-type entre moyennes des graines avec correction de Bessel. Une seule graine donne une dispersion indisponible.

Les diagnostics par événement incluent le biais par décile fixe de prédiction, les profondeurs connues, le support minimal des nœuds connus, les items nouveaux et le délai depuis la dernière racine partagée dans l’historique disponible (jusqu’à 60 s, au-delà, aucune). Distinguer ces diagnostics sans IC des résultats par profil.

## Contrôles effectués sur le pilote

Commande `python -m ai_engine.rec_lab.cli readiness --real --runs pilot-E2-42 pilot-E2-73 pilot-E2-101 --output pilot-v1`. Le fichier `artifacts/diagnostics/pilot-v1/readiness.json` donne les erreurs, biais et courbes de calibration. Le juge MLP indépendant de la tête AHSA et de Q est comparé à une moyenne statique des ratios normalisés par tranche de durée nominale (médiane des durées de l’article sur le train). Ajustement sur les mêmes 10 000 lignes train du pilote. Les tranches de moins de 100 exemples et les items de durée inconnue utilisent la moyenne globale.

|Graine|MAE du juge|MAE statique|IC apparié à 95 % de la différence juge moins statique|
|---|---:|---:|---|
|42|0,23023|0,23010|[−0,00527, 0,00531]|
|73|0,22814|0,23010|[−0,00774, 0,00333]|
|101|0,22934|0,23010|[−0,00642, 0,00454]|

Les 53 profils, chacun de même poids, ne permettent pas de conclure à la supériorité du juge. Les sorties contextuelles sont des prédictions exploratoires. Les erreurs sont aussi ventilées par délai et par nouveauté. Refaire ces contrôles avec les juges complets avant toute conclusion.

## Replay Small retenu le 22 décembre 2026

Le décompte de support n’utilise que les identifiants, les horodatages et la popularité train. Parmi 4 676 570 lignes, 181 992 n’ont pas d’horodatage et 4 668 108 concernent un item du train. Cette dernière catégorie inclut encore les temps manquants. Le filtre strict après le train donne 144 832 paires, dont 153 profils avec au moins 128 items. Après la validation, il reste 53 042 paires et aucun profil de cette taille. Aucun label réservé n’a servi au choix.

Le propriétaire a retenu le second seuil, `ts > 1598881819.866`. Exclure les profils avec moins de 20 vidéos admissibles. **1 379 profils et 52 533 paires**, de 20 à 106 actions par profil. Toutes sont conservées sous le plafond de 128. SHA-256 de la représentation JSON triée du masque, `7ca5bfa807d1e6237bbcdf77efa060921c7e6f054975901e9cd55635d6c84bf8`. Départage par permutation déterministe (graine, profil). Chaque politique repart d’un historique vide, avance 20 fois sans remplacement et reçoit uniquement le retour de son choix. Les profils exclus n’ont aucune récompense imputée. La sélection de paires observables reste un biais. L’ordre simulé ne rend pas les retours statiques causaux.

Critères principaux prévus par utilisateur, ratio brut moyen et diversité ILD entre ensembles de racines connues. Mesures complémentaires, ratio normalisé, somme brute et actualisée, répétitions par niveau, entropie, couverture et temps d’inférence. E2 et E7, Popularity et Greedy de E2. Comparaisons par graine et bootstrap apparié des profils. Pondération égale des profils et moyenne des graines pour la synthèse. Aucun gain de rétention déduit du seul simulateur.

## Avant le test final

La campagne complète E2/E7 emploie des lots de 192, deux époques par phase et l’intégralité du train et de la validation. La validation parcourt les fichiers de profils séparément, vérifie leurs empreintes et refuse les profils fragmentés. Les générateurs de candidats et de départage restent continus entre fichiers. La simulation contextuelle utilise le ratio normalisé prédit multiplié par la durée nominale plus deux secondes. Étudier cette approximation et relire les diagnostics complets avant le gel. La CLI refuse un gel fondé sur le pilote. Aucun résultat Live ne participe aux comparaisons.
