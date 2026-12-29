# Démonstration locale de RecLab AI

Pour la soutenance, ouvrir [RecLab sur 5175](http://127.0.0.1:5175) depuis le PC d’origine. Si les services sont arrêtés, lancer `.\.venv\Scripts\python.exe -B scripts/lab.py serve --real --final`. Vérifier sur [l’état du service](http://127.0.0.1:5175/health) les indicateurs `worker=true`, `dataset_ready=true`, `final_report=true`, `replay=false`. Les ports 5174 et 5173 restent ceux de la validation Big et de la fixture respectivement.

## Parcours de soutenance en cinq minutes

1. **45 secondes.** Poser la question de la [présentation](soutenance.pdf) et ouvrir la vue d’ensemble. Les flèches gauche et droite permettent de naviguer dans [le diaporama HTML](soutenance.html) ouvert localement.
2. **Une minute.** Dans [Simulation](http://127.0.0.1:5175/simulation), choisir le simulateur contextuel, Complet · Colab, graine 73, CQL et AHSA-CQL et 20 décisions. Créer la simulation. Avancer de deux étapes puis choisir « Jusqu’à la fin ». Observer les bandes de couleur et les transitions thématiques communes. Revenir à un choix via le curseur. Une session particulière peut être atypique.
3. **Une minute.** Cliquer sur le lien d’une décision AHSA-CQL. Comparer le Q et le candidat suivant, le ratio estimé et la pénalité F. Dans la courbe pédagogique, placer le délai à 60 s et τ à 60 s. Il reste 36,8 % d’une exposition. Modifier le délai et restaurer la référence du modèle. Cette manipulation ne recalcule ni scores ni poids.
4. **Une minute et demie.** Dans [Résultats](http://127.0.0.1:5175/results), expliquer les deux intervalles ajustés, ouvrir les trois graines puis les quatre politiques. Montrer les répétitions, Greedy et Popularity. Exporter la synthèse JSON. Le test Small utilise des observations historiques fixes. Les simulations précédentes utilisaient des prédictions.
5. **45 secondes.** Conclure sur le compromis, la difficulté d’identifier la fatigue, le rôle du poids appris de l’exposition et la nécessité d’un nouvel échantillon pour une future politique. Pour une présentation sans serveur, utiliser le [PDF du mémoire](memoire.pdf), le [rapport du test](resultats_small.md) et les diapositives. Aucun entraînement nécessaire.

## Fil vidéo

1. Ouvrir [Fil vidéo](http://127.0.0.1:5174/feed). Vérifier le badge Live, le choix du modèle et les crédits. Choisir Animaux, lire les conditions, cocher la case et démarrer. Le navigateur conserve la clé dans cet onglet. Les 14 films Commons sont indépendants des identifiants historiques KuaiRec.
2. Examiner la première décision dans AI Inspector. L’historique vide donne une exposition nulle. Le pilote E7-42 est un transfert expérimental, conditionné par le texte, la durée et une correspondance de catégories. La prédiction normalisée ne mesure aucune satisfaction.
3. Mettre en pause avec Espace sur le lecteur. Déplacer la tête de lecture et vérifier que le temps actif ne progresse pas pendant la pause. Relire si souhaité. Cliquer sur J’aime et Sauvegarder puis passer par flèche bas, bouton ou balayage vertical. La sauvegarde marque le retour dans la session.
4. Comparer les scores, alternatives, niveaux, temps de récupération et expositions de la deuxième décision. Recharger l’onglet et retrouver l’historique confirmé en base. Tester « Pas intéressé » ou le masquage d’un thème. Terminer en enregistrant le dernier retour, puis supprimer la session.
5. Recommencer avec la référence thématique. Elle continue à fonctionner sans prédictions neuronales. Si certains clips ne sont plus disponibles, contrôler leurs empreintes et leur statut d’approbation.

Le score thématique vaut `1/(1+n) + 1,5 P + L − 3 R`. Pour la racine de la vidéo, n compte les expositions antérieures, P indique une préférence initiale, L un avis positif et R un rejet antérieur. Le modèle expérimental ajoute `0,5 tanh(Q)`. Les vidéos vues et les thèmes masqués sont exclus. Un rejet écarte aussi la famille partageant le préfixe de deux niveaux. La limite de 20 décisions peut être atteinte plus tôt par épuisement du catalogue. Le classement ne met jamais à jour les poids. Les événements sont envoyés au changement de vidéo ou à l’arrêt explicite. Une réponse perdue peut être redemandée avec le même identifiant.

## Expérience scientifique

1. Dans **Vue d’ensemble**, identifier le jeu actif et la provenance. Dans **Jeu de données**, comparer le train et la validation, changer l’histogramme, filtrer les vidéos et examiner un historique. Les retours de test restent réservés.
2. Ouvrir [Architecture E7-42 Colab](http://127.0.0.1:5174/architecture?id=colab-full-E7-42). Sélectionner Exposition AHSA pour afficher les formes mesurées. Les latences portent sur un état de validation et 128 candidats. Le schéma illustre les dépendances. Le manifeste indique les paramètres appris.
3. Dans **Entraînement**, montrer les quinze modèles Colab, choisir AHSA-CQL de graine 42, puis examiner les pertes et le meilleur checkpoint. La campagne CPU en pause a son propre compteur à zéro. Garder la pause.
4. Dans **Simulation**, choisir le simulateur contextuel, « Complet · Colab », la graine 73 et un horizon de deux décisions. Comparer E2 et E7 sur un même profil. Le juge commun `colab-full-E2-73` fournit les prédictions. La création d’une simulation enregistre des décisions dans PostgreSQL. Pour la seule revue des chiffres, passer directement à Résultats. Les sessions de replay individuel sont désactivées.
5. Dans **Explicabilité**, choisir une décision de recherche et examiner Q, les contributions et les alternatives. Ne pas réunir les événements de cette simulation et ceux de la démonstration Live.
6. Dans [Résultats](http://127.0.0.1:5174/results), choisir `full-main` puis NDCG@10. Examiner l’écart à CQL et son intervalle apparié. Exporter la synthèse JSON. Dans `full-v1`, comparer la MAE du juge sur les vidéos connues et nouvelles. Les rapports `pilot-main`, `pilot-e0` et `pilot-ablations` concernent un budget différent. Consulter la [revue Big](big_validation.md) pour les limites et le [guide de reprise](REPRISE_AGENT.md) si un rapport manque.

7. Dans **Sessions simulées · Big**, passer du départ à vide à la fin de session du train. Comparer AHSA-CQL à CQL sur la répétition, la diversité et le visionnage prédit. Ouvrir les écarts par graine, essayer les deux références et exporter le JSON. Le [rapport de simulation](contextual_validation.md) explique pourquoi le classement et la diversité peuvent évoluer en sens opposés.

Les captures de référence sont sous `artifacts/qa/real` et `artifacts/qa/fixture`. Les tests reproductibles sont dans `frontend/tests` et `backend/tests`. Voir le [dictionnaire SQL](data_dictionary.md), le [contrat HTTP](API.md) et les [preuves d’exécution](progress.md).
