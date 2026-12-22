# Démonstration locale de RecLab AI

Utiliser [5174](http://127.0.0.1:5174) pour KuaiRec et les films licenciés. [5173](http://127.0.0.1:5173) est la fixture avec ses animations. Vérifier `/health` sur le port choisi. Si les services sont arrêtés, suivre le [README](../README.md). Ne jamais relancer une campagne pour préparer la démonstration.

## Fil vidéo

1. Ouvrir [Fil vidéo](http://127.0.0.1:5174/feed). Vérifier le badge Live, le choix du modèle et les crédits. Choisir Animaux, lire les conditions, cocher la case et démarrer. Le navigateur conserve la clé dans cet onglet. Les 14 films Commons sont indépendants des identifiants historiques KuaiRec.
2. Examiner la première décision dans AI Inspector. L’historique vide donne une exposition nulle. Le pilote E7-42 est un transfert expérimental, conditionné par le texte, la durée et une correspondance de catégories. La prédiction normalisée ne mesure aucune satisfaction.
3. Mettre en pause avec Espace sur le lecteur. Déplacer la tête de lecture et vérifier que le temps actif ne progresse pas pendant la pause. Relire si souhaité. Cliquer sur J’aime et Sauvegarder puis passer par flèche bas, bouton ou balayage vertical. La sauvegarde marque le retour dans la session.
4. Comparer les scores, alternatives, niveaux, temps de récupération et expositions de la deuxième décision. Recharger l’onglet et retrouver l’historique confirmé en base. Tester « Pas intéressé » ou le masquage d’un thème. Terminer en enregistrant le dernier retour, puis supprimer la session.
5. Recommencer avec la référence thématique. Elle continue à fonctionner sans prédictions neuronales. Si certains clips ne sont plus disponibles, contrôler leurs empreintes et leur statut d’approbation.

Le score thématique vaut `1/(1+n) + 1,5 P + L − 3 R`. Pour la racine de la vidéo, n compte les expositions antérieures, P indique une préférence initiale, L un avis positif et R un rejet antérieur. Le modèle expérimental ajoute `0,5 tanh(Q)`. Les vidéos vues et les thèmes masqués sont exclus. Un rejet écarte aussi la famille partageant le préfixe de deux niveaux. La limite de 20 décisions peut être atteinte plus tôt par épuisement du catalogue. Le classement ne met jamais à jour les poids. Les événements sont envoyés au changement de vidéo ou à l’arrêt explicite. Une réponse perdue peut être redemandée avec le même identifiant.

## Expérience scientifique

1. Dans **Vue d’ensemble**, identifier le jeu actif et la provenance. Dans **Jeu de données**, comparer le train et la validation, changer l’histogramme, filtrer les vidéos et examiner un historique. Les retours de test restent réservés.
2. Ouvrir [Architecture E7-42](http://127.0.0.1:5174/architecture?id=pilot-E7-42). Sélectionner Exposition AHSA pour afficher les formes mesurées. Les latences portent sur un état de validation et 128 candidats. Le schéma illustre les dépendances. Le manifeste indique les paramètres appris.
3. Dans **Entraînement**, suivre la phase, le débit, le dernier checkpoint et les courbes. Sur la fixture seulement, lancer une tâche courte, tester l’annulation puis choisir une tâche terminée.
4. Dans **Simulation**, comparer deux politiques sur un utilisateur et une graine. Avancer de deux pas, puis lancer ou interrompre la suite. Le simulateur contextuel affiche des prédictions. Le replay de la fixture utilise ses observations synthétiques. Le replay réel reste fermé avant gel.
5. Dans **Explicabilité**, choisir une décision de recherche et examiner Q, les contributions et les alternatives. Ne pas réunir les événements de cette simulation et ceux de la démonstration Live.
6. Dans **Résultats**, sélectionner le pilote principal puis NDCG@10, comparer les intervalles et exporter la synthèse. Sélectionner ensuite `pilot-e0` pour GRU4Rec et SASRec, puis télécharger le JSON. Si seuls deux rapports sont disponibles, vérifier la version de l’API et les artefacts avant toute relance. Examiner les ablations à une graine et le diagnostic du juge. Les valeurs de validation n’établissent pas un effet sur la rétention.

Les captures de référence sont sous `artifacts/qa/real` et `artifacts/qa/fixture`. Les tests reproductibles sont dans `frontend/tests` et `backend/tests`. Voir le [dictionnaire SQL](data_dictionary.md), le [contrat HTTP](API.md) et les [preuves d’exécution](progress.md).
