# Décisions

## Décisions en vigueur au dernier relais

- À 20 h 17 le 22 décembre 2026, le propriétaire a demandé d’arrêter l’entraînement sur le PC. Cette instruction remplace l’autorisation de continuer la campagne locale. Conserver la pause et tous les checkpoints jusqu’à une demande explicite de reprise. Le suivi est arrêté. Le plafond de 1 Go de médias libres reste en vigueur. Les 14 films sont déjà disponibles.
- La graine Colab 2026 sert à des essais indépendants. Le propriétaire a communiqué une sortie synthétique et une sortie pilote sur Tesla T4. Aucune preuve de fin du calcul complet Colab n’a été reçue. Le protocole principal conserve les paires E2/E7 des graines 42, 73 et 101. Ne pas fusionner de résultats issus de codes, partitions ou paramètres incompatibles.
- Les contrôles supervisés E0 emploient les mêmes profils, candidats et graines que le pilote principal. Ils disposent d’un rapport dédié car leur critère de sélection est le NDCG@10. Ils ne sont pas utilisables comme politiques de replay.
- Le lecteur réel propose le pilote E7-42 si le manifeste, le catalogue, l’encodeur et le diagnostic sur items nouveaux correspondent. Il combine Q et les préférences. Le repli est thématique et le modèle complet ne sera jamais promu automatiquement. Les portages de catégories sont des approximations explicites. Aucun entraînement en ligne.
- Le propriétaire a retenu les 1 379 profils disposant d’au moins 20 actions après le dernier instant de validation Big, avec tous leurs candidats jusqu’à 128 et un horizon de 20. Les 32 profils insuffisamment couverts sont exclus avant observation du feedback. La valeur `users: 32` du préréglage synthétique ne limite pas le replay réel.
- La simulation interactive doit respecter le même masque et les mêmes paires de modèles que le replay gelé. Le filtre générique de profils est insuffisant. En mode réel, le serveur confirme le gel et les checkpoints avant de proposer le replay, de créer une simulation et de la faire avancer. Les tests préalables de ce chemin utilisent des exemples synthétiques.
- Pendant la pause, priorité à la synthèse statistique P7 sur des exports synthétiques. La vérification de la nouvelle API et des parcours Edge utilise des ports temporaires pour laisser la démo existante disponible.
- Déploiement Compose local isolé, CPU, sans accès aux répertoires du poste. L’activation du mode réel demeure native sur cette machine. La maquette scientifique utilise provisoirement deux colonnes standard en anglais, en attente du modèle demandé par le professeur et de la liste des auteurs.
- Environnement virtuel local, CPU et DuckDB mono-thread à mémoire bornée. Logs JSONL à la place de MLflow pour ce poste.
- Les données synthétiques ont un espace de stockage distinct. Aucun test final avant gel du protocole. Pas de collecte de données démographiques.

## Reprise du 22 décembre 2026

- Utiliser les fichiers KuaiRec locaux et leur cache MiniLM vérifié. Le manifeste historique reste intact malgré les mentions de licence divergentes, détaillées dans le [protocole](protocol.md).
- Limiter les expériences au préréglage CPU existant, 10 000 événements train et 1 024 de validation. Les variantes principales utilisent les trois graines prévues. Le balayage E1–E8 limité à 42 est exploratoire. Aucun entraînement long ou cloud lancé. Les choix CLI sans fichier de configuration correspondant ont été retirés.
- Séparer la commande `validate` de `evaluate` afin de travailler sur Big sans ouvrir le replay final. Les résultats sont appariés par utilisateur et par graine. Les entrées de validation sont distinguées en API et en base par `val / next_item`.
- Les mesures contextuelles affichent le cumul des ratios normalisés prédits et le nom du juge. Le cumul brut est réservé aux observations du replay. La démonstration Live conserve sa baseline thématique.
- Garder les services locaux trouvés au démarrage. L’API de recherche actualisée écoute sur 8002 et Vite sur 5174. Le port 8001 était déjà occupé. La fixture utilise 8000 et 5173. Le contrôle du lanceur emploie des ports temporaires.
- La reprise s’effectue à la dernière époque complète. Un essai de reprise incompatible ne doit pas réécrire la configuration. Toute ligne du journal postérieure au checkpoint est archivée avant recalcul.
