# Dictionnaire PostgreSQL

Généré par `python scripts/schema.py` depuis `backend/app/schema_v1.py`. Vérifier la base active avec Alembic. Les dates SQL sont en UTC, les durées suffixées ms sont en millisecondes.

Les fichiers Parquet contiennent les interactions historiques. Les films autorisés ont des identifiants propres et les gros artefacts restent sur disque. La table des recommandations rattache les décisions au contexte Live ou à une simulation. Le score et les contributions décrivent le calcul avant le retour utilisateur. Les mots de passe, médias et jetons de session en clair sont exclus de ce dictionnaire.

## Relations

```mermaid
erDiagram
    worker_heartbeat
    models |o--o{ evaluation_runs : model_id
    accounts |o--o{ live_sessions : account_id
    models |o--o{ live_sessions : model_id
    models |o--o{ simulations : model_id
    models |o--o{ training_runs : model_id
    demo_videos ||--o{ video_embeddings : demo_video_id
    training_runs ||--o{ checkpoints : run_id
    evaluation_runs ||--o{ evaluation_results : evaluation_run_id
    demo_videos |o--o{ recommendations : candidate_demo_id
    live_sessions |o--o{ recommendations : live_session_id
    simulations |o--o{ recommendations : simulation_id
    training_runs ||--o{ training_metrics : run_id
    demo_videos ||--o{ live_interactions : demo_video_id
    live_sessions ||--o{ live_interactions : live_session_id
    recommendations ||--o{ live_interactions : recommendation_id
    recommendations ||--o{ saturation_scores : recommendation_id
```

Les relations représentent les clés étrangères. Consulter les contraintes de la migration pour les restrictions supplémentaires et l’unicité composée.

## accounts

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`email`|VARCHAR|non||
|`password_hash`|VARCHAR|non||
|`role`|VARCHAR|oui||
|`created_at`|DATETIME|oui||

Unicité de `email`.

## demo_videos

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`title`|VARCHAR|oui||
|`description`|TEXT|oui||
|`category_paths`|JSONB|oui||
|`duration_ms`|INTEGER|oui||
|`storage_key`|VARCHAR|oui||
|`thumbnail_key`|VARCHAR|oui||
|`source_url`|VARCHAR|oui||
|`author`|VARCHAR|oui||
|`license_name`|VARCHAR|oui||
|`license_url`|VARCHAR|oui||
|`attribution`|VARCHAR|oui||
|`rights_verified_at`|DATETIME|oui||
|`status`|VARCHAR|oui||
|`sha256`|VARCHAR|oui||
|`created_at`|DATETIME|oui||

Contrainte `duration_ms > 0`.

Unicité de `storage_key`.

## models

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`name`|VARCHAR|oui||
|`architecture`|JSONB|oui||
|`version`|VARCHAR|oui||
|`status`|VARCHAR|oui||
|`feature_contract_version`|VARCHAR|oui||
|`config_hash`|VARCHAR|oui||
|`created_at`|DATETIME|oui||

Unicité de `name`, `version`.

## worker_heartbeat

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`seen_at`|DATETIME|oui||
|`job`|VARCHAR|non||

## evaluation_runs

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`protocol_hash`|VARCHAR|oui||
|`model_id`|VARCHAR|non|models.id · RESTRICT|
|`split`|VARCHAR|oui||
|`simulator`|VARCHAR|oui||
|`seed`|INTEGER|oui||
|`config`|JSONB|oui||
|`status`|VARCHAR|oui||
|`trace_artifact`|VARCHAR|oui||
|`started_at`|DATETIME|oui||
|`finished_at`|DATETIME|non||

## live_sessions

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`account_id`|VARCHAR|non|accounts.id · RESTRICT|
|`model_id`|VARCHAR|non|models.id · RESTRICT|
|`key_hash`|VARCHAR|oui||
|`model_version`|VARCHAR|oui||
|`initial_preferences`|JSONB|oui||
|`started_at`|DATETIME|oui||
|`ended_at`|DATETIME|non||
|`consent_version`|VARCHAR|oui||
|`status`|VARCHAR|oui||
|`state_version`|INTEGER|oui||
|`expires_at`|DATETIME|oui||

## simulations

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`model_id`|VARCHAR|non|models.id · RESTRICT|
|`dataset_version`|VARCHAR|oui||
|`mode`|VARCHAR|oui||
|`kuai_user_ref`|INTEGER|oui||
|`current_step`|INTEGER|oui||
|`horizon`|INTEGER|oui||
|`seed`|INTEGER|oui||
|`config`|JSONB|oui||
|`status`|VARCHAR|oui||
|`started_at`|DATETIME|oui||
|`state_version`|INTEGER|oui||

Contrainte `horizon BETWEEN 1 AND 20`.

## training_runs

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`model_id`|VARCHAR|non|models.id · RESTRICT|
|`status`|VARCHAR|oui||
|`config`|JSONB|oui||
|`seed`|INTEGER|oui||
|`dataset_manifest_hash`|VARCHAR|non||
|`queued_at`|DATETIME|oui||
|`started_at`|DATETIME|non||
|`finished_at`|DATETIME|non||
|`progress`|FLOAT|oui||
|`artifact_key`|VARCHAR|non||
|`error_summary`|VARCHAR|non||

Contrainte `status IN ('queued','running','completed','cancelling','cancelled','failed')`.

Contrainte `progress BETWEEN 0 AND 1`.

Contrainte `status != 'completed' OR artifact_key IS NOT NULL`.

## video_embeddings

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`demo_video_id`|VARCHAR|oui|demo_videos.id · RESTRICT|
|`encoder_version`|VARCHAR|oui||
|`taxonomy_version`|VARCHAR|oui||
|`artifact_key`|VARCHAR|oui||
|`created_at`|DATETIME|oui||

Unicité de `demo_video_id`, `encoder_version`, `taxonomy_version`.

## checkpoints

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`run_id`|VARCHAR|oui|training_runs.id · RESTRICT|
|`key`|VARCHAR|oui||
|`sha256`|VARCHAR|oui||
|`epoch`|INTEGER|oui||
|`metric_name`|VARCHAR|oui||
|`metric_value`|FLOAT|oui||
|`is_best`|BOOLEAN|oui||
|`created_at`|DATETIME|oui||

Unicité de `run_id`, `key`.

## evaluation_results

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`evaluation_run_id`|VARCHAR|oui|evaluation_runs.id · RESTRICT|
|`metric_name`|VARCHAR|oui||
|`metric_value`|FLOAT|non||
|`lower_ci`|FLOAT|non||
|`upper_ci`|FLOAT|non||
|`n`|INTEGER|non||
|`unit`|VARCHAR|non||
|`group_key`|VARCHAR|oui||
|`details`|JSONB|oui||

## recommendations

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`live_session_id`|VARCHAR|non|live_sessions.id · CASCADE|
|`simulation_id`|VARCHAR|non|simulations.id · CASCADE|
|`step`|INTEGER|oui||
|`candidate_namespace`|VARCHAR|oui||
|`candidate_ref`|VARCHAR|oui||
|`candidate_demo_id`|VARCHAR|non|demo_videos.id · RESTRICT|
|`model_version`|VARCHAR|oui||
|`score_q`|FLOAT|non||
|`predicted_watch`|FLOAT|non||
|`diversity`|FLOAT|non||
|`predicted_saturation`|FLOAT|non||
|`reason_codes`|JSONB|oui||
|`provenance`|VARCHAR|oui||
|`diagnostics`|JSONB|oui||
|`selected_at`|DATETIME|oui||

Contrainte `(live_session_id IS NOT NULL) <> (simulation_id IS NOT NULL)`.

Contrainte `(candidate_namespace = 'live') = (live_session_id IS NOT NULL)`.

Unicité de `live_session_id`, `step`.

Unicité de `simulation_id`, `model_version`, `step`.

## training_metrics

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`run_id`|VARCHAR|oui|training_runs.id · RESTRICT|
|`split`|VARCHAR|oui||
|`step`|INTEGER|oui||
|`epoch`|INTEGER|oui||
|`name`|VARCHAR|oui||
|`value`|FLOAT|oui||
|`recorded_at`|DATETIME|oui||

Contrainte `value > '-Infinity'::float AND value < 'Infinity'::float`.

Unicité de `run_id`, `split`, `step`, `name`.

## live_interactions

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`live_session_id`|VARCHAR|oui|live_sessions.id · CASCADE|
|`recommendation_id`|VARCHAR|oui|recommendations.id · CASCADE|
|`demo_video_id`|VARCHAR|oui|demo_videos.id · RESTRICT|
|`event_id`|VARCHAR|oui||
|`event_type`|VARCHAR|oui||
|`event_time`|DATETIME|oui||
|`active_watch_ms`|INTEGER|oui||
|`duration_ms`|INTEGER|oui||
|`raw_watch_ratio`|FLOAT|oui||
|`feedback`|JSONB|oui||

Contrainte `active_watch_ms >= 0 AND duration_ms > 0`.

Unicité de `live_session_id`, `event_id`.

Unicité de `recommendation_id`.

## saturation_scores

|Champ|Type SQL|Obligatoire|Clé ou référence|
|---|---|---|---|
|`id`|VARCHAR|oui|PK|
|`recommendation_id`|VARCHAR|oui|recommendations.id · CASCADE|
|`category_level`|VARCHAR|oui||
|`category_ref`|VARCHAR|oui||
|`exposure`|FLOAT|oui||
|`tau_seconds`|FLOAT|non||
|`coefficient`|FLOAT|non||
|`contribution`|FLOAT|non||
