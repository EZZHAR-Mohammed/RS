import { useQuery } from '@tanstack/react-query'

export type Nullable = number | null
export interface ReplayContract { paired:Record<string,{E2:string;E7:string}>; horizon:number }
export interface Health { status:string; mode:'fixture'|'real'; version:string; worker:boolean; replay:boolean; replay_contract?:ReplayContract|null; contextual_reports?:boolean; final_report?:boolean }
export interface Model {id:string; model:string; mode:string; status:string; parameters:Nullable; seconds:Nullable; seed:Nullable; ready:boolean; provider?:string|null;hardware?:string;train_n?:number;val_n?:number}
export interface Forward {shapes:Record<string,number[]>;p50_ms:number;p95_ms:number;first_ms:number;repeats:number;checkpoint_bytes:number}
export interface Network {model:string; architecture:Record<string,number>; config:Record<string, unknown>; parameters:Nullable; version:string; mode:string; code_hash:string;forward?:Forward|null}
export interface Page<T> {items:T[]; next_cursor:number|null}
export type Series = [string|number,number][]
export interface Stats {mode:string; split:string; n:number; users:number; items:number; start:Nullable; end:Nullable; ratio_hist:Series; normalized_hist:Series; duration_hist:Series; categories:Series; audit:unknown}
export interface Item {video_id:number;title:string;duration_ms:Nullable;popularity:number;category_paths:string[][]}
export interface User {user_id:number;n:number;replay_n:number}
export interface EventRow {video_id:number;watch_ratio:number;normalized:number;ts:number;video_duration:number}
export interface Video {id:string;title:string;description:string;duration_ms:number;category_paths:string[][];media_url:string;thumbnail_url:string;author:string;license_name:string;source_url:string;license_url:string;attribution:string;has_audio:boolean}
export interface Feedback {like:boolean;dislike:boolean;save:boolean;ended:boolean;hide_topic:boolean;replays:number}
export interface FeedOptions {baseline:string;mode:'licensed'|'fixture';experimental:string|null;cold_support:Nullable}
export interface Watch {title:string;topic:string;watch_ms:number;watch_ratio:number;feedback:Feedback}
export interface Recommendation {id:string;step:number;item:Video;reason_codes:string[];provenance:string;score:number;scores:{q_value:Nullable;predicted_watch_ratio:Nullable;diversity:Nullable;estimated_saturation:Nullable};alternatives:{id:string;title:string;score:number;q:Nullable}[];gate:Nullable;exposure:Exposure[];ood:boolean;windows?:{short:number;long:number}|null}
export interface Session {id:string;key?:string;state_version:number;status:string;history:Watch[];recommendation:Recommendation|null;expires_at:string}
export interface Job {id:string;status:string;model:string;seed:Nullable;progress:Nullable;error_summary:string|null;started_at:string|null;finished_at:string|null}
export interface Point {epoch:number;step:number;split:string;name:string;value:number}
export interface Exposure {level:string;category:string;exposure:Nullable;tau_seconds:Nullable;coefficient:Nullable;contribution:Nullable}
export interface Decision {recommendation_id:string;video_id:number;title:string;category_paths:string[][];watch_ratio:Nullable;normalized:Nullable;source:string;judge_run?:string|null;q:Nullable;predicted_watch:Nullable;diversity:Nullable;saturation:Nullable;exposure:Exposure[];gate:Nullable;alternatives:{video_id:number;score:number}[];elapsed_seconds:Nullable}
export interface Simulation {id:string;state_version:number;current_step:number;horizon:number;mode:string;user_id:number;seed:number;status:string;policies:Record<string,Decision[]>}
export interface Reference {id:string;model:string;step:number;title:string}
export interface Result {model:string;run_id:string;seed:number;mode:string;split:string;simulator:string;metric:string;value:Nullable;n:Nullable;lower_ci:Nullable;upper_ci:Nullable;protocol_hash:string;export_id:string}
export interface Contrast {
  metric:string;model:string;reference:string;n:number;value:Nullable;lower_ci:Nullable;upper_ci:Nullable;by_seed:number[]
}
export interface Aggregate {
  contrasts?:Contrast[]
  export_id:string;mode:string;protocol_hash:string;split:'val';reference:string;users:number
  train_n:number;val_n:number;candidates:number;seeds:number[];bootstrap:number
  metrics:(Pick<Result,'model'|'metric'|'value'|'lower_ci'|'upper_ci'> & {seed_std:Nullable})[]
}

export class ApiError extends Error {
  constructor(message:string, public status:number) {super(message)}
}

export async function request<T>(path:string, body?:unknown, key?:string, method=body===undefined?'GET':'POST', signal?:AbortSignal):Promise<T> {
  const headers:Record<string,string> = { Accept:'application/json' }
  if (body!==undefined) headers['Content-Type']='application/json'
  if (key) headers['X-Session-Key']=key
  const result=await fetch(path==='/health'?path:'/api/v1'+path,{method,headers,body:JSON.stringify(body),signal})
  if(!result.ok) {
    const info=await result.json().catch(()=>({}))
    throw new ApiError(info.message ?? (typeof info.detail==='string'? info.detail : 'Service indisponible ('+result.status+')'),result.status)
  }
  if (result.status===204) return undefined as T
  return result.json()
}
export const useRead=<T,>(path:string, interval:number|false=false, enabled=true)=>useQuery<T>({
  queryKey:[path],queryFn:({signal})=>request<T>(path,undefined,undefined,'GET',signal),
  enabled,refetchInterval:interval,
})
export const health=()=>useRead<Health>('/health',15000)
export const models=()=>useRead<Model[]>('/models')
export const trainStats=()=>useRead<Stats>('/dataset/stats?split=train')
export const field=(value:string)=>encodeURIComponent(value)
export const fmt=(value:Nullable|undefined,digits=3)=>value==null||!Number.isFinite(value)?'—':value.toLocaleString('fr-FR',{maximumFractionDigits:digits})
export const date=(seconds:Nullable)=>seconds===null?'—':new Date(seconds*1000).toLocaleString('fr-FR',{timeZone:'UTC'})
export const uniq=<T,>(a:T[])=>[...new Set(a)]
export const title=(model:string)=>({E1:'DQN',E2:'CQL',E3:'CQL + diversité',E4:'Exposition plate',E5:'Hiérarchie · τ fixe',E6:'τ indépendant',E7:'AHSA-CQL',E8:'AHSA · sans pénalité',popularity:'Popularité',greedy:'Greedy'} as Record<string,string>)[model]??model
export const status=(s:string)=>({queued:'En attente',running:'En cours',completed:'Terminé',cancelled:'Annulé',failed:'Échec',trained:'Entraîné',ready:'Disponible',validated:'Validé'} as Record<string,string>)[s]??s

export function download(name:string,data:string,type='application/json') {
  const a=document.createElement('a')
  a.download=name
  a.href=URL.createObjectURL(new Blob([data],{type}))
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
