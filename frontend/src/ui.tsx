import { useState, type ReactNode } from 'react'
import type { UseQueryResult } from '@tanstack/react-query'
import { ArrowLeft, ArrowRight, CircleAlert, Database, LoaderCircle, RefreshCw } from 'lucide-react'
import { Link } from 'react-router-dom'
import { fmt, status } from './api'
import type { Job, Model } from './api'

export function PageTitle({title,children,actions}:{title:string;children?:ReactNode;actions?:ReactNode}) {
  return <header className="page-head row"><div><h1>{title}</h1><p>{children}</p></div>{actions}</header>
}
export function Panel({title,tool,children,extra=''}:{title?:string;tool?:ReactNode;children:ReactNode;extra?:string}) {
  return <section className={'panel '+extra}>{(title||tool)&&<div className="section-head row"><h2>{title}</h2>{tool}</div>}{children}</section>
}
export function Empty({children}:{children:ReactNode}) {
  return <div className="empty"><Database size={23}/><div>{children}</div></div>
}
export function Problem({error,retry}:{error:Error|null;retry?:()=>void}) {
  return error?<div className="problem" role="alert"><CircleAlert/><span>{error.message==='Failed to fetch'?'Connexion impossible au service local.':error.message}</span>{retry&&<button onClick={retry}><RefreshCw/>Réessayer</button>}</div>:null
}
export function Waiting() {
  return <div role="status" className="empty"><LoaderCircle className="animate-spin" size={22}/>Chargement…</div>
}
export function Load<T>({q,children}:{q:UseQueryResult<T>;children:(data:T)=>ReactNode}) {
  if(q.isError)return <Problem error={q.error} retry={()=>q.refetch()}/>
  if(q.isPending)return <Waiting/>
  return children(q.data)
}
export function Metric({label,value,note,icon}:{label:string;value:ReactNode;note?:ReactNode;icon?:ReactNode}) {
  return <div className="metric"><div className="flex items-center gap-2">{icon}{label}</div><strong>{value}</strong>{note&&<small>{note}</small>}</div>
}
export function usePager() {
  const [pages,put]=useState([0])
  return {cursor:pages.at(-1)!,reset:()=>put([0]), render:(next:number|null,n:number)=><div className="row pager">
    <span>{n ? (pages.at(-1)!+1)+' – '+(pages.at(-1)!+n) : 'Aucune ligne'}</span>
    <div className="actions">
      <button disabled={pages.length===1} onClick={()=>put(pages.slice(0,-1))} aria-label="Page précédente"><ArrowLeft/></button>
      <button disabled={next==null} onClick={()=>next!=null&&put([...pages,next])} aria-label="Page suivante"><ArrowRight/></button>
    </div>
  </div>}
}
export function ModelOption({m}:{m:Model}) {return <option value={m.id} disabled={!m.ready}>{m.model} · {m.id}</option>}
export function Paths({paths}:{paths:string[][]|null}) {
  return <div className="actions">{paths?.length?paths.map((p,i)=><span className="badge" key={i}>{Array.isArray(p)?p.filter(Boolean).join(' › '):String(p)}</span>):<small>Catégorie inconnue</small>}</div>
}
export function JobLine({job}:{job:Job}) {
  return <Link className="itemrow" to={'/training?id='+job.id}>
    <span><b>{job.model}</b><small>{job.id.slice(0,12)} {job.seed!=null&&'· graine '+job.seed}</small></span>
    <span className={'badge '+job.status}>{status(job.status)}</span>
    <span>{job.progress==null?'—':fmt(job.progress*100,1)+' %'}</span>
    <ArrowRight size={15}/>
  </Link>
}
