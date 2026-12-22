import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useMutation } from '@tanstack/react-query'
import { Download, Play, RefreshCw } from 'lucide-react'
import { download, fmt, health, models, request, title, uniq, useRead } from './api'
import type { Aggregate, Nullable, Result } from './api'
import { Empty, Load, PageTitle, Panel, Problem, usePager } from './ui'
import Chart from './Chart'

function Evaluate(){
  const h=health(),m=models()
  const navigate=useNavigate()
  const [ids,pick]=useState<string[]>([])
  const task=useMutation({
    mutationFn:()=>request<{run_id:string}>('/evaluation/start',{runs:ids}),
    onSuccess:r=>navigate('/training?id='+r.run_id)
  })
  const runs=m.data?.filter(i=>i.ready&&!i.id.includes(':')&&i.id!=='popularity')
  const seed=runs?.find(i=>ids.includes(i.id))?.seed
  if(h.data?.mode!=='fixture'||!runs?.length)return null
  return <details>
    <summary>Nouvelle évaluation synthétique</summary>
    <small>Choisissez jusqu’à quatre exécutions de même graine.</small>
    <div className="actions">{runs.map(r=><button key={r.id} aria-pressed={ids.includes(r.id)} disabled={!ids.includes(r.id)&&(ids.length>=4||(seed!=null&&r.seed!==seed))} onClick={()=>pick(ids.includes(r.id)?ids.filter(i=>i!==r.id):[...ids,r.id])}>{r.model} · {r.id} · graine {r.seed}</button>)}
      <button className="primary" disabled={!h.data.worker||!ids.length||task.isPending} onClick={()=>{if(confirm('Utiliser le CPU local pour cette évaluation synthétique ?'))task.mutate()}}><Play/>Évaluer la sélection</button>
      {!h.data.worker&&<small>Worker indisponible.</small>}
    </div>
    <Problem error={task.error}/>
  </details>
}
export function Pilot({reports}:{reports:Aggregate[]}){
  const [id,select]=useState('')
  const [selected,measure]=useState('MAE')
  const report=reports.find(r=>r.export_id===id)
    ??reports.find(r=>r.export_id==='full-main')
    ??reports.find(r=>r.export_id==='pilot-main')
    ??reports[0]
  if(!report)return null
  const metrics=uniq(report.metrics.map(r=>r.metric).filter(k=>!k.startsWith('delta_')))
  const metric=metrics.includes(selected)?selected:metrics.includes('NDCG@10')?'NDCG@10':metrics[0]
  const interval=(a:Nullable,b:Nullable)=>'['+fmt(a,5)+' à '+fmt(b,5)+']'
  return <Panel title={report.export_id.startsWith('pilot-')?'Pilote · validation Big':'Validation Big · '+report.export_id} tool={<button onClick={()=>download(report.export_id+'.json',JSON.stringify(report,null,2))}><Download/>Synthèse JSON</button>}>
    <div className="stack">
      <div className="filters">
        <label>Comparaison<select value={report.export_id} onChange={e=>select(e.target.value)}>
          {reports.map(r=><option key={r.export_id}>{r.export_id}</option>)}
        </select></label>
        <label>Indicateur<select value={metric} onChange={e=>measure(e.target.value)}>
          {metrics.map(k=><option key={k}>{k}</option>)}
        </select></label>
        <span className="badge">Graines · {report.seeds.join(' / ')}</span>
      </div>
      <p>{fmt(report.train_n)} interactions pour l’entraînement et {fmt(report.val_n)} pour la validation sur {fmt(report.users)} profils.
        {' '}Classement parmi {report.candidates} candidats, vidéo observée incluse. Ces mesures portent sur la validation.</p>
      {report.export_id==='pilot-e0'&&<p>Contrôles supervisés adaptés aux métadonnées KuaiRec. La sélection du checkpoint maximise NDCG@10 sur cette validation. Les écarts utilisent E2 du pilote principal sur les mêmes candidats.</p>}
      <div className="scroll"><table>
        <thead><tr><th>Modèle</th><th>{metric}</th><th>IC à 95 %</th><th>Écart-type des graines</th><th>Écart à {title(report.reference)}</th><th>IC de l’écart</th></tr></thead>
        <tbody>{report.metrics.filter(m=>m.metric===metric).map(m=>{
          const delta=report.metrics.find(x=>x.metric==='delta_'+metric&&x.model===m.model)
          return <tr key={m.model}><td>{title(m.model)}</td><td>{fmt(m.value,5)}</td><td>{interval(m.lower_ci,m.upper_ci)}</td><td>{fmt(m.seed_std,5)}</td>
            <td>{delta?fmt(delta.value,5):'Référence'}</td><td>{delta?interval(delta.lower_ci,delta.upper_ci):'—'}</td></tr>
        })}</tbody>
      </table></div>
      <small>Chaque profil pèse autant. Les intervalles utilisent {fmt(report.bootstrap)} tirages appariés par profil après moyenne des graines.
        {' '}{metric==='bias'?'Le biais est la prédiction moins le ratio normalisé observé.':metric==='MAE'||metric==='RMSE'?'Une erreur plus faible indique une meilleure prédiction du ratio normalisé.':'Une valeur plus élevée indique un meilleur classement.'}
      </small>
    </div>
  </Panel>
}
interface Diagnostic {
  id:string
  coverage:{rows:number;missing_ts:number;after_validation:{pairs:number;users_horizon:number;users_full_panel:number}}
  judges:{run_id:string;train_n:number;val_n:number;macro_mae:{users:number;contextual:number;static:number;delta:number;lower_ci:number;upper_ci:number}}[]
}
function Diagnostics(){
  const q=useRead<Diagnostic[]>('/evaluation/readiness')
  return <Load q={q}>{reports=><>{reports.map(r=><Panel key={r.id} title="Contrôle du simulateur" tool={<span className="badge">{r.id}</span>}>
    <p>MAE du ratio normalisé par profil sur Big validation. La référence statique utilise les moyennes du train par tranche de durée.</p>
    <div className="scroll"><table><thead><tr><th>Juge</th><th>Profils</th><th>Contexte</th><th>Statique</th><th>Écart</th><th>IC apparié à 95 %</th></tr></thead>
      <tbody>{r.judges.map(({run_id,macro_mae:m})=><tr key={run_id}>
        <td>{run_id}</td><td>{fmt(m.users)}</td><td>{fmt(m.contextual,5)}</td><td>{fmt(m.static,5)}</td>
        <td>{fmt(m.delta,5)}</td><td>[{fmt(m.lower_ci,5)} à {fmt(m.upper_ci,5)}]</td>
      </tr>)}</tbody></table></div>
    <details><summary>Support temporel de Small avant sélection des profils</summary>
      <p>Sur {fmt(r.coverage.rows)} paires, {fmt(r.coverage.missing_ts)} n’ont pas d’horodatage. Après la validation Big, {fmt(r.coverage.after_validation.pairs)} paires concernent des vidéos du train. {fmt(r.coverage.after_validation.users_horizon)} profils ont assez d’actions pour l’horizon.</p>
    </details>
  </Panel>)}</>}</Load>
}
const filters={export_id:'Expérience',split:'Partition',model:'Modèle',seed:'Graine',metric:'Mesure',protocol_hash:'Protocole'}
type Key=keyof typeof filters
function Table({data}:{data:Result[]}){
  const [chosen,set]=useState<Partial<Record<Key,string>>>({})
  const pager=usePager()
  const keys=(Object.keys(filters) as Key[]).filter(k=>data.some(r=>r[k]!=null))
  const rows=data.filter(row=>keys.every(k=>!chosen[k]||String(row[k])===chosen[k]))
  const metrics=uniq(rows.map(r=>r.metric))
  const [x,a]=useState(''),[y,b]=useState('')
  const axisX=metrics.includes(x)?x:metrics.find(k=>k==='ILD'||k==='MAE')??metrics[0]
  const axisY=metrics.includes(y)?y:metrics.find(k=>k==='watch_normalized'||k==='NDCG@10')??metrics[1]
  const points=rows.filter(r=>r.metric===axisX&&r.value!=null).flatMap(r=>{
    const other=rows.find(o=>o.metric===axisY&&o.run_id===r.run_id&&o.export_id===r.export_id&&o.protocol_hash===r.protocol_hash&&o.seed===r.seed&&o.mode===r.mode)
    if(other?.value==null)return []
    return [{name:[r.model,r.mode,r.seed,r.run_id.slice(0,10),r.export_id.slice(0,8)].join(' · '),data:[[r.value!,other.value]]}]
  })
  return <>
    <Panel title="Mesures par graine" tool={<button onClick={()=>{set({});pager.reset()}}>Réinitialiser</button>}>
      <div className="filters">{keys.map(k=><label key={k}>{filters[k]}<select style={{width:181}} value={chosen[k]??''} onChange={e=>{pager.reset();set({...chosen,[k]:e.target.value})}}><option value="">Tout</option>
        {uniq(data.map(r=>String(r[k]))).map(v=><option key={v}>{v}</option>)}
      </select></label>)}</div>
    </Panel>
    {points.length>0&&metrics.length>1&&uniq(rows.map(r=>r.protocol_hash)).length===1&&<Panel title="Comparaison des mesures">
      <div className="filters">{[axisX,axisY].map((value,i)=><label key={i}>Axe {i?'Y':'X'}<select value={value} onChange={e=>(i?b:a)(e.target.value)}>{metrics.map(k=><option key={k}>{k}</option>)}</select></label>)}</div>
      <Chart kind="scatter" height={245} label={axisX+' × '+axisY} x={[]} series={points}/>
      <small>Chaque point associe deux mesures d’une même exécution. Filtrez par environnement et protocole avant de comparer.</small>
    </Panel>}
    <Panel title={'Mesures · '+rows.length} tool={<button disabled={!rows.length} onClick={()=>download('selection.json',JSON.stringify(rows,null,2))}><Download/>Sélection JSON</button>}>
      {rows.length?<div className="scroll"><table>
        <thead><tr><th>Modèle</th><th>Mode</th><th>Graine</th><th>Mesure</th><th>Valeur</th><th>IC bas</th><th>IC haut</th><th>n</th><th>Protocole</th></tr></thead>
        <tbody>{rows.slice(pager.cursor,pager.cursor+20).map((r,i)=><tr key={i}>
          <td>{r.run_id==='popularity'?r.model:<Link className="textlink" to={'/architecture?id='+r.run_id.replace(/^greedy:/,'')}>{r.model}</Link>}<small>{r.run_id}</small></td>
          <td>{r.mode}<small>{r.split}</small></td><td>{r.seed}</td><td style={{minWidth:130}}>{r.metric}</td><td>{fmt(r.value,5)}</td>
          <td>{fmt(r.lower_ci,5)}</td><td>{fmt(r.upper_ci,5)}</td><td>{fmt(r.n)}</td><td><code title={r.protocol_hash}>{r.protocol_hash?.slice(0,9)}</code></td>
        </tr>)}</tbody>
      </table></div>:<Empty>Aucune ligne pour ces filtres.</Empty>}
      {!!rows.length&&pager.render(rows.length>pager.cursor+20?pager.cursor+20:null,Math.min(20,rows.length-pager.cursor))}
    </Panel>
  </>
}

export default function Results(){
  const q=useRead<Result[]>('/evaluation/compare')
  const h=health()
  const real=h.data?.mode==='real'
  const reports=useRead<Aggregate[]>('/evaluation/aggregates',false,real)
  return <>
    <PageTitle title="Résultats" actions={<div className="actions"><button onClick={()=>{q.refetch();if(real)reports.refetch()}}><RefreshCw/>Actualiser</button>{!!q.data?.length&&<a className="btn primary" href="/api/v1/evaluation/export?format=csv" download="reclab.csv"><Download/>{real?'Mesures par graine en CSV':'Tout en CSV'}</a>}</div>}>
      {h.data?.mode==='fixture'?'Essais synthétiques uniquement. Ces mesures servent à vérifier le pipeline.':'Mesures expérimentales et intervalles disponibles, par protocole.'}
    </PageTitle>
    <Evaluate/>
    {real&&<Load q={reports}>{data=><Pilot reports={data}/>}</Load>}
    {real&&<Diagnostics/>}
    <Load q={q}>{rows=>rows.length?<Table data={rows}/>:<Empty>Aucune évaluation compatible. Les résultats s’afficheront après un calcul terminé.</Empty>}</Load>
  </>
}
