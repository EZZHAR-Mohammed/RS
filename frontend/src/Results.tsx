import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useMutation } from '@tanstack/react-query'
import { Download, Play, RefreshCw } from 'lucide-react'
import { download, fmt, health, models, request, title, uniq, useRead } from './api'
import type { Aggregate, Contrast, Nullable, Result } from './api'
import { Empty, Load, PageTitle, Panel, Problem, usePager } from './ui'
import Chart from './Chart'
import { FinalSummary, type Primary } from './FinalReport'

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
const components:Record<string,string>={
  'E3-E2':'Bonus de diversité',
  'E8-E3':'Exposition dans Q',
  'E7-E8':'Pénalité de saturation',
  'E7-E6':'Partage parent–enfant et régularisation',
  'E7-E2':'Méthode complète',
}
function PairedEffects({rows,metric,seeds}:{rows:Contrast[];metric:string;seeds:number[]}){
  const data=rows.filter(x=>x.metric===metric)
  if(!data.length)return null
  const signed=(n:Nullable)=>n==null?'—':(n>0?'+':'')+fmt(n,6)
  return <details>
    <summary>Écarts entre variantes · {labels[metric]??metric}</summary>
    <p>Chaque ligne soustrait le second modèle du premier, profil par profil, puis fait la moyenne des trois graines.</p>
    <div className="scroll"><table><thead><tr><th>Composante</th><th>Comparaison</th><th>Écart</th><th>IC à 95 %</th>{seeds.map(s=><th key={s}>{s}</th>)}<th>Profils</th></tr></thead>
      <tbody>{data.map(r=><tr key={r.model+'-'+r.reference}>
        <td>{components[r.model+'-'+r.reference]}</td><td>{r.model} − {r.reference}</td>
        <td>{signed(r.value)}</td><td>{r.n?'['+signed(r.lower_ci)+' à '+signed(r.upper_ci)+']':'—'}</td>
        {seeds.map((s,i)=><td key={s}>{signed(r.by_seed[i]??null)}</td>)}<td>{fmt(r.n)}</td>
      </tr>)}</tbody>
    </table></div>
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
  const paired=report.metrics.find(m=>m.model==='E7'&&m.metric==='delta_'+metric)
  return <Panel title={report.export_id.startsWith('pilot-')?'Pilote · validation Big':'Validation Big · '+report.export_id} tool={<button onClick={()=>download(report.export_id+'.json',JSON.stringify(report,null,2))}><Download/>Synthèse JSON</button>}>
    <div className="stack scores">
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
        {' '}Classement parmi {report.candidates} candidats, vidéo observée incluse. Cette validation a aussi servi à sélectionner les modèles.</p>
      {report.export_id==='full-main'&&paired?.value!=null&&<div className="row" aria-live="polite">
        <strong>{metric} · AHSA-CQL moins CQL</strong>
        <span className="badge">{paired.value>0?'+':''}{fmt(paired.value,6)}</span>
        <small>IC apparié à 95 % [{fmt(paired.lower_ci,6)} à {fmt(paired.upper_ci,6)}]</small>
      </div>}
      {report.export_id==='pilot-e0'&&<p>Contrôles supervisés adaptés aux métadonnées KuaiRec. La sélection du checkpoint maximise NDCG@10 sur cette validation. Les écarts utilisent E2 du pilote principal sur les mêmes candidats.</p>}
      <div className="scroll"><table>
        <thead><tr><th>Modèle</th><th>{metric}</th><th>IC à 95 %</th><th>Écart-type des graines</th><th>Écart à {title(report.reference)}</th><th>IC de l’écart</th></tr></thead>
        <tbody>{report.metrics.filter(m=>m.metric===metric).map(m=>{
          const delta=report.metrics.find(x=>x.metric==='delta_'+metric&&x.model===m.model)
          return <tr key={m.model}><td>{report.contrasts&&m.model+' · '}{title(m.model)}</td><td>{fmt(m.value,5)}</td><td>{interval(m.lower_ci,m.upper_ci)}</td><td>{fmt(m.seed_std,5)}</td>
            <td>{delta?fmt(delta.value,5):'Référence'}</td><td>{delta?interval(delta.lower_ci,delta.upper_ci):'—'}</td></tr>
        })}</tbody>
      </table></div>
      {report.contrasts&&<PairedEffects rows={report.contrasts} metric={metric} seeds={report.seeds}/>}
      <small>Chaque profil pèse autant. Les intervalles utilisent {fmt(report.bootstrap)} tirages appariés par profil après moyenne des graines.
        {' '}{metric==='bias'?'Le biais est la prédiction moins le ratio normalisé observé.':metric==='MAE'||metric==='RMSE'?'Une erreur plus faible indique une meilleure prédiction du ratio normalisé.':'Une valeur plus élevée indique un meilleur classement.'}
      </small>
    </div>
  </Panel>
}
type Estimate={n:number;value:Nullable;lower_ci:Nullable;upper_ci:Nullable;seed_std:Nullable}
interface ContextReport{
  contrasts?:Record<string,Contrast[]>
  export_id:string;users:number;horizon:number;seeds:number[];train_catalogue:number;window_seconds:number;bootstrap:number
  metrics:(Estimate&{model:string;scenario:string;metric:string;by_seed:number[];delta?:Estimate&{by_seed:number[]}})[]
  coverage:{scenario:string;model:string;mean:number}[]
}
const labels:Record<string,string>={
  ILD:'Diversité des thèmes (ILD) ↑',repeat_level_1:'Thème répété à la suite ↓',
  repeat_level_2:'Répétition au niveau 2 ↓',repeat_level_3:'Répétition au niveau 3 ↓',
  recent_root:'Thème revu en 60 s ↓',ahsa_f:'Pénalité AHSA estimée ↓',
  watch_normalized:'Visionnage normalisé prédit ↑',entropy_bits:'Entropie des thèmes (bits) ↑',
  seconds_per_step:'Temps simulé par étape (s)',
}
export function ContextPanel({report:r}:{report:ContextReport}){
  const [scenario,setScenario]=useState('cold')
  const [model,setModel]=useState('E7')
  const [componentMetric,setComponentMetric]=useState('repeat_level_1')
  const subset=r.metrics.filter(x=>x.scenario===scenario)
  const options=uniq(subset.map(x=>x.model)).filter(k=>k!=='E2')
  const base=subset.filter(x=>x.model==='E2')
  const rows=Object.keys(labels).map(key=>subset.find(x=>x.metric===key&&x.model===model)).filter(x=>x!=null)
  const display=(v:Nullable|undefined)=>fmt(v,5)
  const signed=(v:Nullable|undefined)=>(v!=null&&v>0?'+':'')+display(v)
  return <Panel title={r.contrasts?'Ablations · sessions simulées sur Big':'Sessions simulées · Big'} extra="stack scores" tool={<button onClick={()=>download(r.export_id+'-contextual.json',JSON.stringify(r,null,2))}><Download/>Exporter les simulations</button>}>
    <div className="filters">
      <label>Historique initial<select value={scenario} onChange={e=>setScenario(e.target.value)}>
        <option value="cold">Départ à vide</option><option value="warm">Fin de session du train</option>
      </select></label>
      <label>Comparer à CQL<select value={model} onChange={e=>setModel(e.target.value)}>
        {options.map(k=><option key={k} value={k}>{r.contrasts&&k+' · '}{k==='Popularity'?'Popularité':title(k)}</option>)}
      </select></label>
      <span className="badge">{r.export_id} · Prédictions</span>
    </div>
    <p>{fmt(r.users)} profils · {r.horizon} décisions sans remplacement · graines {r.seeds.join(' / ')}.
      {' '}{scenario==='cold'?'Au départ, seul le tirage des candidats distingue les profils.':'Chaque modèle reçoit jusqu’à 20 interactions passées du même profil.'}</p>
    <div className="scroll"><table>
      <thead><tr><th>Indicateur</th><th>CQL</th><th>{title(model)}</th><th>Écart à CQL</th><th>IC apparié à 95 %</th><th>Profils appariés</th></tr></thead>
      <tbody>{rows.map(x=>{
        const d=x.delta
        return <tr key={x.metric}><td>{labels[x.metric]}</td><td>{display(base.find(y=>y.metric===x.metric)?.value)}</td>
          <td>{display(x.value)}</td><td>{signed(d?.value)}</td><td>{d?.n?'['+signed(d.lower_ci)+' à '+signed(d.upper_ci)+']':'—'}</td><td>{fmt(d?.n)}</td></tr>
      })}</tbody>
    </table></div>
    {r.contrasts&&<>
      <div className="filters"><label>Mesure des ablations<select value={componentMetric} onChange={e=>setComponentMetric(e.target.value)}>
        {Object.entries(labels).map(([k,v])=><option key={k} value={k}>{v}</option>)}
      </select></label></div>
      <PairedEffects rows={r.contrasts[scenario]} metric={componentMetric} seeds={r.seeds}/>
    </>}
    <small>Une répétition signifie que deux vidéos successives partagent une catégorie. La pénalité AHSA, calculée pour toutes les politiques, ne mesure pas la fatigue réelle. Chaque graine utilise un même juge indépendant pour prédire le visionnage.</small>
    <small>Les moyennes utilisent les profils disponibles pour chaque politique. L’écart utilise seulement les profils communs. Lorsque des catégories manquent, il peut donc différer de la soustraction des deux moyennes.</small>
    <details><summary>Écarts par graine et couverture du catalogue</summary>
      <p>Part moyenne des {fmt(r.train_catalogue)} vidéos du train sélectionnées au moins une fois sur l’ensemble des profils, par graine.</p>
      <div className="actions">{r.coverage.filter(x=>x.scenario===scenario&&(x.model==='E2'||x.model===model)).map(x=><span key={x.model} className="badge">{title(x.model)} · {fmt(x.mean*100,2)} %</span>)}</div>
      <div className="scroll"><table><thead><tr><th>Écart à CQL</th>{r.seeds.map(s=><th key={s}>{s}</th>)}<th>Écart-type</th></tr></thead>
        <tbody>{rows.map(x=><tr key={x.metric}><td>{labels[x.metric]}</td>{r.seeds.map((s,i)=><td key={s}>{signed(x.delta?.by_seed[i])}</td>)}<td>{display(x.delta?.seed_std)}</td></tr>)}</tbody>
      </table></div>
      <small>Les intervalles utilisent {fmt(r.bootstrap)} tirages de profils après moyenne des graines. Une catégorie manquante est exclue des comparaisons concernées.</small>
    </details>
  </Panel>
}
interface ReplayReport {
  export_id:string;users:number;horizon:number;seed_order:number[];catalogue:number
  primary?:Primary;profiles_exhausting_catalogue?:number;protocol_hash?:string;bootstrap?:number
  metrics:(Estimate&{model:string;metric:string;by_seed?:Nullable[]})[]
  coverage:Record<string,{mean:number}>
}
const replayLabels:Record<string,string>={
  watch_raw:'Ratio brut',watch_normalized:'Ratio normalisé',ILD:'Diversité ILD',repeat_level_1:'Répétition des thèmes',
  repeat_level_2:'Répétition au niveau 2',repeat_level_3:'Répétition au niveau 3',item_repeat:'Vidéos répétées',
  entropy_bits:'Entropie (bits)',discounted_raw:'Retour actualisé',return_raw:'Somme des ratios bruts',
  latency_p50_ms:'Médiane par session (ms)',latency_p95_ms:'95ᵉ percentile par session (ms)',
}
const shortcuts=['watch_raw','ILD','repeat_level_1']
export function ReplayPanel({report:r}:{report:ReplayReport}){
  const [metric,setMetric]=useState('watch_raw')
  const options=uniq(r.metrics.map(x=>x.metric).filter(k=>!k.startsWith('delta_')))
  const interval=(m:Estimate)=>m.n?'['+fmt(m.lower_ci,5)+' à '+fmt(m.upper_ci,5)+']':'—'
  return <>
    {r.primary&&<FinalSummary report={{...r,primary:r.primary}}/>}
    <Panel title="Replay historique · Small" tool={!r.primary&&<button onClick={()=>download(r.export_id+'.json',JSON.stringify(r,null,2))}><Download/>Exporter le replay</button>}>
    <p>{fmt(r.users)} profils · {r.horizon} décisions · graines {r.seed_order.join(' / ')}. Les retours historiques sont fixes et ne mesurent pas l’effet causal de l’ordre.</p>
    {r.primary&&<>
      <h3>Les quatre politiques</h3>
      <div className="policy-glance">
        {['E2','E7','Greedy','Popularity'].map(model=><div key={model}>
          <b>{title(model)}</b>
          {shortcuts.map(key=>{
            const score=r.metrics.find(m=>m.model===model&&m.metric===key)?.value
            return <button key={key} aria-pressed={metric===key} onClick={()=>setMetric(key)}
              aria-label={title(model)+' · détailler '+replayLabels[key]}>
              <small>{key==='repeat_level_1'?'Répétition':replayLabels[key]}</small>
              <strong>{key==='repeat_level_1'&&score!=null?fmt(score*100,2)+' %':fmt(score,5)}</strong>
            </button>
          })}
        </div>)}
      </div>
      <p>Sélectionnez une mesure pour afficher les intervalles descriptifs à 95 %. La répétition indique la part des transitions renseignées avec un thème commun. Un ratio brut peut dépasser 1 si le temps de lecture excède la durée de la vidéo.</p>
    </>}
    <label>Mesure du replay<select value={metric} onChange={e=>setMetric(e.target.value)}>{options.map(k=><option key={k} value={k}>{replayLabels[k]??k}</option>)}</select></label>
    <div className="scroll"><table><thead><tr><th>Modèle</th><th>Profils</th><th>Moyenne</th><th>IC à 95 %</th><th>Écart-type entre graines</th><th>Écart à CQL</th><th>IC de l’écart</th><th>Couverture</th></tr></thead>
      <tbody>{r.metrics.filter(x=>x.metric===metric).map(m=>{
        const delta=r.metrics.find(x=>x.model===m.model&&x.metric==='delta_'+metric)
        return <tr key={m.model}><td>{title(m.model)}</td><td>{fmt(m.n)}</td><td>{fmt(m.value,5)}</td>
          <td>{interval(m)}</td><td>{fmt(m.seed_std,5)}</td><td>{delta?fmt(delta.value,5):'Référence'}</td>
          <td>{delta?interval(delta)+' (n = '+fmt(delta.n)+')':'—'}</td><td>{fmt(100*r.coverage[m.model].mean,2)} %</td></tr>
      })}</tbody></table></div>
    <small>Couverture moyenne des {fmt(r.catalogue)} vidéos admissibles. Seuls les profils renseignés sur les trois graines contribuent à chaque mesure. Les écarts utilisent les profils communs avec CQL.</small>
  </Panel></>
}

interface Diagnostic {
  id:string
  catalogue?:Record<string,{events:number;contextual:Estimate;static:Estimate;delta:Estimate}>|null
  coverage:{rows:number;missing_ts:number;after_validation:{pairs:number;users_horizon:number;users_full_panel:number}}
  judges:{run_id:string;train_n:number;val_n:number;macro_mae:{users:number;contextual:number;static:number;delta:number;lower_ci:number;upper_ci:number}}[]
}
function Diagnostics(){
  const q=useRead<Diagnostic[]>('/evaluation/readiness')
  return <Load q={q}>{reports=><>{reports.map(r=><Panel key={r.id} extra="stack" title="Contrôle du simulateur" tool={<span className="badge">{r.id}</span>}>
    <p>MAE du ratio normalisé par profil sur Big validation. La référence statique utilise les moyennes du train par tranche de durée.</p>
    <div className="scroll"><table><thead><tr><th>Juge</th><th>Profils</th><th>Contexte</th><th>Statique</th><th>Écart</th><th>IC apparié à 95 %</th></tr></thead>
      <tbody>{r.judges.map(({run_id,macro_mae:m})=><tr key={run_id}>
        <td>{run_id}</td><td>{fmt(m.users)}</td><td>{fmt(m.contextual,5)}</td><td>{fmt(m.static,5)}</td>
        <td>{fmt(m.delta,5)}</td><td>[{fmt(m.lower_ci,5)} à {fmt(m.upper_ci,5)}]</td>
      </tr>)}</tbody></table></div>
    {r.catalogue&&<>
      <h3>Erreur du juge selon la présence des vidéos dans le train</h3>
      <small>Analyse exploratoire après la validation. Un écart positif indique une erreur plus élevée du juge contextuel.</small>
      <div className="scroll"><table><thead><tr><th>Vidéos</th><th>Événements</th><th>Profils</th><th>Contexte</th><th>Statique</th><th>Écart</th><th>IC à 95 %</th></tr></thead>
        <tbody>{Object.entries(r.catalogue).map(([k,x])=><tr key={k}>
          <td>{k==='known'?'Connues':k==='new'?'Nouvelles':'Toutes'}</td><td>{fmt(x.events)}</td>
          <td>{fmt(x.delta.n)}</td><td>{fmt(x.contextual.value,5)}</td><td>{fmt(x.static.value,5)}</td>
          <td>{fmt(x.delta.value,5)}</td><td>[{fmt(x.delta.lower_ci,5)} à {fmt(x.delta.upper_ci,5)}]</td>
        </tr>)}</tbody></table></div>
    </>}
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
  const final=real&&!!(h.data?.final_report||h.data?.replay)
  const replay=useRead<ReplayReport[]>('/evaluation/replay',false,final)
  const reports=useRead<Aggregate[]>('/evaluation/aggregates',false,real)
  const contextual=useRead<ContextReport[]>('/evaluation/contextual',false,real&&!!h.data?.contextual_reports)
  return <>
    <PageTitle title="Résultats" actions={<div className="actions"><button onClick={()=>{q.refetch();if(final)replay.refetch();if(real)reports.refetch();if(h.data?.contextual_reports)contextual.refetch()}}><RefreshCw/>Actualiser</button>{!!q.data?.length&&<a className="btn primary" href="/api/v1/evaluation/export?format=csv" download="reclab.csv"><Download/>{real?'Mesures par graine en CSV':'Tout en CSV'}</a>}</div>}>
      {h.data?.mode==='fixture'?'Essais synthétiques uniquement. Ces mesures servent à vérifier le pipeline.':
        h.data?.final_report?'Test Small et validation Big · Résultats agrégés.':real&&!h.data?.replay?'Validation Big · Replay interactif désactivé.':'Mesures expérimentales et intervalles disponibles, par protocole.'}
    </PageTitle>
    <Evaluate/>
    {final&&<Load q={replay}>{rows=>rows.length?<>{rows.map(r=><ReplayPanel key={r.export_id} report={r}/>)}</>:<Empty>Synthèse finale absente ou incompatible avec le gel.</Empty>}</Load>}
    {real&&<Load q={reports}>{data=><Pilot reports={data}/>}</Load>}
    {real&&h.data?.contextual_reports&&<Load q={contextual}>{data=><>{data.map(r=><ContextPanel key={r.export_id} report={r}/>)}</>}</Load>}
    {real&&<Diagnostics/>}
    <Load q={q}>{rows=>rows.length?<Table data={rows}/>:<Empty>Aucune évaluation compatible. Les résultats s’afficheront après un calcul terminé.</Empty>}</Load>
  </>
}
