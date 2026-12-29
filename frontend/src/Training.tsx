import { useEffect } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Play, RefreshCw, Square } from 'lucide-react'
import { field, fmt, health, models, request, status, title, uniq, useRead } from './api'
import type { Job, Page, Point } from './api'
import { Empty, JobLine, Load, PageTitle, Panel, Problem } from './ui'
import Chart from './Chart'

interface Detail extends Job {
  checkpoints:{key:string;is_best:boolean;sha256:string;metric_value:number;metric_name:string;epoch:number}[]
  config:unknown
}
interface Campaign {
  state:string;run_id:string;jobs:string[];completed:string[]
  current:null|{stage:string;epoch:number;epochs:number;split:string;seen:number;total:number;mean_loss:number;samples_per_second:number;seconds:number;updated:number}
}
function FullTraining(){
  const job=useRead<Campaign>('/campaign',5000)
  const available=models()
  const imported=available.data?.filter(m=>m.provider==='Colab'&&m.ready&&!m.id.includes(':'))
    .sort((a,b)=>(a.seed??0)-(b.seed??0)||a.model.localeCompare(b.model))??[]
  const j=job.data, p=j?.current
  const state=!j?'':j.state==='paused'?'En pause':j.state==='interrupted'?'Interrompu':status(j.state)
  return <>
    {available.isError&&<Problem error={available.error} retry={()=>available.refetch()}/>}
    {!!imported.length&&<Panel title="KuaiRec · entraînement complet" extra="stack"
      tool={<span className="badge active">Colab · {imported.length} modèles importés</span>}>
      <div className="row">
        <span>{uniq(imported.map(m=>m.hardware)).join(' / ')} · {fmt(imported.reduce((total,m)=>total+(m.seconds??0),0)/3600,2)} h cumulées</span>
        <Link className="textlink" to="/results">Consulter la validation Big</Link>
      </div>
      <div className="scroll"><table>
        <thead><tr><th>Graine</th><th>Modèle</th><th>Train</th><th>Validation</th><th>Durée</th><th>Inspection</th></tr></thead>
        <tbody>{imported.map(m=><tr key={m.id}>
          <td>{m.seed}</td><td><Link className="textlink" to={'/training?id='+m.id+'#suivi'}>{title(m.model)}</Link></td>
          <td>{fmt(m.train_n)}</td><td>{fmt(m.val_n)}</td><td>{fmt(m.seconds==null?null:m.seconds/60,1)} min</td>
          <td><Link className="textlink" to={'/architecture?id='+m.id}>Architecture</Link></td>
        </tr>)}</tbody>
      </table></div>
      <small>Sélectionnez un modèle pour examiner ses pertes par époque et ses checkpoints.</small>
    </Panel>}
    {job.isError&&<Problem error={job.error} retry={()=>job.refetch()}/>}
    {j&&j.state!=='absent'&&<Panel title={imported.length?'Campagne locale · CPU':'KuaiRec · entraînement complet'} extra="stack" tool={<span className={'badge '+j.state}>{state}</span>}>
    <div className="row"><strong>{j.run_id}</strong><span>{j.completed.length} / {j.jobs.length} exécutions terminées</span></div>
    {p&&<>
      <div className="row"><span>{p.stage} · {p.split} · époque {p.epoch} / {p.epochs}</span>
        <b>{fmt(p.seen)} / {fmt(p.total)} transitions · {fmt(p.seen/p.total*100,2)} %</b></div>
      <progress aria-label="Avancement de la phase en cours" value={p.seen} max={p.total}/>
      <div className="row"><span>{fmt(p.samples_per_second,0)} transitions/s</span>
        <span>Perte moyenne {fmt(p.mean_loss,5)}</span><span>{fmt(p.seconds/60,1)} min écoulées</span>
        <small>Mesure du {new Date(p.updated*1000).toLocaleString('fr-FR')}</small></div>
      {j.state==='running'&&Date.now()/1000-p.updated>120&&<p role="alert">Aucune nouvelle mesure depuis deux minutes. Vérifiez le journal local.</p>}
    </>}
    <small>Avancement local de cette époque. Le compteur CPU exclut les entraînements Colab.</small>
  </Panel>}</>
}
function Curves({rows}:{rows:Point[]}){
  if(!rows.length)return <Empty>Aucune mesure enregistrée à ce stade.</Empty>
  const ticks=uniq(rows.map(m=>m.step))
  const label=(p:Point)=>p.split+' · '+p.name
  return <>
    <Chart label="Pertes par étape" x={ticks} series={uniq(rows.map(label)).map(name=>({name,data:ticks.map(t=>rows.find(r=>r.step===t&&label(r)===name)?.value??null)}))}/>
    <details><summary>Consulter les mesures</summary><div className="scroll"><table>
      <thead><tr><th>Partition</th><th>Étape</th><th>Époque</th><th>Mesure</th><th>Valeur</th></tr></thead>
      <tbody>{rows.map((p,i)=><tr key={i}><td>{p.split}</td><td>{p.step}</td><td>{p.epoch}</td><td>{p.name}</td><td>{fmt(p.value,6)}</td></tr>)}</tbody>
    </table></div></details>
  </>
}
function Monitor({id}:{id:string}){
  const path='/training/'+field(id)
  const job=useRead<Detail>(path,3000)
  const active=job.data&&['running','queued','cancelling'].includes(job.data.status)
  const series=useRead<Page<Point>>(path+'/metrics?limit=1000',active?3000:false)
  const cache=useQueryClient()
  const cancel=useMutation({mutationFn:()=>request(path+'/cancel',{}),onSuccess:()=>job.refetch()})
  useEffect(()=>{
    if(active===false){
      cache.invalidateQueries({queryKey:[path+'/metrics?limit=1000']})
      cache.invalidateQueries({queryKey:['/models']})
      cache.invalidateQueries({queryKey:['/evaluation/compare']})
    }
  },[active,path,cache])
  return <Load q={job}>{j=><Panel title={j.model+' · graine '+j.seed} tool={<span className={'badge '+j.status}>{status(j.status)}</span>}>
    <div className="stack">
      <small className="mono">{j.id}</small>
      <div className="row">
        <span>Progression {j.progress==null?'indéterminée':fmt(j.progress*100,1)+' %'}</span>
        {j.started_at&&<span>{fmt((Date.parse(j.finished_at??new Date().toISOString())-Date.parse(j.started_at))/1000,1)} s</span>}
        {active&&<button className="danger" disabled={cancel.isPending||j.status==='cancelling'} onClick={()=>cancel.mutate()}><Square/>Annuler le travail</button>}
      </div>
      <progress aria-label="Progression du calcul" max={1} value={j.progress??undefined}/>
      <Problem error={cancel.error}/>
      {j.error_summary&&<p role="alert">{j.error_summary}</p>}
      {j.model==='Evaluation'?j.status==='completed'&&<Link to="/results" className="textlink">Ouvrir les résultats</Link>:
        <Load q={series}>{p=><Curves rows={p.items}/>}</Load>}
      {j.checkpoints?.map(cp=><div key={cp.key}><b>{cp.is_best?'Meilleur point de contrôle':'Dernier point de contrôle'}</b><p>{cp.metric_name} · {fmt(cp.metric_value,6)}</p><small className="mono">{cp.key} · SHA-256 {cp.sha256}</small></div>)}
      <details><summary>Configuration du travail</summary><pre>{JSON.stringify(j.config,null,2)}</pre></details>
    </div>
  </Panel>}</Load>
}
export default function Training(){
  const h=health(),jobs=useRead<Job[]>('/training',4000)
  const [params,set]=useSearchParams()
  const id=params.get('id')??jobs.data?.[0]?.id
  const task=useMutation({
    mutationFn:(payload:unknown)=>request<{run_id:string}>('/training/start',payload),
    onSuccess:r=>{set({id:r.run_id});jobs.refetch()},
  })
  return <>
    <PageTitle title="Entraînement" actions={<button onClick={()=>{jobs.refetch();h.refetch()}}><RefreshCw/>Actualiser</button>}>
      {h.data?.mode==='real'?'Les calculs KuaiRec et les imports Colab sont suivis séparément.':'Essais synthétiques sur CPU.'}
    </PageTitle>
    {h.data?.mode==='real'&&<FullTraining/>}
    <Load q={h}>{s=><Panel title="Essai court" tool={<span className={'badge '+(s.worker?'live':'queued')}>{s.worker?'Worker disponible':'Worker indisponible'}</span>}>
      {s.mode==='fixture'?<form className="filters" onSubmit={e=>{
        e.preventDefault()
        const f=new FormData(e.currentTarget)
        if(confirm('Utiliser le CPU local pour cet essai court sur données synthétiques ?'))task.mutate({model:f.get('model'),seed:Number(f.get('seed'))})
      }}>
        <label>Modèle<select name="model"><option value="E2">E2 · CQL</option><option value="E7">E7 · AHSA-CQL</option></select></label>
        <label>Graine<input type="number" min={0} max={2147483647} required defaultValue={42} name="seed"/></label>
        <button className="primary" disabled={!s.worker||task.isPending}><Play/>Lancer l’essai</button>
        <small>Préréglage CPU · configs/smoke.yaml</small>
      </form>:<p>Le lancement depuis l’interface est réservé aux données synthétiques.</p>}
      <Problem error={task.error}/>
    </Panel>}</Load>
    <div className="grid-wide" id="suivi">
      {id?<Monitor id={id} key={id}/>:<Empty>Sélectionnez un travail pour suivre sa progression.</Empty>}
      <Panel title="Travaux récents">
        <Load q={jobs}>{rows=>rows.length?<div className="scroll">{rows.map(j=><JobLine key={j.id} job={j}/>)}</div>:<Empty>File vide.</Empty>}</Load>
      </Panel>
    </div>
  </>
}
