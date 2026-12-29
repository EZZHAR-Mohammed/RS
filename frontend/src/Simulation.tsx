import { useEffect, useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router-dom'
import { ArrowRight, Download, FastForward, Pause, Play, RotateCcw, StepForward } from 'lucide-react'
import { download, field, fmt, health, models, request, title, useRead } from './api'
import type { Decision, Model, Nullable, Page, ReplayContract, Simulation as Sim, User } from './api'
import { Empty, Load, PageTitle, Panel, Paths, Problem, usePager } from './ui'
import Chart from './Chart'
import { Comparison } from './Comparison'

type SetupProps={options:Model[];replay:boolean;contract?:ReplayContract|null;onStart:(s:Sim)=>void}

export function Setup({options,replay,contract,onStart}:SetupProps){
  const [mode,setMode]=useState(replay?'replay':'contextual')
  const frozen=mode==='replay'?contract:null
  const imported=options.filter(m=>m.provider==='Colab'&&m.seed!=null)
  const [source,setSource]=useState('colab')
  const full=mode==='contextual'&&imported.length>0&&source==='colab'
  const seeds=(frozen?Object.keys(frozen.paired):[...new Set(imported.map(m=>String(m.seed)))]).sort((a,b)=>Number(a)-Number(b))
  const [selected,selectSeed]=useState('')
  const seed=seeds.includes(selected)?selected:seeds[0]
  const group=frozen?.paired[seed]??(full?{
    E2:imported.find(m=>m.model==='E2'&&String(m.seed)===seed)?.id,
    E7:imported.find(m=>m.model==='E7'&&String(m.seed)===seed)?.id,
  }:undefined)
  const base=options.find(m=>m.id===group?.E2 && m.model==='E2')
  const ahsa=options.find(m=>m.id===group?.E7 && m.model==='E7')
  const ablations=full?imported.filter(m=>String(m.seed)===seed&&['E3','E6','E8'].includes(m.model)):[]
  const policies=base&&ahsa?[base,ahsa,...ablations,{...base,id:'greedy:'+base.id,model:'Greedy'},...options.filter(m=>m.id==='popularity')]:[]
  return <Panel title="Conditions communes">
    <div className="filters">
      <label>Environnement<select value={mode} onChange={e=>setMode(e.target.value)}>{replay&&<option value="replay">Replay historique</option>}<option value="contextual">Simulateur contextuel</option></select></label>
      {mode==='contextual'&&!!imported.length&&<label>Entraînement<select value={source} onChange={e=>setSource(e.target.value)}>
        <option value="colab">Complet · Colab</option><option value="pilot">Pilote · CPU</option>
      </select></label>}
      {(frozen||full)&&<label>Graine<select value={seed} onChange={e=>selectSeed(e.target.value)}>{seeds.map(s=><option key={s}>{s}</option>)}</select></label>}
    </div>
    {!replay&&<small>Le replay historique est réservé au protocole final.</small>}
    {full&&base&&<p>Juge commun · {base.id}. Les retours prédits servent à explorer le modèle.</p>}
    {(frozen||full)&&!policies.length?<Empty>La paire de modèles est indisponible pour cette graine.</Empty>:
      <Conditions key={mode+'-'+source+'-'+seed} mode={mode} options={frozen||full?policies:options.filter(m=>m.provider!=='Colab')} contract={frozen} seed={seed} full={full} onStart={onStart}/>}
  </Panel>
}

function Conditions({mode,options,contract,seed,full,onStart}:Omit<SetupProps,'replay'>&{mode:string;seed:string;full:boolean}){
  const pager=usePager()
  const users=useRead<Page<User>>('/dataset/users?supported=true&limit=30&cursor='+pager.cursor+(contract?'&frozen=true':''))
  const base=options.find(m=>m.model==='E2')??options[0]
  const ahsa=options.find(m=>m.model==='E7')??options.find(m=>m!==base)
  const [ids,pick]=useState([base,ahsa].flatMap(m=>m?[m.id]:[]))
  const task=useMutation({mutationFn:(body:unknown)=>request<Sim>('/simulations',body),onSuccess:onStart})
  return <Load q={users}>{p=>!p.items.length?<Empty>Aucun profil avec le support nécessaire.</Empty>:<form className="stack" onSubmit={e=>{
      e.preventDefault()
      const data=new FormData(e.currentTarget)
      task.mutate({models:ids,user_id:Number(data.get('user')),mode,seed:Number(contract||full?seed:data.get('seed')),horizon:contract?.horizon??Number(data.get('horizon')),...(full?{cohort:'colab'}:{})})
    }}>
      <div className="filters">
        <label>Profil<select name="user" required>{p.items.map(u=><option key={u.user_id} value={u.user_id}>#{u.user_id}{mode==='replay'&&' · '+u.replay_n+' paires'}</option>)}</select></label>
        {!contract&&!full&&<label>Graine<input name="seed" type="number" min={0} max={2147483647} defaultValue={42} required/></label>}
        <label>Horizon<input name="horizon" type="number" min={1} max={20} defaultValue={contract?.horizon??20} readOnly={!!contract} required/></label>
      </div>
      {(pager.cursor>0||p.next_cursor!=null)&&<div onClick={e=>e.preventDefault()}>{pager.render(p.next_cursor,p.items.length)}</div>}
      <h3>Politiques à comparer · 1 à {Math.min(5,options.length)}</h3>
      <div className="actions">{options.map(m=><button type="button" key={m.id} aria-pressed={ids.includes(m.id)} disabled={!ids.includes(m.id)&&ids.length>=5} onClick={()=>pick(ids.includes(m.id)?ids.filter(i=>i!==m.id):[...ids,m.id])}>{title(m.model)}<small>{m.id}</small></button>)}</div>
      <Problem error={task.error}/>
      <div className="row">
        <small>Historique initial vide pour tous. En mode contextuel, le profil et la graine déterminent les candidats. Le simulateur prédit le retour après chaque choix.</small>
        <button className="primary" type="submit" disabled={task.isPending||!ids.length}><Play/>Créer la simulation</button>
      </div>
    </form>}</Load>
}

export function cumulative(rows:Decision[],predicted=false):Nullable[]{
  let sum:Nullable=0
  return rows.map(row=>{
    const value=predicted?row.normalized:row.watch_ratio
    sum=sum==null||value==null?null:sum+value
    return sum
  })
}
function Policy({name,rows}:{name:string;rows:Decision[]}){
  const d=rows.at(-1)
  return <Panel title={name} tool={<span className="badge active">{rows.length} choix</span>}>
    {d?<div className="stack">
      <div><h3>#{d.video_id} · {d.title||'Sans titre'}</h3><small>{d.source==='predicted'?'Prédiction du simulateur':'Retour observé'}{d.judge_run&&' · '+d.judge_run}</small></div>
      <Paths paths={d.category_paths}/>
      <dl>
        {d.source==='observed'&&<><dt>Ratio brut</dt><dd>{fmt(d.watch_ratio)}</dd></>}
        <dt>Ratio normalisé {d.source==='predicted'?'prédit':''}</dt><dd>{fmt(d.normalized)}</dd>
        <dt>Retour Q</dt><dd>{fmt(d.q)}</dd>
        <dt>Saturation estimée</dt><dd>{fmt(d.saturation)}</dd>
      </dl>
      <Link className="textlink" to={'/explain?id='+d.recommendation_id}>Examiner cette décision <ArrowRight/></Link>
      <div className="scroll"><table><thead><tr><th>Étape</th><th>Vidéo</th><th>{d.source==='predicted'?'Ratio normalisé prédit':'Ratio brut'}</th></tr></thead>
        <tbody>{rows.map((r,i)=><tr key={r.recommendation_id}><td>{i+1}</td><td><Link className="textlink" to={'/explain?id='+r.recommendation_id}>#{r.video_id}</Link></td><td>{fmt(r.source==='predicted'?r.normalized:r.watch_ratio)}</td></tr>)}</tbody>
      </table></div>
    </div>:<Empty>Avancez d’une étape pour calculer le premier choix.</Empty>}
  </Panel>
}

function Trace({id,worker,reset}:{id:string;worker:boolean;reset:()=>void}){
  const path='/simulations/'+field(id),cache=useQueryClient()
  const [playing,play]=useState(false)
  const [poll,watch]=useState(false)
  const state=useRead<Sim>(path,poll?1500:false)
  const s=state.data
  const mutate=useMutation({
    mutationFn:(action:string)=>request<Sim>(path+'/'+action,{state_version:s?.state_version}),
    onSuccess:r=>{cache.setQueryData([path],r);cache.invalidateQueries({queryKey:['/recommendations']})},
    onError:()=>{play(false);state.refetch()},
  })
  useEffect(()=>{watch(s?.status==='running')},[s?.status])
  useEffect(()=>{
    if(!playing||mutate.isPending||s?.status!=='active')return
    const handle=window.setTimeout(()=>{if(document.hidden)play(false);else mutate.mutate('step')},1100)
    return ()=>clearTimeout(handle)
  },[playing,mutate.isPending,mutate.mutate,s?.state_version,s?.status])
  const running=s?.status==='running'
  const locked=mutate.isPending||s?.status!=='active'
  return <>
    <div className="actions">
      <button className="primary" disabled={locked||playing} onClick={()=>mutate.mutate('step')}><StepForward/>Étape suivante</button>
      <button disabled={locked&&!playing} onClick={()=>play(!playing)}>{playing?<><Pause/>Pause</>:<><Play/>Lecture</>}</button>
      {running?<button disabled={mutate.isPending} onClick={()=>mutate.mutate('cancel')}>Arrêter le calcul</button>:
        <button disabled={locked||playing||!worker} title={worker?'Calcul par le worker':'Worker indisponible'} onClick={()=>mutate.mutate('run')}><FastForward/>Jusqu’à la fin</button>}
      <button disabled={running||mutate.isPending} onClick={reset}><RotateCcw/>Réinitialiser</button>
      <button disabled={!s} onClick={()=>download('simulation-'+id+'.json',JSON.stringify(s,null,2))}><Download/>Trace JSON</button>
    </div>
    <Problem error={mutate.error} retry={()=>state.refetch()}/>
    <Load q={state}>{r=><>
      <Panel>
        <div className="row">
          <b aria-live="polite">{r.status==='ended'?'Terminé':running?'Calcul en cours':mutate.isPending?'Calcul…':'Décision'} · {r.current_step} / {r.horizon}</b>
          <span className="badge">{r.mode==='replay'?'Replay · retour observé':'Contexte · retour prédit'}</span>
          <span>Profil #{r.user_id} · graine {r.seed}</span>
        </div>
        <progress max={r.horizon} value={r.current_step} aria-label="Avancement de la simulation"/>
      </Panel>
      <Comparison key={r.id} session={r}/>
      <h2>Dernière décision de chaque politique</h2>
      <div className="two">{Object.entries(r.policies).map(([key,rows])=><Policy key={key} name={key} rows={rows}/>)}</div>
      <Panel title={r.mode==='contextual'?'Cumul du ratio normalisé prédit':'Cumul du Watch Ratio brut'}>
        <Chart label={r.mode==='contextual'?'Somme des ratios normalisés prédits par étape':'Somme des ratios bruts par étape'} x={Array.from({length:r.current_step},(_,i)=>i+1)} series={Object.entries(r.policies).map(([name,rows])=>({name,data:cumulative(rows,r.mode==='contextual')}))}/>
      </Panel>
    </>}</Load>
  </>
}
export default function Simulation(){
  const [params,set]=useSearchParams()
  const id=params.get('id')
  const m=models(),h=health(),cache=useQueryClient()
  const ready=m.data?.filter(x=>x.ready)??[]
  return <>
    <PageTitle title="Simulation">Comparez des recommandations sur le même profil sans modifier les poids des modèles.</PageTitle>
    {id?<Trace id={id} key={id} reset={()=>set({})} worker={!!h.data?.worker}/>:
      <Load q={m}>{()=>ready.length?<Load q={h}>{data=><Setup key={JSON.stringify([data.replay,data.replay_contract])} options={ready} replay={data.replay&&(data.mode==='fixture'||!!data.replay_contract)} contract={data.replay_contract} onStart={s=>{cache.setQueryData(['/simulations/'+s.id],s);set({id:s.id})}}/>}</Load>:<Empty>Préparez les données ou entraînez un modèle pour commencer.</Empty>}</Load>}
  </>
}
