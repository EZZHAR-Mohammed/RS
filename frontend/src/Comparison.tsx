import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowUpRight, ChevronLeft, ChevronRight, GitCompareArrows, Repeat2 } from 'lucide-react'
import { fmt, title } from './api'
import type { Decision, Nullable, Simulation } from './api'
import { Panel } from './ui'
import './research.css'

type Entry=Pick<Decision,'category_paths'|'normalized'|'watch_ratio'>

export function sessionStats(rows:Entry[],predicted:boolean){
  const roots=rows.map(d=>new Set(d.category_paths.filter(p=>p.length>0).map(p=>p[0])))
  let pairs=0,adjacent=0,repeated=0,distance=0
  const repeats:(boolean|null)[]=rows.map(()=>null)
  roots.forEach((a,i)=>{
    if(!a.size)return
    for(let j=0;j<i;j++){
      const b=roots[j]
      if(!b.size)continue
      const common=[...b].filter(root=>a.has(root)).length
      pairs++
      distance+=1-common/(a.size+b.size-common)
      if(j===i-1){
        adjacent++
        if(common)repeated++
        repeats[i]=common>0
      }
    }
  })
  const watch=rows.map(d=>predicted?d.normalized:d.watch_ratio)
  const mean=watch.length&&watch.every((v):v is number=>v!=null&&Number.isFinite(v))
    ?watch.reduce((sum,v)=>sum+v,0)/watch.length:null
  return {mean,ild:pairs?distance/pairs:null,repeat:adjacent?repeated/adjacent:null,
    repeated,adjacent,pairs,repeats}
}

function label(id:string){
  if(id.startsWith('greedy:'))return 'Greedy'
  const key=id.match(/(?:^|-)(E[1-8])(?:-|$)/)?.[1]
  return title(key??id)
}

function Stat({name,value,note,percent=false}:{name:string;value:Nullable;note:string;percent?:boolean}){
  return <div className="duel-stat">
    <small>{name}</small>
    <strong>{percent&&value!=null?fmt(value*100,1)+' %':fmt(value,4)}</strong>
    <small>{note}</small>
  </div>
}

function Track({name,rows,step,horizon,predicted,pick}:{
  name:string;rows:Decision[];step:number;horizon:number;predicted:boolean;pick:(n:number)=>void
}){
  const stats=sessionStats(rows.slice(0,step),predicted)
  const timeline=sessionStats(rows,predicted).repeats
  const item=rows[step-1]
  return <div className="duel-track">
    <div className="row">
      <h3>{label(name)}</h3>
      <Link className="textlink" to={'/explain?id='+item.recommendation_id}>
        Décision {step} · #{item.video_id}<ArrowUpRight size={14}/>
      </Link>
    </div>
    <div className="track-line" style={{gridTemplateColumns:'repeat('+horizon+', minmax(0,1fr))'}}>
      {Array.from({length:horizon},(_,i)=>{
        const status=timeline[i]==null?'non comparable':timeline[i]?'thème répété':'autre thème'
        return <button key={i} type="button" aria-pressed={step===i+1} disabled={i>=rows.length}
          data-kind={timeline[i]==null?'unknown':timeline[i]?'repeat':'change'}
          aria-label={label(name)+' · étape '+(i+1)+' · '+(i>=rows.length?'à venir':status)}
          title={'Étape '+(i+1)+' · '+(i>=rows.length?'à venir':status)} onClick={()=>pick(i+1)}>
          {timeline[i]===true?<Repeat2 size={12}/>:null}
        </button>
      })}
    </div>
    <div className="track-stats">
      <Stat name={predicted?'Ratio prédit':'Ratio brut'} value={stats.mean} note={step+' choix'}/>
      <Stat name="Diversité ILD" value={stats.ild} note={stats.pairs+' paires'}/>
      <Stat name="Répétition" value={stats.repeat} percent note={stats.repeated+' sur '+stats.adjacent+' transitions'}/>
    </div>
    <div className="row"><small>Score Q <b>{fmt(item.q,4)}</b></small>
      <small>Saturation estimée F <b>{fmt(item.saturation,5)}</b></small></div>
    <div className="track-topic">{[...new Set(item.category_paths.flatMap(p=>p.slice(0,1)))].join(' · ')||'Thème inconnu'}</div>
  </div>
}

export function Comparison({session:s}:{session:Simulation}){
  const keys=Object.keys(s.policies)
  const [left,setLeft]=useState(keys[0])
  const [right,setRight]=useState(keys[1])
  const [frame,setFrame]=useState<number|null>(null)
  if(keys.length<2||!s.current_step||!s.policies[left]||!s.policies[right])return null
  const total=Math.min(s.current_step,s.policies[left].length,s.policies[right].length)
  if(!total)return null
  const step=Math.min(frame??total,total)
  const same=s.policies[left].slice(0,step).filter((r,i)=>r.video_id===s.policies[right][i].video_id).length
  const pick=(n:number)=>setFrame(n===total?null:n)
  return <Panel extra="duel" title="Comparaison des trajectoires" tool={<span className="badge">
    <GitCompareArrows size={15}/>{same} choix identiques sur {step}</span>}>
    {keys.length>2&&<div className="filters">
      {[left,right].map((value,i)=><label key={i}>{i?'Comparer avec':'Première politique'}
        <select value={value} onChange={e=>(i?setRight:setLeft)(e.target.value)}>
          {keys.map(k=><option key={k} value={k} disabled={k===(i?left:right)}>{label(k)} · {k}</option>)}
        </select>
      </label>)}
    </div>}
    <div className="duel-grid">
      {[left,right].map(k=><Track key={k} name={k} rows={s.policies[k]} horizon={s.horizon} step={step}
        predicted={s.mode==='contextual'} pick={pick}/>)}
    </div>
    <div className="row duel-legend">
      <div className="actions"><span><i/>Autre thème</span><span><i/>Thème répété</span><span><i/>Sans comparaison</span></div>
      <small>Retour {s.mode==='contextual'?'normalisé prédit':'brut observé'} · indicateurs cumulés jusqu’à l’étape choisie</small>
    </div>
    <div className="duel-controls">
      <button aria-label="Revoir la décision précédente" disabled={step<=1} onClick={()=>pick(step-1)}><ChevronLeft/></button>
      <input type="range" aria-label="Étape comparée" min={1} max={total} value={step} disabled={total===1}
        onChange={e=>pick(Number(e.target.value))}/>
      <button aria-label="Revoir la décision suivante" disabled={step>=total} onClick={()=>pick(step+1)}><ChevronRight/></button>
      <output>{step} / {total}</output>
      <button onClick={()=>setFrame(null)} disabled={frame==null}>Dernier choix</button>
    </div>
    <details><summary>Comment lire les trajectoires ?</summary>
      <p>Choisissez une étape pour revoir les deux décisions, sans relancer le modèle. La répétition désigne une racine commune entre deux vidéos consécutives renseignées. L’ILD mesure la distance de Jaccard moyenne entre toutes les paires renseignées. Un tiret signale une mesure indisponible. Les scores Q appartiennent à chaque politique. Une session isolée ne suffit pas à classer les modèles.</p>
    </details>
  </Panel>
}
