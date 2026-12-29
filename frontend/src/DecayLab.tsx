import { useId, useState } from 'react'
import { RotateCcw } from 'lucide-react'
import { fmt } from './api'
import type { Exposure } from './api'
import { Panel } from './ui'
import './research.css'

export function residual(delay:number,tau:number){return Math.exp(-delay/tau)}

export function DecayLab({levels=[]}:{levels?:Exposure[]}){
  const id=useId()
  const valid=levels.filter(l=>l.tau_seconds!=null&&l.tau_seconds>0)
  const [index,select]=useState(0)
  const [delay,move]=useState(60)
  const [custom,adjust]=useState<number|null>(null)
  const node=valid[index]
  const base=node?.tau_seconds??60
  const tau=custom??base
  const remaining=residual(delay,tau)
  const maximum=Math.ceil(Math.max(120,delay,3*tau,3*base)/60)*60
  const x=(t:number)=>36+t*528/maximum
  const y=(v:number)=>159-140*v
  const points=(scale:number)=>Array.from({length:181},(_,i)=>{
    const t=maximum*i/180
    return (i?'L':'M')+x(t)+' '+y(residual(t,scale))
  }).join(' ')
  return <Panel title="Décroissance théorique" extra="decision-lab"
    tool={<span className="badge fixture">Illustration pédagogique</span>}>
    <p>Après une exposition unitaire, quelle fraction reste en mémoire ? Faites varier le délai et la constante de temps τ. Les décisions et les poids du modèle restent inchangés.</p>
    <div className="decay-layout">
      <div>
        <div className="row">
          <div><small>Fraction restante à {fmt(delay)} s</small><strong className="decay-value">{fmt(remaining*100,2)} %</strong></div>
          <span className="mono">exp(−{fmt(delay)} / {fmt(tau,1)})</span>
        </div>
        <svg className="decay-plot" viewBox="0 0 590 194" role="img"
          aria-label={'Décroissance exponentielle, '+fmt(remaining*100,2)+' % après '+fmt(delay)+' secondes'}>
          <defs><linearGradient id={id} x1="0%" x2="0%" y1="0%" y2="100%">
            <stop stopColor="#67e6d3" stopOpacity=".32"/><stop offset="1" stopColor="#67e6d3" stopOpacity=".01"/>
          </linearGradient></defs>
          {[0,.5,1].map(v=><g key={v}><path d={'M36 '+y(v)+'h528'} stroke="#3b4965" strokeDasharray="4 5"/>
            <text x={27} y={y(v)+5} textAnchor="end">{v*100}</text></g>)}
          {[0,.25,.5,.75,1].map(v=><text key={v} x={x(v*maximum)} y={185}
            textAnchor={v===1?'end':v?'middle':'start'}>{fmt(v*maximum/60,2)} min</text>)}
          <path d={points(tau)+' L564 159 H36 Z'} fill={'url(#'+id+')'}/>
          {tau!==base&&<path d={points(base)} fill="none" stroke="#b9a5ff" strokeWidth={2} strokeDasharray="5 4"/>}
          <path d={points(tau)} fill="none" stroke="#64e6cc" strokeWidth={3}/>
          <path d={'M'+x(delay)+' 16 V159'} stroke="#a2b1cb" strokeDasharray="4 3"/>
          <circle cx={x(delay)} cy={y(remaining)} r="5" stroke="white" strokeWidth={2} fill="#207e73"/>
        </svg>
        <small>{tau!==base?'La courbe violette en pointillés montre la référence. ':''}
          À un délai égal à τ, il reste environ 36,8 % du signal initial.</small>
      </div>
      <div className="stack decay-tools">
        {node?<label>Niveau de la décision
          <select value={index} onChange={e=>{select(Number(e.target.value));adjust(null)}}>
            {valid.map((l,i)=><option key={i} value={i}>Niveau {l.level} · {l.category}</option>)}
          </select>
        </label>:<small>Exemple théorique · τ initial de 60 s</small>}
        <label><span className="row">Délai depuis l’exposition <b>{fmt(delay)} s</b></span>
          <input type="range" aria-label="Délai en secondes" min={0} max={3600} step={1} value={delay} onChange={e=>move(Number(e.target.value))}/>
        </label>
        <label><span className="row">Constante τ <b>{fmt(tau,2)} s</b></span>
          <input type="range" aria-label="Constante tau en secondes" min={15} max={3600} step={1} value={Math.round(tau)} onChange={e=>adjust(Number(e.target.value))}/>
        </label>
        <div className="actions">
          {[15,60,600,3600].map(v=><button key={v} aria-pressed={tau===v} onClick={()=>adjust(v)}>{fmt(v)} s</button>)}
        </div>
        <button onClick={()=>{adjust(null);move(60)}}><RotateCcw/>Revenir à τ = {fmt(base,2)} s</button>
        <small>{node?'La référence correspond au τ moyen enregistré à ce niveau. ':''}La courbe illustre une seule exposition avant agrégation. Elle ne mesure pas la fatigue ressentie.</small>
      </div>
    </div>
  </Panel>
}
