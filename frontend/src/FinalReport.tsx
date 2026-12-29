import { useState } from 'react'
import { ArrowDownRight, ArrowUpRight, ArrowRightLeft, Download, Minus } from 'lucide-react'
import { download, fmt } from './api'
import type { Nullable } from './api'
import { Panel } from './ui'
import './research.css'

export type Effect = {
  n:number; value:Nullable; e2:Nullable; e7:Nullable; relative_pct:Nullable;
  lower_ci:Nullable; upper_ci:Nullable; direction:'higher'|'lower'|'uncertain'|'insufficient'
}
export type Primary={
  interval_level:number; family_alpha:number; bootstrap_seed:number; contrast:string;
  effects:Record<'ILD'|'watch_raw',Effect>;
  reading:'both_higher'|'both_lower'|'trade_off'|'inconclusive'|'insufficient'
}
const verdict={
  both_higher:'Les deux critères favorisent AHSA-CQL',
  both_lower:'Les deux critères favorisent CQL',
  trade_off:'Un compromis entre visionnage et diversité',
  inconclusive:'Aucun avantage conjoint établi',
  insufficient:'Effectifs insuffisants pour conclure',
}
const directions={higher:'Hausse',lower:'Baisse',uncertain:'Sens incertain',insufficient:'Support insuffisant'}
const signed=(n:Nullable,d=5)=>n!=null?(n>0?'+':'')+fmt(n,d):'—'
type Key='watch_raw'|'ILD'

function EffectCard({name,e,level}:{name:string;e:Effect;level:number}){
  const Icon=e.direction==='higher'?ArrowUpRight:e.direction==='lower'?ArrowDownRight:Minus
  const range=Math.max(Math.abs(e.lower_ci??0),Math.abs(e.upper_ci??0),Math.abs(e.value??0),1e-9)*1.15
  const x=(v:number)=>50+50*v/range
  return <div className="final-effect">
    <div className="row"><h3>{name}</h3><span className="badge"><Icon size={15}/>{directions[e.direction]}</span></div>
    <div className="effect-values"><div><small>CQL · E2</small><b>{fmt(e.e2,5)}</b></div>
      <div><small>AHSA-CQL · E7</small><b>{fmt(e.e7,5)}</b></div>
      <div><small>Écart E7 − E2</small><b>{signed(e.value)}</b></div>
    </div>
    {e.lower_ci!=null&&e.upper_ci!=null&&e.value!=null&&<>
      <div className="effect-axis" role="img" aria-label={'Écart '+signed(e.value)+' avec intervalle de '+signed(e.lower_ci)+' à '+signed(e.upper_ci)}>
        <i style={{left:x(e.lower_ci)+'%',width:(x(e.upper_ci)-x(e.lower_ci))+'%'}}/>
        <b style={{left:x(e.value)+'%'}}/>
      </div>
      <div className="row"><small>Favorise CQL</small><small>0</small><small>Favorise E7</small></div>
    </>}
    <div className="effect-interval">IC ajusté à {fmt(level*100,2)} % <b>{e.lower_ci==null?'Indisponible':'['+signed(e.lower_ci)+' à '+signed(e.upper_ci)+']'}</b></div>
    <small>{fmt(e.n)} profils appariés · Écart relatif {e.relative_pct==null?'indisponible':signed(e.relative_pct,3)+' %'}</small>
  </div>
}

type Report={primary:Primary;users:number;horizon:number;seed_order:number[];catalogue:number;
  protocol_hash?:string;profiles_exhausting_catalogue?:number;bootstrap?:number;export_id:string;
  metrics:{model:string;metric:string;by_seed?:Nullable[]}[]}
export function FinalSummary({report:r}:{report:Report}){
  const [view,show]=useState<Key>('watch_raw')
  const p=r.primary
  const delta=r.metrics.find(m=>m.model==='E7'&&m.metric==='delta_'+view)
  return <Panel extra="final-summary">
    <div className="row">
      <span className="eyebrow"><ArrowRightLeft size={16}/>Test final · KuaiRec Small</span>
      <button onClick={()=>download(r.export_id+'.json',JSON.stringify(r,null,2))}><Download/>Exporter la synthèse</button>
    </div>
    <h2>{verdict[p.reading]}</h2>
    <p>Retours historiques observés · {fmt(r.users)} profils · {fmt(r.catalogue)} vidéos admissibles · {r.horizon} décisions par session · {r.seed_order.length} graines</p>
    <div className="final-grid">
      <EffectCard name="Ratio de visionnage brut" e={p.effects.watch_raw} level={p.interval_level}/>
      <EffectCard name="Diversité thématique · ILD" e={p.effects.ILD} level={p.interval_level}/>
    </div>
    <small>Le trait central indique zéro. Le point représente l’écart moyen et le segment son intervalle ajusté. Chaque axe a sa propre échelle. Le replay compare des sélections de vidéos sur des retours fixes.</small>
    <details>
      <summary>Vérifier les trois graines et le protocole</summary>
      <div className="actions">{(['watch_raw','ILD'] as const).map(key=><button key={key} aria-pressed={view===key}
        onClick={()=>show(key)}>{key==='watch_raw'?'Ratio brut':'Diversité ILD'}</button>)}</div>
      <div className="seeds-strip">{r.seed_order.map((s,i)=><div key={s}><small>Graine {s} · E7 − E2</small><b>{signed(delta?.by_seed?.[i]??null,6)}</b></div>)}</div>
      <p>Moyenne des graines à poids égal par profil, puis {fmt(r.bootstrap)} rééchantillonnages appariés. Les deux critères principaux utilisent la correction de Bonferroni. Si un intervalle contient zéro, le sens de cet effet reste incertain. Cela ne démontre pas l’équivalence.</p>
      <p>Pour {fmt(r.profiles_exhausting_catalogue)} profils, les {r.horizon} choix épuisent le catalogue. Le changement d’ordre laisse les deux critères inchangés lorsqu’ils sont définis.</p>
      <small className="mono">Empreinte du gel · {r.protocol_hash}</small>
    </details>
  </Panel>
}
