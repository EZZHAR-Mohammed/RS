import { ArrowUpRight, FlaskConical } from 'lucide-react'
import { Link } from 'react-router-dom'
import { fmt, useRead } from './api'
import type { Aggregate } from './api'
import type { Primary } from './FinalReport'
import './research.css'

interface Summary {export_id:string;primary?:Primary;users:number;horizon:number;seed_order:number[]}

export function StudyBanner({final}:{final:boolean}){
  const test=useRead<Summary[]>('/evaluation/replay',false,final)
  const val=useRead<Aggregate[]>('/evaluation/aggregates',false,!final)
  const report=test.data?.find(x=>x.export_id==='small-v04')
  const main=val.data?.find(x=>x.export_id==='full-main')
  const endpoints=report?.primary?.effects
  if(final?!endpoints:!main)return null
  const signals=endpoints?
    [{label:'Ratio brut',...endpoints.watch_raw},{label:'Diversité ILD',...endpoints.ILD}]:
    ['NDCG@10','HR@10'].map(metric=>({label:metric,
      e2:main?.metrics.find(m=>m.model==='E2'&&m.metric===metric)?.value,
      e7:main?.metrics.find(m=>m.model==='E7'&&m.metric===metric)?.value}))
  return <Link to="/results" className="study-banner">
    <div>
      <div className="eyebrow"><FlaskConical size={15}/>{final?'Évaluation finale · Small':'Validation · Big'}</div>
      <h2>CQL et AHSA-CQL</h2>
      <small>{fmt(report?.users??main?.users)} profils · {report?report.horizon+' choix par session':'Classement de la vidéo observée'}</small>
      <span className="textlink">Voir les intervalles <ArrowUpRight/></span>
    </div>
    <div className="study-data">
      <span>Mesure</span><span>CQL</span><span>AHSA-CQL</span>
      {signals.map(x=><div className="contents" key={x.label}><b>{x.label}</b><strong>{fmt(x.e2,5)}</strong><strong>{fmt(x.e7,5)}</strong></div>)}
    </div>
  </Link>
}
