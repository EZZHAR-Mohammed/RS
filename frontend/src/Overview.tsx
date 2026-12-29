import { ArrowRight, Boxes, CirclePlay, Database, Layers, Users, Video } from 'lucide-react'
import { Link } from 'react-router-dom'
import { fmt, health, models, title, trainStats, useRead } from './api'
import type { Job, Video as Media } from './api'
import { Empty, JobLine, Load, Metric, PageTitle, Panel } from './ui'
import Chart from './Chart'
import { Credits } from './Credits'
import { StudyBanner } from './StudyBanner'

function Diagram(){
  const columns=[[2,20,38,56,74,92],[10,32,54,76,98],[4,24,44,64,84],[19,51,83],[51]]
  return <svg aria-label="Schéma conceptuel des couches de décision" className="diagram" viewBox="0 0 210 110" fill="none">
    <defs>
      <linearGradient id="beam"><stop stopColor="#7869f6"/><stop offset="1" stopColor="#55efce"/></linearGradient>
      <filter id="glow" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="4"/></filter>
    </defs>
    {columns.slice(0,-1).flatMap((c,i)=>c.flatMap((from,j)=>columns[i+1].map((to,k)=>
      <path key={[i,j,k].join()} d={`M${10+i*46} ${from} C${36+i*46} ${from},${30+i*46} ${to},${56+i*46} ${to}`} stroke="url(#beam)" strokeWidth=".6" strokeOpacity={i===3||Math.abs(from-to)<20?.8:.22}/>)))}
    {columns.flatMap((c,i)=>c.map((cy,j)=><g key={[i,j].join()} transform={`translate(${10+i*46} ${cy})`}>
      <circle r={i===4?10:5} fill={i>2?'#60ecdc':'#a299ff'} opacity=".55" filter="url(#glow)"/>
      <circle r={i===4?7:3.5} fill="#171f40" stroke={i>2?'#6deed9':'#aea5ff'} strokeWidth="1"/>
      <circle r={i===4?3:1.5} fill={i>2?'#77ffe1':'#d2cdff'}/>
    </g>))}
  </svg>
}

export default function Overview(){
  const stats=trainStats(),m=models(),jobs=useRead<Job[]>('/training',12000),videos=useRead<Media[]>('/videos'),h=health()
  const ready=m.data?.filter(i=>i.ready&&!i.id.startsWith('greedy:')&&i.id!=='popularity')
  return <>
    <PageTitle title="Vue d’ensemble" actions={<Link className="btn primary" to="/simulation"><CirclePlay/>Nouvelle simulation</Link>}>
      {h.data?.mode==='fixture'?'Essais techniques sur données synthétiques · Partie entraînement':h.data?.mode==='real'?'KuaiRec · Partie entraînement':'Laboratoire de recommandation séquentielle'}
    </PageTitle>
    {h.data?.mode==='real'&&<StudyBanner final={!!h.data.final_report}/>}
    <Load q={stats}>{s=><div className="metrics">
      <Metric label="Interactions" icon={<Layers/>} value={fmt(s.n)} note="Événements retenus"/>
      <Metric label="Utilisateurs" icon={<Users/>} value={fmt(s.users)} note="Profils distincts"/>
      <Metric label="Vidéos" icon={<Video/>} value={fmt(s.items)} note="Identifiants distincts"/>
      <Metric label="Modèles prêts" icon={<Boxes/>} value={fmt(ready?.length)} note="Points de contrôle"/>
    </div>}</Load>
    <div className="grid-wide">
      <Panel extra="hero">
        <div className="eyebrow"><Boxes size={16}/>Modèle de recherche</div>
        <h2>AHSA-CQL</h2>
        <p>Comment le temps écoulé depuis la dernière exposition à un thème influence-t-il la recommandation ?</p>
        <Link className="btn" to="/architecture">Explorer le modèle <ArrowRight/></Link>
        <Diagram/>
      </Panel>
      <Panel extra="preview">
        <Load q={videos}>{clips=><>
          <div className="posters">{clips.slice(0,3).map(c=><img key={c.id} src={c.thumbnail_url} alt={c.title}/>)}</div>
          <Credits clips={clips.slice(0,3)} label="Crédits des vignettes"/>
          <div className="row"><h2>Fil vidéo</h2><span className="badge live">Live</span></div>
          <p>{clips.length?clips.length+(clips[0].source_url.startsWith('https://')?' vidéos sous licence libre · Hors KuaiRec.':' animations locales · Fixture de test.'):'Aucun clip disponible.'}</p>
          <Link to="/feed" className="textlink">Ouvrir le lecteur <ArrowRight/></Link>
        </>}</Load>
      </Panel>
      <Panel title="Distribution du Watch Ratio" tool={<Link className="textlink" to="/dataset"><Database/>Explorer</Link>}>
        <Load q={stats}>{s=><><small>Interactions par intervalle de ratio brut</small>
          <Chart label="Interactions par Watch Ratio" kind="bar" x={s.ratio_hist.map(v=>v[0])} series={[{name:'Interactions',data:s.ratio_hist.map(v=>v[1])}]}/></>}</Load>
      </Panel>
      <Panel title="Activité récente" tool={<Link className="textlink" to="/training">Voir tout <ArrowRight/></Link>}>
        <Load q={jobs}>{rows=>rows.length?rows.slice(0,4).map(job=><JobLine key={job.id} job={job}/>):<Empty>Aucun travail enregistré.</Empty>}</Load>
      </Panel>
    </div>
    <Panel title="Modèles enregistrés" tool={<Link className="textlink" to="/results">Résultats <ArrowRight/></Link>}>
      <Load q={m}>{rows=>rows.length?<div className="model-catalogue">{rows.filter(x=>!x.id.startsWith('greedy:')).map(x=><Link key={x.id} className="btn" to={x.id==='popularity'?'/simulation':'/architecture?id='+x.id}>
        <span className={'dot '+(x.ready?'online':'')}/>{title(x.model)}<small>{x.id}</small>
      </Link>)}</div>:<Empty>Aucun modèle enregistré.</Empty>}</Load>
    </Panel>
  </>
}
