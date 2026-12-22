import { useSearchParams } from 'react-router-dom'
import { Link } from 'react-router-dom'
import { field, fmt, useRead } from './api'
import type { Reference, Decision, Exposure } from './api'
import { Empty, Load, Metric, PageTitle, Panel, Paths } from './ui'
import Chart from './Chart'

type RecordDetails=Decision & {model:string;step:number}

function Recovery({levels}:{levels:Exposure[]}){
  const known=levels.filter(x=>x.tau_seconds!=null&&x.tau_seconds>0)
  if(!known.length)return null
  const times=Array.from({length:41},(_,i)=>Math.round(i*Math.max(...known.map(l=>l.tau_seconds!))/10))
  return <Panel title="Décroissance théorique" tool={<span className="badge fixture">Illustration pédagogique</span>}>
    <p>Fraction restante d’une exposition unitaire après un délai Δt, exp(−Δt/τ). Cette courbe utilise les constantes de la décision et ne mesure pas la satisfaction.</p>
    <Chart label="Fraction résiduelle par délai" x={times} xUnit=" s" series={known.map(l=>({name:l.level+' · '+l.category,data:times.map(t=>Math.exp(-t/l.tau_seconds!))}))}/>
  </Panel>
}

function Detail({id}:{id:string}){
  const q=useRead<RecordDetails>('/recommendations/'+field(id)+'/explanation')
  return <Load q={q}>{d=><>
    <Panel title={'#'+d.video_id+' · '+(d.title||'Sans titre')} tool={<span className="badge">{d.source}</span>}>
      <p className="mb-3">{d.model} · Décision {d.step}</p><Paths paths={d.category_paths}/>
    </Panel>
    <div className="metrics">
      <Metric label="Valeur Q" value={fmt(d.q)} note="Retour estimé"/>
      <Metric label="Prédiction" value={fmt(d.predicted_watch)} note="Watch Ratio normalisé"/>
      <Metric label="Saturation F" value={fmt(d.saturation)} note="Baisse prédictive estimée"/>
      <Metric label="Porte de fusion" value={fmt(d.gate)} note="Intérêts court et long terme"/>
    </div>
    <div className="grid-wide">
      <Panel title="Exposition avant la décision">
        {d.exposure?.length?<div className="scroll"><table><thead><tr><th>Niveau</th><th>Catégorie</th><th>Exposition</th><th>τ (s)</th><th>Coefficient</th><th>Contribution</th></tr></thead>
          <tbody>{d.exposure.map((l,i)=><tr key={i}><td>{l.level}</td><td>{l.category}</td><td>{fmt(l.exposure)}</td><td>{fmt(l.tau_seconds)}</td><td>{fmt(l.coefficient)}</td><td>{fmt(l.contribution)}</td></tr>)}</tbody>
        </table></div>:<Empty>Cette politique ne fournit pas de détail par niveau.</Empty>}
      </Panel>
      <Panel title="Autres candidats">
        {d.alternatives?.length?<div className="stack">{d.alternatives.map(c=><div key={c.video_id} className="row"><span>Vidéo #{c.video_id}</span><b>{fmt(c.score)}</b></div>)}</div>:<Empty>Aucune alternative enregistrée.</Empty>}
      </Panel>
    </div>
    <Recovery levels={d.exposure??[]}/>
    <details><summary>Trace enregistrée</summary><pre>{JSON.stringify(d,null,2)}</pre></details>
  </>}</Load>
}

export default function Explain(){
  const [params,set]=useSearchParams()
  const q=useRead<Reference[]>('/recommendations')
  const id=params.get('id')??q.data?.[0]?.id
  return <>
    <PageTitle title="Explicabilité">Les contributions décrivent le calcul du modèle. Un tiret indique une valeur indisponible.</PageTitle>
    <Load q={q}>{rows=>id?<><label>Décision enregistrée<select value={id} onChange={e=>set({id:e.target.value})}>
      {!rows.some(r=>r.id===id)&&<option value={id}>{id}</option>}
      {rows.map(r=><option value={r.id} key={r.id}>{r.model} · étape {r.step} · {r.title} · {r.id.slice(0,6)}</option>)}
    </select></label><Detail id={id}/></>:<Empty>Aucune décision enregistrée. <Link className="textlink" to="/simulation">Démarrer une simulation</Link></Empty>}</Load>
  </>
}
