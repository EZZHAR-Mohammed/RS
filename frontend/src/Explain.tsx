import { useSearchParams } from 'react-router-dom'
import { Link } from 'react-router-dom'
import { field, fmt, useRead } from './api'
import type { Reference, Decision } from './api'
import { Empty, Load, Metric, PageTitle, Panel, Paths } from './ui'
import { DecayLab } from './DecayLab'

type RecordDetails=Decision & {model:string;step:number}

function DecisionMath({d}:{d:RecordDetails}){
  if(d.q==null)return null
  const second=d.alternatives[0]
  return <Panel title="Pourquoi cette vidéo ?" extra="decision-lab">
    <div className="math-grid">
      <div><small>Choix du critique</small><b>Q = {fmt(d.q,5)}</b>
        <p>{second?'La vidéo #'+second.video_id+' suit avec un écart de '+fmt(d.q-second.score,6):'Aucun autre candidat enregistré.'}</p>
      </div>
      {d.predicted_watch!=null&&d.saturation!=null&&<div>
        <small>Ratio estimé avant et après exposition</small>
        <b>{fmt(d.predicted_watch+d.saturation,5)} → {fmt(d.predicted_watch,5)}</b>
        <p>La différence F vaut {fmt(d.saturation,6)}. Elle réduit la récompense pendant l’apprentissage de E7.</p>
      </div>}
    </div>
    <p>Le critique choisit le plus grand score Q parmi les candidats admissibles. {d.exposure.length>0&&'L’exposition entre aussi dans Q avec un poids appris. Une baisse de la prédiction de visionnage ne garantit donc pas une baisse de Q.'}</p>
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
      <Metric label="Saturation F" value={fmt(d.saturation,6)} note="Baisse prédictive estimée"/>
      <Metric label="Porte de fusion" value={fmt(d.gate)} note="Intérêts court et long terme"/>
    </div>
    <DecisionMath d={d}/>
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
    {d.exposure?.some(l=>l.tau_seconds!=null&&l.tau_seconds>0)&&<DecayLab key={id} levels={d.exposure}/>}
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
