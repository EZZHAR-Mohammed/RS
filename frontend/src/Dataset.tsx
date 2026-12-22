import { useState } from 'react'
import { Search } from 'lucide-react'
import { date, field, fmt, useRead } from './api'
import type { EventRow, Item, Page, Stats, User } from './api'
import { Empty, Load, Metric, PageTitle, Panel, Paths, usePager } from './ui'
import Chart from './Chart'

function Catalogue(){
  const pager=usePager()
  const [search,filter]=useState('')
  const q=useRead<Page<Item>>('/dataset/items?limit=12&cursor='+pager.cursor+search)
  return <Panel title="Catalogue complet">
    <form className="filters mb-4" onSubmit={e=>{
      e.preventDefault()
      const data=new FormData(e.currentTarget)
      filter('&search='+field(String(data.get('text')))+'&category='+field(String(data.get('category'))))
      pager.reset()
    }}>
      <label>Vidéo<input name="text" placeholder="Identifiant ou titre" maxLength={100}/></label>
      <label>Catégorie<input name="category" placeholder="Tous niveaux" maxLength={100}/></label>
      <button type="submit"><Search/>Rechercher</button>
    </form>
    <Load q={q}>{p=>p.items.length?<><div className="scroll"><table>
      <thead><tr><th>ID</th><th>Titre original</th><th>Taxonomie</th><th>Durée (s)</th><th>Popularité train</th></tr></thead>
      <tbody>{p.items.map(i=><tr key={i.video_id}><td>#{i.video_id}</td><td style={{minWidth:172}}>{i.title||'—'}</td><td style={{minWidth:210}}><Paths paths={i.category_paths}/></td><td>{fmt(i.duration_ms==null?null:i.duration_ms/1000)}</td><td>{fmt(i.popularity)}</td></tr>)}</tbody>
    </table></div>{pager.render(p.next_cursor,p.items.length)}</>:<Empty>Aucune vidéo pour cette recherche.</Empty>}</Load>
  </Panel>
}

function History({id,where}:{id:number;where:string}){
  const pager=usePager()
  const q=useRead<Page<EventRow>>('/dataset/users/'+id+'/history?'+where+'&limit=12&cursor='+pager.cursor)
  return <Panel title={'Historique · Profil #'+id}>
    <Load q={q}>{p=>p.items.length?<><div className="scroll"><table>
      <thead><tr><th>Date UTC</th><th>Vidéo</th><th>Durée (s)</th><th>Ratio brut</th><th>Normalisé</th></tr></thead>
      <tbody>{p.items.map((v,i)=><tr key={i}><td>{date(v.ts)}</td><td>#{v.video_id}</td><td>{fmt(v.video_duration/1000)}</td><td>{fmt(v.watch_ratio)}</td><td>{fmt(v.normalized)}</td></tr>)}</tbody>
    </table></div>{pager.render(p.next_cursor,p.items.length)}</>:<Empty>Aucune interaction sur la période.</Empty>}</Load>
  </Panel>
}

function Profiles({where}:{where:string}){
  const pager=usePager()
  const q=useRead<Page<User>>('/dataset/users?limit=12&cursor='+pager.cursor)
  const [id,choose]=useState<number>()
  const user=id??q.data?.items[0]?.user_id
  return <div className="two">
    <Panel title="Profils anonymisés" tool={<form className="actions" onSubmit={e=>{e.preventDefault();choose(Number(new FormData(e.currentTarget).get('user')))}}><input type="number" min={0} required name="user" aria-label="Profil" placeholder="ID"/><button aria-label="Afficher ce profil"><Search/></button></form>}>
      <Load q={q}>{p=><><div className="scroll"><table>
        <thead><tr><th>Profil</th><th>Interactions train</th><th>Paires Small avant embargo</th></tr></thead>
        <tbody>{p.items.map(u=><tr key={u.user_id}><td><button aria-pressed={u.user_id===user} onClick={()=>choose(u.user_id)}>#{u.user_id}</button></td><td>{fmt(u.n)}</td><td>{fmt(u.replay_n)}</td></tr>)}</tbody>
      </table></div>{pager.render(p.next_cursor,p.items.length)}</>}</Load>
    </Panel>
    {user!==undefined&&<History key={user+where} id={user} where={where}/>}
  </div>
}

export default function Dataset(){
  const [split,setSplit]=useState('train')
  const [time,setTime]=useState('')
  const [tab,setTab]=useState('Distributions')
  const [scaled,scale]=useState(false)
  const where='split='+split+time
  const q=useRead<Stats>('/dataset/stats?'+where)
  return <>
    <PageTitle title="Jeu de données">Analyse des historiques anonymisés. Le test final reste réservé au protocole expérimental.</PageTitle>
    <Panel>
      <form className="filters" onSubmit={e=>{
        e.preventDefault()
        const f=new FormData(e.currentTarget)
        const mark=(key:string)=>Date.parse(String(f.get(key))+'Z')/1000
        setTime((f.get('start')?'&from_ts='+mark('start'):'')+(f.get('end')?'&to_ts='+mark('end'):''))
      }}>
        <label>Partition<select value={split} onChange={e=>setSplit(e.target.value)}><option value="train">Entraînement</option><option value="val">Validation</option></select></label>
        <label>Depuis (UTC)<input type="datetime-local" step={1} name="start"/></label>
        <label>Jusqu’au (UTC)<input type="datetime-local" step={1} name="end"/></label>
        <button type="submit" className="primary">Filtrer la période</button>
        <button type="reset" onClick={()=>{setTime('');setSplit('train')}}>Réinitialiser</button>
      </form>
    </Panel>
    <Load q={q}>{s=><>
      <div className="metrics">
        <Metric label="Interactions" value={fmt(s.n)}/>
        <Metric label="Profils" value={fmt(s.users)}/>
        <Metric label="Vidéos distinctes" value={fmt(s.items)}/>
        <Metric label="Période UTC" value={<small>{date(s.start)}<br/>{date(s.end)}</small>}/>
      </div>
      <div className="actions">{['Distributions','Vidéos','Profils','Audit'].map(t=><button key={t} aria-pressed={t===tab} onClick={()=>setTab(t)}>{t}</button>)}</div>
      {tab==='Distributions'&&<>
        <div className="two">
          <Panel title={'Watch Ratio '+(scaled?'normalisé':'brut')} tool={<button disabled={!s.normalized_hist} onClick={()=>scale(!scaled)}>{scaled?'Voir le ratio brut':'Voir le ratio normalisé'}</button>}>
            <small>{scaled?'Divisé par le 95ᵉ centile du train par durée, puis borné à 1.':'Classes de 0,1 · dernière classe ≥ 3'}</small>
            <Chart label="Interactions par Watch Ratio" kind="bar" x={(scaled?s.normalized_hist:s.ratio_hist).map(([b])=>b)} series={[{name:'Interactions',data:(scaled?s.normalized_hist:s.ratio_hist).map(([,n])=>n)}]}/>
          </Panel>
          <Panel title="Durée nominale"><small>Classes de 5 secondes · dernière classe ≥ 120 s</small>
            <Chart label="Durée des vidéos" xUnit=" s" kind="bar" x={s.duration_hist.map(([b])=>b)} series={[{name:'Interactions',data:s.duration_hist.map(([,n])=>n)}]}/>
          </Panel>
        </div>
        <Panel title="Répartition par thème"><small>Les 20 premières catégories racines · premier chemin de chaque vidéo</small>
          <Chart label="Interactions par thème" kind="bar" x={s.categories.map(([b])=>b)} series={[{name:'Interactions',data:s.categories.map(([,n])=>n)}]}/>
        </Panel>
      </>}
      {tab==='Audit'&&<Panel title="Audit du jeu complet" tool={<span className="badge">{s.mode}</span>}><pre>{JSON.stringify(s.audit,null,2)}</pre></Panel>}
      {tab==='Vidéos'&&<Catalogue/>}
      {tab==='Profils'&&<Profiles where={where}/>}
    </>}</Load>
  </>
}
