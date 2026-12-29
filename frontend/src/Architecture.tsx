import { useEffect, useState } from 'react'
import { DecayLab } from './DecayLab'
import { useSearchParams } from 'react-router-dom'
import { Background, Controls, ReactFlow, Position } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { field, fmt, models, title, useRead } from './api'
import type { Forward, Network } from './api'
import { Empty, Load, ModelOption, PageTitle, Panel } from './ui'

const design=[
  ['item','Entrée vidéo','Métadonnées et catégories → représentation de la vidéo candidate. Un identifiant inconnu n’est pas assimilé à une vidéo déjà vue.'],
  ['history','Historique causal','Seules les interactions antérieures apportent un ratio observé. La représentation du profil fusionne mémoire longue et récente.'],
  ['state','État et préférence','Une porte apprise pondère les deux horizons. Le réseau estime la préférence de base p₀ avant toute réduction liée à l’exposition.'],
  ['exposure','Exposition AHSA','Chaque compteur décroît selon exp(−Δt/τ). Les constantes temporelles dépendent du profil et des catégories dans le modèle complet.'],
  ['reward','Récompense','Le ratio normalisé est complété par un bonus de diversité et une pénalité prédictive F. Leur poids dépend de la variante.'],
  ['q','Réseau Q discret','Le score de retour porte sur chaque candidat admissible. La perte conservative ajoute à la perte TD la différence entre logsumexp des scores et Q de l’action observée.'],
] as const
const positions=[[0,10],[0,138],[235,76],[475,10],[475,138],[710,76]]
const vertical=[[0,0],[180,0],[90,100],[0,200],[180,200],[90,300]]
const links=[[0,2],[1,2],[2,3],[2,4],[3,5],[4,5]]
const details=[
  ['models/encoder.py · Interest.items','candidates','items','Projection du texte, de la durée et des catégories. La base MiniLM reste gelée sur KuaiRec.'],
  ['models/encoder.py · Interest.state','history','gate','GRU à deux couches et moyenne pondérée par le délai. La fusion est apprise pendant le préentraînement.'],
  ['models/encoder.py · Interest.forward','history','state','Prédiction du prochain item par entropie croisée et du ratio par perte de Huber.'],
  ['models/saturation.py · AHSA.forward','state','exposure','Erreur quadratique sur le visionnage. E7 partage les incréments du chemin et les régularise selon le support.'],
  ['reward.py · shaped','watch','penalty','Récompense calculée sur les observations passées, coefficients fixés par la variante. La pénalité est gelée pendant CQL.'],
  ['models/cql.py · Critic.forward','items','q','CQL discret de Kumar et al. (2020), avec réseau cible et pénalité sur les actions échantillonnées.'],
] as const
function Flow({model,forward}:{model:string;forward?:Forward|null}){
  const [selected,select]=useState(3)
  const [narrow,setNarrow]=useState(()=>window.innerWidth<660)
  useEffect(()=>{
    const update=()=>setNarrow(window.innerWidth<660)
    window.addEventListener('resize',update)
    return ()=>window.removeEventListener('resize',update)
  },[])
  const layout=narrow?vertical:positions
  const base=['E1','E2','E3'].includes(model)
  const active=base&&selected===3?2:selected
  const nodes=design.flatMap(([id,label],i)=>base&&i===3?[]:[{
    id, data:{label},position:{x:layout[i][0],y:layout[i][1]},sourcePosition:narrow?Position.Bottom:Position.Right,targetPosition:narrow?Position.Top:Position.Left,
    style:{background:i===active?'#423877':'#202e4a',border:'1px solid '+(i===active?'#c1b9ff':'#526894'),borderRadius:10,color:'#f4f6ff',fontSize:14,padding:'16px 5px',width:174},
  }])
  const edges=(base?[...links,[2,5]]:links).filter(([a,b])=>!base||!(a===3||b===3)).map(([a,b])=>({id:a+'-'+b,source:design[a][0],target:design[b][0],style:{stroke:'#8097d8',strokeWidth:2}}))
  const [code,input,output,objective]=details[active]
  const shape=(k:string)=>forward?.shapes[k]?.join(' × ')
  return <Panel title="Flux conceptuel" tool={<span className="badge">Schéma pédagogique</span>}>
    <div style={{height:narrow?390:265,borderRadius:12,overflow:'hidden'}}>
      <ReactFlow key={String(narrow)} colorMode="dark" nodes={nodes} edges={edges} nodesDraggable={false} nodesConnectable={false} minZoom={.25} fitView fitViewOptions={{padding:.1}} onNodeClick={(_,node)=>select(design.findIndex(([id])=>id===node.id))}>
        <Controls position="bottom-left" orientation="horizontal" showInteractive={false}/><Background gap={18}/>
      </ReactFlow>
    </div>
    <div className="actions my-4">{nodes.map(n=>{
      const i=design.findIndex(([id])=>n.id===id)
      return <button key={n.id} aria-pressed={active===i} onClick={()=>select(i)}>{n.data.label}</button>
    })}</div>
    <p>{base&&active===4&&model!=='E3'?'Récompense de base issue du ratio normalisé observé. Aucun bonus ni pénalité de saturation.':active===5&&model==='E1'?'Contrôle DQN. Le poids de la perte conservative est nul.':design[active][2]}</p>
    <div className="mt-3 stack">
      <small className="mono">{code}</small>
      {!(active===5&&model==='E1')&&<p>{objective}</p>}
      {forward&&<div className="actions">
        {[input,output,...(active===3?['tau','effects','penalty']:[])].filter(k=>shape(k)).map(k=><span className="badge mono" key={k}>{k} · {shape(k)}</span>)}
      </div>}
    </div>
  </Panel>
}

function Artifact({id}:{id:string}){
  const q=useRead<Network>('/models/'+field(id)+'/architecture')
  return <Load q={q}>{a=><>
    {a.model==='Popularity'?<Panel title="Popularité"><p>Les vidéos sont classées à partir des comptages de la partition d’entraînement.</p></Panel>:<Flow key={a.model} model={a.model} forward={a.forward}/>}
    {a.forward&&<Panel title="Passage mesuré sur la validation" tool={<span className="badge">{id}</span>}>
      <div className="row">
        <span>Premier passage · {fmt(a.forward.first_ms)} ms</span>
        <span>p50 · {fmt(a.forward.p50_ms)} ms</span>
        <span>p95 · {fmt(a.forward.p95_ms)} ms</span>
        <span>Checkpoint · {fmt(a.forward.checkpoint_bytes)} octets</span>
      </div>
      <small className="mt-3">CPU · {a.forward.repeats} répétitions après le premier passage sur le même état et {a.forward.shapes.candidates[1]} candidats. Calcul du réseau seul, hors chargement, base et HTTP.</small>
    </Panel>}
    {['E6','E7','E8'].includes(a.model)&&<DecayLab key={id}/>}
    <div className="two">
      <Panel title={title(a.model)+' · modules du manifeste'} tool={<span className="badge">v{a.version}</span>}>
        <dl>{Object.entries(a.architecture??{}).map(([key,v])=><div key={key} className="contents"><dt>{key}</dt><dd>{fmt(v)}</dd></div>)}
          <dt>Paramètres au total</dt><dd><b>{fmt(a.parameters)}</b></dd>
        </dl>
      </Panel>
      <Panel title="Configuration enregistrée">
        <p className="mb-2">{a.forward?'Sélectionnez une étape du graphe pour consulter les dimensions mesurées.':'Dimensions configurées. Aucune mesure de passage disponible pour cette version.'}</p>
        <pre>{JSON.stringify(a.config,null,2)}</pre>
        {a.code_hash&&<small className="mono mt-2">Code · {a.code_hash}</small>}
      </Panel>
    </div>
  </>}</Load>
}
export default function Architecture(){
  const q=models()
  const [params,set]=useSearchParams()
  const rows=q.data?.filter(m=>m.ready&&!m.id.startsWith('greedy:'))??[]
  const id=params.get('id')??rows.find(r=>r.model==='E7')?.id??rows.find(r=>r.model==='E2')?.id??rows[0]?.id
  return <>
    <PageTitle title="Architecture">Sélectionnez un module pour examiner son rôle dans la recommandation.</PageTitle>
    <Load q={q}>{()=>id?<><label>Modèle et version<select value={id} onChange={e=>set({id:e.target.value})}>{rows.map(r=><ModelOption m={r} key={r.id}/>)}</select></label>
      <Artifact id={id}/>
    </>:<><Empty>Aucun point de contrôle disponible.</Empty><Flow model="E7"/></>}</Load>
  </>
}
