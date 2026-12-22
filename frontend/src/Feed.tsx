import { useEffect, useRef, useState } from 'react'
import { Bookmark, Check, ChevronDown, CirclePlay, EyeOff, Heart, Pause, Play, RotateCcw, SkipForward, Square, ThumbsDown, Trash2, Volume2, VolumeX } from 'lucide-react'
import { ApiError, fmt, request, uniq, useRead } from './api'
import type { FeedOptions, Feedback, Recommendation, Session, Video } from './api'
import { Credits } from './Credits'
import { Empty, Load, PageTitle, Panel, Paths, Problem, Waiting } from './ui'
import { WatchClock } from './watch'
import './feed.css'

const SESSION='reclab.live'
interface Permit {id:string; key:string}
const initial:Feedback={like:false,dislike:false,save:false,hide_topic:false,ended:false,replays:0}
interface Payload {event_id:string;state_version:number;recommendation_id:string;watch_ms:number;duration_ms:number;feedback:Feedback;end_session:boolean}
const seconds=(ms:number)=>fmt(ms/1000,1)+' s'

function Start({clips,options,onStart,waiting}:{clips:Video[];options:FeedOptions;onStart:(prefs:string[],model:string)=>void;waiting:boolean}){
  const [model,setModel]=useState(options.experimental??options.baseline)
  const [consent,allow]=useState(false)
  const [prefs,pick]=useState<string[]>([])
  const topics=uniq(clips.map(c=>c.category_paths[0][0]))
  if(!clips.length)return <Empty>Aucun média autorisé pour la lecture.</Empty>
  return <div className="two">
    <section className="themes"><div className="clip-grid">{topics.map(t=>{
      const c=clips.find(v=>v.category_paths[0][0]===t)!
      const selected=prefs.includes(t)
      return <button key={t} aria-pressed={selected} onClick={()=>pick(selected?prefs.filter(v=>v!==t):[...prefs,t])}>
        <img alt="" src={c.thumbnail_url}/><span>{t}{selected&&<Check/>}</span>
      </button>
    })}</div><Credits clips={clips} label="Crédits des films et des vignettes"/></section>
    <Panel extra="stack onboard">
      <div className="eyebrow">Session anonyme · {Math.min(clips.length,20)} clips maximum</div>
      <h2>Choisissez vos thèmes</h2>
      <p>Sélection facultative. Vous pouvez aimer, masquer un thème ou passer une vidéo en faisant défiler le lecteur.</p>
      <div className="stack">
        <label>Modèle de recommandation
          <select value={model} onChange={e=>setModel(e.target.value)} disabled={waiting}>
            {options.experimental&&<option value={options.experimental}>AHSA-CQL · {options.experimental}</option>}
            <option value={options.baseline}>Classement thématique · sans IA</option>
          </select>
        </label>
        {model===options.experimental?<div>
          <span className="badge fixture">Expérimental hors domaine</span>
          <p>Le pilote ajoute son score Q à vos préférences et à la nouveauté du thème. Son contrôle sur {options.cold_support} observations de vidéos inédites dans KuaiRec ne valide pas ces films. En cas d’indisponibilité, le classement thématique prend le relais.</p>
        </div>:<p>Vos choix et la nouveauté des thèmes déterminent le classement. Aucun score AHSA-CQL.{!options.experimental&&options.mode==='licensed'?' Le pilote est indisponible.':''}</p>}
      </div>
      <div><h3>Confidentialité</h3><p>Les réactions et la durée active sont enregistrées localement au passage au clip suivant ou à la fin de la session. Vous pouvez les effacer ici. La session expire après 24 h.</p></div>
      <label className="check"><input type="checkbox" checked={consent} onChange={e=>allow(e.target.checked)}/>J’accepte cet enregistrement pour la démonstration.</label>
      <button className="primary" disabled={!consent||waiting} onClick={()=>onStart(prefs,model)}><CirclePlay/>Démarrer la session</button>
    </Panel>
  </div>
}

function Player({decision,version,submit,blocked}:{decision:Recommendation;version:number;submit:(body:Payload)=>void;blocked:boolean}){
  const {item}=decision
  const [feedback,reactTo]=useState(initial)
  const [playing,showPlay]=useState(false)
  const [muted,mute]=useState(true)
  const [volume,setVolume]=useState(1)
  const [position,seek]=useState(0)
  const [unplayable,failed]=useState(false)
  const [watch,setWatch]=useState(0)
  const video=useRef<HTMLVideoElement>(null)
  const timer=useRef(new WatchClock())
  const locked=useRef(false)

  useEffect(()=>{
    const v=video.current!
    let visible=false,playing=false,first=true
    const sync=()=>{
      const active=!locked.current&&visible&&!document.hidden&&playing&&!v.paused&&!v.ended&&!v.seeking&&v.readyState>=3
      timer.current.change(active)
      showPlay(!v.paused&&!v.ended)
      setWatch(timer.current.read())
      seek(Math.min(item.duration_ms,Math.round(v.currentTime*1000)))
    }
    let completed=false
    const finish=()=>{completed=true;reactTo(f=>({...f,ended:true}))}
    const start=()=>{
      if(!visible||document.hidden||locked.current){v.pause();return}
      if(completed){completed=false;reactTo(f=>({...f,replays:f.replays+1}))}
      playing=true;sync()
    }
    const wait=()=>{playing=false;sync()}
    const check=()=>{
      if(!visible||document.hidden) v.pause()
      else if(first){first=false;v.play().catch(sync)}
      sync()
    }
    const observer=new IntersectionObserver(entries=>{visible=entries[entries.length-1].intersectionRatio>=.7;check()},{threshold:[0,.7,1]})
    observer.observe(v)
    const stop=['pause','waiting','ended','seeking','emptied','error']
    stop.forEach(name=>v.addEventListener(name,wait))
    v.addEventListener('playing',start)
    v.addEventListener('ended',finish)
    v.addEventListener('timeupdate',sync)
    document.addEventListener('visibilitychange',check)
    return ()=>{
      observer.disconnect()
      stop.forEach(name=>v.removeEventListener(name,wait))
      v.removeEventListener('playing',start)
      v.removeEventListener('ended',finish)
      v.removeEventListener('timeupdate',sync)
      document.removeEventListener('visibilitychange',check)
      v.pause()
      timer.current.change(false)
    }
  },[item.duration_ms])
  const toggle=()=>{
    const el=video.current!
    if(el.paused){el.play().catch(()=>failed(true));return}
    // Pause is synchronous, but its media event is queued after the click.
    el.pause()
    timer.current.change(false)
    setWatch(timer.current.read())
    showPlay(false)
  }
  const send=(end=false,buttons=feedback)=>{
    if(locked.current||blocked)return
    locked.current=true
    video.current?.pause()
    timer.current.change(false)
    submit({event_id:crypto.randomUUID(),state_version:version,recommendation_id:decision.id,watch_ms:timer.current.read(),duration_ms:item.duration_ms,feedback:buttons,end_session:end})
  }
  return <section className="screen">
    <div className="player">
    <div className="reel" tabIndex={0} aria-label="Lecteur. Espace pour lire ou suspendre. Flèche bas pour passer." onKeyDown={e=>{
      if(e.target!==e.currentTarget||blocked)return
      if(e.key==='ArrowDown'){e.preventDefault();if(!e.repeat)send()}
      if(e.key===' '){e.preventDefault();if(!e.repeat)toggle()}
    }} onScroll={e=>{if(e.currentTarget.scrollTop>e.currentTarget.clientHeight*.45)send()}}>
      <div className="frame">
        <video ref={video} muted={muted} playsInline preload="metadata" src={item.media_url} poster={item.thumbnail_url}
          aria-label={item.title} onError={()=>failed(true)}/>
        <div className="clip-number">CLIP {decision.step} · {item.category_paths[0][0]}</div>
        <div className="movie-info">
          <h2 aria-live="polite">{item.title}</h2>
          <small>{item.author} · {item.license_name}</small>
          {unplayable&&<p role="alert">Lecture indisponible. Passez au clip suivant.</p>}
          <input type="range" aria-label="Position de lecture" min={0} max={item.duration_ms} value={position} step={1}
            aria-valuetext={seconds(position)} disabled={blocked||unplayable} onChange={e=>{
              const ms=e.currentTarget.valueAsNumber
              timer.current.change(false)
              seek(ms)
              video.current!.currentTime=ms/1000
            }}/>
          <div className="row elapsed">
            <span>{seconds(position)} / {seconds(item.duration_ms)}</span>
            <span data-testid="watch">{seconds(watch)} actives</span>
          </div>
          <div className="row">
            <div className="actions">
              <button disabled={blocked||unplayable} aria-label={playing?'Pause':'Lecture'} onClick={toggle}>{playing?<Pause/>:<Play/>}</button>
              {item.has_audio?<><button disabled={blocked} aria-label={muted?'Activer le son':'Couper le son'} onClick={()=>{
                if(muted&&!volume){video.current!.volume=1;setVolume(1)}
                mute(!muted)
              }}>{muted?<VolumeX/>:<Volume2/>}</button>
              <input type="range" aria-label="Volume" min={0} max={1} step={.05} value={muted?0:volume} disabled={blocked} onChange={e=>{
                const level=e.currentTarget.valueAsNumber
                video.current!.volume=level;setVolume(level);mute(!level)
              }}/></>:<small>Sans son</small>}
            </div>
            <button disabled={blocked} onClick={()=>send()}><SkipForward/>Suivant</button>
          </div>
        </div>
      </div>
      <div className="sentinel"><ChevronDown/>Clip suivant</div>
    </div>
    <div className="reactions">
      <button disabled={blocked} aria-pressed={feedback.like} onClick={()=>reactTo({...feedback,like:!feedback.like})}><Heart/>J’aime</button>
      <button disabled={blocked} aria-pressed={feedback.save} onClick={()=>reactTo({...feedback,save:!feedback.save})}><Bookmark/>Sauvegarder</button>
      <button disabled={blocked} title="Exclure cette famille et réduire le poids du thème" onClick={()=>send(false,{...feedback,like:false,dislike:true})}><ThumbsDown/>Pas intéressé</button>
      <button disabled={blocked} onClick={()=>send(false,{...feedback,like:false,hide_topic:true})}><EyeOff/>Masquer {item.category_paths[0][0]}</button>
      <button disabled={blocked} onClick={()=>send(true)}><Square/>Terminer</button>
    </div>
    </div>
    <div className="caption"><small>{item.description}</small>
      <Credits clips={[item]} label="Crédits et licence du clip"/>
    </div>
  </section>
}

function Inspector({session}:{session:Session}){
  const d=session.recommendation
  const prev=session.history.at(-1)
  const topics=(size:number)=>{
    const past=session.history.slice(-size).map(h=>h.topic)
    return uniq(past).map(t=>t+' × '+past.filter(v=>v===t).length).join(' · ')||'Aucun clip'
  }
  return <aside className="stack">
    {d&&<Panel title="AI Inspector" extra="inspector" tool={<span className="badge live">Étape {d.step}</span>}>
        <div className="stack">
          <div className="row"><small className="mono">Live · {d.provenance}</small>
            {d.ood&&d.scores.q_value!=null&&<span className="badge fixture">Hors domaine</span>}</div>
          <Paths paths={d.item.category_paths}/>
          <div>{d.reason_codes.map(r=><p key={r}>{r}</p>)}</div>
          <dl>
            <dt>Score de classement</dt><dd><b>{fmt(d.score,4)}</b></dd>
            <dt>Nouveauté du thème</dt><dd>{fmt(d.scores.diversity)}</dd>
            <dt>Retour estimé Q</dt><dd data-testid="q-value">{fmt(d.scores.q_value,4)}</dd>
            <dt>Visionnage normalisé prédit</dt><dd>{fmt(d.scores.predicted_watch_ratio,4)}</dd>
            <dt>Saturation estimée F</dt><dd data-testid="penalty">{fmt(d.scores.estimated_saturation,5)}</dd>
            {prev&&<><dt>Lecture active précédente</dt><dd>{seconds(prev.watch_ms)}</dd></>}
          </dl>
          <small>{d.scores.q_value==null?'Classement thématique seul. Aucun score appris.':'Le score ajoute 0,5 × tanh(Q) au classement thématique. F mesure une baisse prédite, sans interprétation causale.'}</small>
        </div>
      {!!d.exposure?.length&&<details><summary>Exposition avant lecture · {d.exposure.length} niveaux</summary>
        <small>Catégories KuaiRec associées au clip. Les niveaux inconnus sont omis.</small>
        {d.exposure.map(n=><div className="node" key={n.level}>
          <b>Niveau {n.level} · {n.category}</b>
          <dl><dt>Exposition</dt><dd>{fmt(n.exposure,4)}</dd>
            <dt>Décroissance τ</dt><dd>{fmt(n.tau_seconds,1)} s</dd>
            <dt>Sensibilité b</dt><dd>{fmt(n.coefficient,4)}</dd>
            <dt>Contribution b × E au logit soustrait</dt><dd>{fmt(n.contribution,5)}</dd></dl>
        </div>)}
      </details>}
      {d.windows&&<details><summary>Mémoire et fusion</summary>
        <p>Gate moyen du court terme · {fmt(d.gate,4)}</p>
        <small>{d.gate==null?'Profil initial sans historique.':'Moyenne des coefficients de fusion. Voici les thèmes observés dans chaque fenêtre.'}</small>
        <p>Court terme · {d.windows.short} max.</p><small>{topics(d.windows.short)}</small>
        <p>Long terme · {d.windows.long} max.</p><small>{topics(d.windows.long)}</small>
      </details>}
      {d.alternatives.length>0&&<details><summary>Autres candidats · {d.alternatives.length}</summary>
        {d.alternatives.map(c=><div className="row past" key={c.id}><span>{c.title}{c.q!=null&&<small>Q · {fmt(c.q,4)}</small>}</span><b>{fmt(c.score,4)}</b></div>)}
      </details>}
    </Panel>}
    <Panel title="Historique de session" tool={<span className="badge">{session.history.length}</span>}>
      {session.history.length===0?<p>Le premier retour apparaîtra après le changement de clip.</p>:<div className="scroll">
        {session.history.slice().reverse().map((h,i)=><div className="row past" key={i}>
          <div>{h.title}<small>{h.topic}{h.feedback.like?' · aimé':''}{h.feedback.dislike?' · refusé':''}{h.feedback.save?' · sauvegardé':''}{h.feedback.hide_topic?' · masqué':''}</small></div>
          <div>{seconds(h.watch_ms)}<small>Ratio brut {fmt(h.watch_ratio)}{h.feedback.replays?' · '+h.feedback.replays+' relecture(s)':''}</small></div>
        </div>)}
      </div>}
    </Panel>
  </aside>
}

export default function Feed(){
  const clips=useRead<Video[]>('/videos')
  const options=useRead<FeedOptions>('/feed/options')
  const [inspect,setInspect]=useState(true)
  const [permit,setPermit]=useState<Permit|null>(()=>JSON.parse(sessionStorage.getItem(SESSION)??'null'))
  const [session,update]=useState<Session|null>(null)
  const [busy,waiting]=useState(false)
  const [fault,showFault]=useState<Error|null>(null)
  const retry=useRef<(()=>void)|undefined>(undefined)
  const pending=useRef(false)
  const forget=()=>{sessionStorage.removeItem(SESSION);sessionStorage.removeItem(SESSION+'.pending');setPermit(null);update(null);setInspect(true)}
  function act(task:()=>Promise<void>,repeat=true){
    if(pending.current)return
    pending.current=true;waiting(true);showFault(null)
    retry.current=repeat?()=>act(task):undefined
    task().catch(error=>{
      if(error instanceof ApiError && [410,404].includes(error.status)){forget();retry.current=undefined}
      showFault(error)
    }).finally(()=>{waiting(false);pending.current=false})
  }
  useEffect(()=>{
    if(!permit||session)return
    const cached=sessionStorage.getItem(SESSION+'.pending')
    if(cached)submit(JSON.parse(cached))
    else act(async()=>update(await request('/feed/'+permit.id+'/state',undefined,permit.key)))
  },[permit,session])
  const start=(preferences:string[],model_version:string)=>act(async()=>{
    const s=await request<Session>('/feed/session',{preferences,model_version,consent:true})
    const p={id:s.id,key:s.key!}
    sessionStorage.setItem(SESSION,JSON.stringify(p))
    setPermit(p);update(s)
  },false)
  const submit=(body:Payload)=>act(async()=>{
    const base='/feed/'+permit!.id
    sessionStorage.setItem(SESSION+'.pending',JSON.stringify(body))
    try{
      update(await request<Session>(base+'/feedback',body,permit!.key))
    }catch(e){
      if(!(e instanceof ApiError)||e.status!==409)throw e
      update(await request<Session>(base+'/state',undefined,permit!.key))
    }
    sessionStorage.removeItem(SESSION+'.pending')
  })
  const clear=()=>{
    if(!confirm('Effacer la session, les préférences et tous les retours enregistrés ?'))return
    act(async()=>{await request('/feed/'+permit!.id,undefined,permit!.key,'DELETE');forget()})
  }
  return <>
    <PageTitle title="Fil vidéo" actions={permit&&<div className="actions">
      {session?.recommendation&&<button aria-expanded={inspect} onClick={()=>setInspect(!inspect)}>{inspect?'Masquer':'Afficher'} l’inspecteur</button>}
      <button className="danger" disabled={busy} onClick={clear}><Trash2/>Effacer la session</button>
    </div>}>
      {options.data?.mode==='licensed'?'Wikimedia Commons · Films sous licence libre':options.data?.mode==='fixture'?'Démo synthétique · Animations locales':'Catalogue local'} · Hors KuaiRec
    </PageTitle>
    <Problem error={fault} retry={retry.current}/>
    {!permit?<Load q={clips}>{rows=><Load q={options}>{opts=><Start options={opts} clips={rows} waiting={busy} onStart={start}/>}</Load>}</Load>:
    !session?!fault&&<Waiting/>:<div className={'feed-layout'+(!inspect&&session.recommendation?' cinema':'')}>
      {session.recommendation?<Player key={session.recommendation.id} decision={session.recommendation} version={session.state_version} blocked={busy||!!fault} submit={submit}/>:
        <Panel title="Session terminée" extra="stack"><p>Votre historique reste accessible jusqu’à son expiration ou sa suppression.</p>
          <button disabled={busy} onClick={clear}><RotateCcw/>Effacer et choisir de nouveaux thèmes</button>
        </Panel>}
      {(inspect||!session.recommendation)&&<Inspector session={session}/>}
    </div>}
  </>
}
