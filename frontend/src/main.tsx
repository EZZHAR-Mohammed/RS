/// <reference types="vite/client" />
import { lazy, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, Navigate, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Activity, BarChart3, Boxes, ChevronRight, CirclePlay, Database, FlaskConical, LayoutGrid, Menu, PanelLeft, ScanSearch, Video, X } from 'lucide-react'
import { health, models } from './api'
import { Problem, Waiting } from './ui'
import './styles.css'

const routes = [
  ['/', 'Vue d’ensemble', LayoutGrid, lazy(()=>import('./Overview'))],
  ['/feed', 'Fil vidéo', Video, lazy(()=>import('./Feed'))],
  ['/dataset', 'Jeu de données', Database, lazy(()=>import('./Dataset'))],
  ['/architecture', 'Architecture', Boxes, lazy(()=>import('./Architecture'))],
  ['/training', 'Entraînement', Activity, lazy(()=>import('./Training'))],
  ['/simulation', 'Simulation', CirclePlay, lazy(()=>import('./Simulation'))],
  ['/explain', 'Explicabilité', ScanSearch, lazy(()=>import('./Explain'))],
  ['/results', 'Résultats', BarChart3, lazy(()=>import('./Results'))],
] as const
const client=new QueryClient({defaultOptions:{queries:{retry:1,staleTime:12000,refetchOnWindowFocus:false}}})

function Workspace(){
  const location=useLocation()
  const [collapsed,collapse]=useState(false)
  const [open,setOpen]=useState(false)
  const h=health(),m=models()
  const live=location.pathname==='/feed'
  const route=routes.find(([p])=>location.pathname===p)
  const available=m.data?.find(i=>i.ready&&i.model==='E7')??m.data?.find(i=>i.ready)
  useEffect(()=>{
    document.title=(route?.[1]??'Laboratoire')+' · RecLab AI'
    setOpen(false)
    const anchor=location.hash==='#suivi'?document.getElementById('suivi'):null
    if(anchor)anchor.scrollIntoView({block:'start'})
    else window.scrollTo(0,0)
  },[location,route])
  useEffect(()=>{
    const close=(e:KeyboardEvent)=>{if(e.key==='Escape')setOpen(false)}
    window.addEventListener('keydown',close)
    return ()=>window.removeEventListener('keydown',close)
  },[])
  return <div className={'workspace'+(collapsed?' mini':'')+(open?' open':'')}>
    <a className="skip" href="#contenu">Aller au contenu</a>
    {open&&<button aria-label="Fermer la navigation" className="veil" onClick={()=>setOpen(false)}/>}
    <aside className="sidebar">
      <div className="brand row"><Link to="/" aria-label="Accueil RecLab AI"><img width="34" height="34" src="/mark.svg" alt=""/><span>RecLab <i>AI</i></span></Link><button className="plain mobile" aria-label="Fermer" onClick={()=>setOpen(false)}><X/></button></div>
      <nav id="nav" aria-label="Navigation principale">
        {routes.map(([path,label,Icon],i)=><div key={path}>
          {(i===0||i===2||i===5)&&<div className="nav-label">{({0:'Espace de travail',2:'Modélisation',5:'Évaluation'} as Record<number,string>)[i]}</div>}
          <NavLink to={path} end title={label} aria-label={label}><Icon size={18}/><span>{label}</span>{path==='/feed'&&<i/>}</NavLink>
        </div>)}
      </nav>
      <div className="side-bottom">
        <span className={'dot '+(h.data?'online':'')}/><div><b>{h.data?'API locale':'API indisponible'}</b><small>{h.data?'Version '+h.data.version:'Vérification…'}</small></div>
      </div>
    </aside>
    <div className="body">
      <header className="topbar row">
        <div className="actions">
          <button className="plain desktop" aria-label={collapsed?'Déplier la navigation':'Replier la navigation'} onClick={()=>collapse(!collapsed)}><PanelLeft/></button>
          <button className="plain mobile" aria-label="Menu" aria-controls="nav" aria-expanded={open} onClick={()=>setOpen(!open)}><Menu/></button>
          <span className="desktop">RecLab AI</span><ChevronRight className="desktop" size={14}/><strong>{route?.[1]}</strong>
        </div>
        <div className="actions">
          {location.pathname==='/'&&available&&<Link className="desktop mono" to={'/architecture?id='+available.id}>Inspecter {available.id}</Link>}
          <span className={'badge mode '+(live?'live':h.data?.mode)}>
            {live?<Video size={14}/>:<FlaskConical size={14}/>}
            {live?(h.data?.mode==='fixture'?'Live · Démo synthétique':'Live · hors étude'):h.data?.mode==='fixture'?'Démo synthétique':h.data?.mode==='real'?'Recherche · KuaiRec':'Recherche'}
          </span>
        </div>
      </header>
      <main id="contenu">
        <Problem error={h.error} retry={()=>h.refetch()}/>
        <Suspense fallback={<Waiting/>}>
          <Routes>{routes.map(([path,,,Component])=><Route key={path} path={path} element={<Component/>}/>)}
            <Route path="*" element={<Navigate to="/" replace/>}/>
          </Routes>
        </Suspense>
      </main>
    </div>
  </div>
}

const root = import.meta.hot?.data.root ?? createRoot(document.getElementById('root')!)
if(import.meta.hot) import.meta.hot.data.root=root
root.render(<QueryClientProvider client={client}><BrowserRouter><Workspace/></BrowserRouter></QueryClientProvider>)
