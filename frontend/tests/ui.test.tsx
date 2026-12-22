import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, describe, it, expect, vi } from 'vitest'
import { fmt } from '../src/api'
import { WatchClock } from '../src/watch'
import { Problem, Waiting, Empty } from '../src/ui'
import { Pilot } from '../src/Results'
import { Setup } from '../src/Simulation'
import type { Aggregate, Model } from '../src/api'

afterEach(cleanup)
it('restreint le replay aux profils, à la graine et aux modèles du gel',async()=>{
  const client=new QueryClient({defaultOptions:{queries:{retry:false}}})
  const options:Model[]=['E2-42','E7-42','E2-73','E7-73','pilot','popularity'].map(id=>({
    id,model:id.split('-')[0],ready:true,mode:'real',status:'trained',seed:null,parameters:null,seconds:null,
  }))
  const contract={paired:{42:{E2:'E2-42',E7:'E7-42'},73:{E2:'E2-73',E7:'E7-73'}},horizon:20}
  const body=vi.fn()
  const mock=vi.spyOn(globalThis,'fetch').mockImplementation(async (url,init)=>{
    if(init?.method==='POST'){
      body(JSON.parse(String(init.body)))
      return Response.json({id:'test'})
    }
    const frozen=String(url).includes('frozen=true')
    return Response.json({items:[{user_id:frozen?8:1,n:20,replay_n:25}],next_cursor:null})
  })
  try{
    render(<QueryClientProvider client={client}><Setup options={options} replay contract={contract} onStart={vi.fn()}/></QueryClientProvider>)
    await screen.findByText('#8 · 25 paires')
    expect((screen.getByLabelText('Horizon') as HTMLInputElement).readOnly).toBe(true)
    expect(screen.queryByText('pilot')).toBeNull()
    fireEvent.change(screen.getByLabelText('Graine'),{target:{value:'73'}})
    fireEvent.click(await screen.findByText('greedy:E2-73'))
    expect(screen.queryByText('E7-42')).toBeNull()
    fireEvent.click(screen.getByText('Créer la simulation'))
    await waitFor(()=>expect(body).toHaveBeenCalledWith({user_id:8,models:['E2-73','E7-73','greedy:E2-73'],mode:'replay',horizon:20,seed:73}))
    fireEvent.change(screen.getByLabelText('Environnement'),{target:{value:'contextual'}})
    await screen.findByText('#1')
    expect((screen.getByLabelText('Horizon') as HTMLInputElement).readOnly).toBe(false)
  }finally{mock.mockRestore();client.clear()}
})

it('privilégie le rapport complet, garde le choix manuel et adapte la métrique à E0',()=>{
  const report=(id:string,metric:string):Aggregate=>({
    export_id:id,mode:'real',protocol_hash:'test',split:'val',reference:'E2',users:1,
    train_n:4,val_n:1,candidates:2,seeds:[42,73,101],bootstrap:1000,
    metrics:[{model:'E2',metric,value:0,lower_ci:0,upper_ci:0,seed_std:0}],
  })
  const reports=[report('pilot-e0','NDCG@10'),report('pilot-main','MAE')]
  const view=render(<Pilot reports={reports}/>)
  const selection=screen.getByLabelText('Comparaison') as HTMLSelectElement
  expect(selection.value).toBe('pilot-main')
  const full=[...reports,report('full-main','MAE')]
  view.rerender(<Pilot reports={full}/>)
  expect(selection.value).toBe('full-main')
  fireEvent.change(selection,{target:{value:'pilot-e0'}})
  view.rerender(<Pilot reports={[...full].reverse()}/>)
  expect(selection.value).toBe('pilot-e0')
  expect((screen.getByLabelText('Indicateur') as HTMLSelectElement).value).toBe('NDCG@10')
})
describe('instrumentation et provenance',()=>{
  it('ignore les pauses, les doublons et le temps invisible',()=>{
    const c=new WatchClock()
    c.change(true,200)
    c.change(true,300)
    c.change(false,600)
    c.change(false,750)
    expect(c.read(1000)).toBe(400)
    c.change(true,1300)
    expect(c.read(1500)).toBe(600)
  })
  it('distingue zéro, valeur absente et mesure invalide',()=>{
    expect(fmt(0)).toBe('0')
    expect(fmt(null)).toBe('—')
    expect(fmt(NaN)).toBe('—')
  })
  it('annonce les états et permet un nouvel essai',()=>{
    const retry=vi.fn()
    render(<><Waiting/><Empty>Aucun score</Empty><Problem error={new Error('Service indisponible')} retry={retry}/></>)
    expect(screen.getByRole('status').textContent).toContain('Chargement')
    expect(screen.getByText('Aucun score')).toBeDefined()
    expect(screen.getByRole('alert').textContent).toContain('indisponible')
    fireEvent.click(screen.getByRole('button',{name:'Réessayer'}))
    expect(retry).toHaveBeenCalledOnce()
  })
})
