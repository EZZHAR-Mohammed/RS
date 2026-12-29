import { render, screen, fireEvent, cleanup } from '@testing-library/react'
import { afterEach, it, expect } from 'vitest'
import { sessionStats } from '../src/Comparison'
import { DecayLab, residual } from '../src/DecayLab'
import { FinalSummary } from '../src/FinalReport'
import { fmt } from '../src/api'

afterEach(cleanup)

it('calcule la distance entre ensembles, sans relier deux thèmes à travers un inconnu',()=>{
  const rows=[[['a'],['b'],['b']], [['b'],['c']], [], [['d']]].map(category_paths=>({
    category_paths, normalized:.5,watch_ratio:2,
  }))
  const s=sessionStats(rows,false)
  expect(s.mean).toBe(2)
  expect(s.pairs).toBe(3)
  expect(s.ild).toBeCloseTo(8/9)
  expect(s.repeats).toEqual([null,true,null,null])
  expect(s.adjacent).toBe(1)
  expect(sessionStats(rows,true).mean).toBe(.5)
  expect(sessionStats([{...rows[0],watch_ratio:null}],false)).toMatchObject({
    repeat:null,ild:null,mean:null,
  })
})

it('illustre la décroissance et réinitialise les paramètres locaux',()=>{
  expect(residual(15,15)).toBeCloseTo(1/Math.E)
  render(<DecayLab/>)
  const delay=screen.getByLabelText('Délai en secondes') as HTMLInputElement
  fireEvent.change(delay,{target:{value:0}})
  fireEvent.click(screen.getByRole('button',{name:'600 s'}))
  expect(screen.getByRole('img').getAttribute('aria-label')).toContain('100')
  fireEvent.click(screen.getByRole('button',{name:/Revenir/}))
  expect(delay.value).toBe('60')
  expect((screen.getByLabelText('Constante tau en secondes') as HTMLInputElement).value).toBe('60')
})

it('sépare verdict ajusté, effet par graine et support manquant',()=>{
  const missing={n:0,lower_ci:null,upper_ci:null,e2:null,e7:null,relative_pct:null,value:null,direction:'insufficient' as const}
  render(<FinalSummary report={{
    export_id:'fixture',users:3,horizon:20,catalogue:35,seed_order:[42,73,101],
    metrics:[{model:'E7',metric:'delta_watch_raw',by_seed:[.1,.2,.3]}],
    primary:{reading:'insufficient',interval_level:.975,family_alpha:.05,bootstrap_seed:2026,
      contrast:'E7 - E2',effects:{watch_raw:{...missing,n:3,value:.2,lower_ci:.1,upper_ci:.3,direction:'higher'},ILD:missing}}
  }}/>)
  expect(screen.getByText(/Effectifs insuffisants/)).toBeTruthy()
  expect(screen.getAllByRole('img').length).toBe(1)
  expect(screen.getAllByText(/IC ajusté/)[0].textContent).toContain(fmt(97.5,2))
  fireEvent.click(screen.getByText(/Vérifier les trois/))
  expect(screen.getByText('+'+fmt(.1,6))).toBeTruthy()
  fireEvent.click(screen.getByRole('button',{name:'Diversité ILD'}))
  expect(screen.queryByText('+'+fmt(.1,6))).toBeNull()
})
