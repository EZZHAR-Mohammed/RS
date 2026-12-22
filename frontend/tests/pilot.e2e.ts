import {test, expect} from '@playwright/test'
import type {Aggregate, Session, Video} from '../src/api'

test('Décodage des 14 films, pistes audio, vignettes et requêtes Range',async({page,request})=>{
  const clips:Video[]=await (await request.get('/api/v1/videos')).json()
  expect(clips).toHaveLength(14)
  const errors:string[]=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
  await page.goto('/feed')
  await expect(page.getByRole('checkbox')).toBeVisible()
  await page.evaluate(async videos=>{
    const grid=document.createElement('div')
    grid.id='review'
    grid.style.cssText='position:relative;z-index:10;background:#090f1d;display:grid;grid-template-columns:repeat(7,144px);gap:5px;width:max-content'
    document.body.append(grid)
    for(const clip of videos){
      const frame=new Image(144,256)
      frame.src=clip.thumbnail_url
      frame.alt=clip.title
      grid.append(frame)
      await frame.decode()
    }
  },clips)
  await page.locator('#review').screenshot({path:'../artifacts/qa/real/live-posters.png'})
  await page.locator('#review').evaluate(el=>el.remove())
  for(const c of clips){
    const response=await request.get(c.media_url,{headers:{Range:'bytes=24-55'}})
    expect(response.status()).toBe(206)
    expect((await response.body()).length).toBe(32)
    const meta=await page.evaluate(async clip=>{
      const poster=new Image()
      poster.src=clip.thumbnail_url
      await poster.decode()
      const v=document.createElement('video')
      v.src=clip.media_url
      v.muted=true
      document.body.append(v)
      try{
        await v.play()
        await new Promise<void>((resolve,reject)=>{
          const timeout=setTimeout(()=>reject(new Error(clip.id+' sans lecture')),8000)
          v.ontimeupdate=()=>{if(v.currentTime>.15){clearTimeout(timeout);resolve()}}
        })
        return {width:v.videoWidth,height:v.videoHeight,ms:v.duration*1000,
          audio:(v as HTMLVideoElement&{webkitAudioDecodedByteCount:number}).webkitAudioDecodedByteCount>0,
          poster:poster.naturalWidth}
      }finally{v.pause();v.removeAttribute('src');v.load();v.remove()}
    },c)
    expect(meta,c.id).toMatchObject({width:540,height:960,poster:540,audio:c.has_audio})
    expect(Math.abs(meta.ms-c.duration_ms),c.id).toBeLessThan(120)
  }
  expect(errors).toEqual([])
})

test('Live E7 · état causal, relecture, perte de réponse, reprise, fin et suppression',async({page,request})=>{
  const errors:string[]=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
  const shot=async(name:string)=>{
    expect(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth)).toBeLessThanOrEqual(1)
    await page.screenshot({path:'../artifacts/qa/real/'+name+'.png',fullPage:true})
  }
  await page.goto('/feed')
  const select=page.getByLabel('Modèle de recommandation')
  await expect(select).toHaveValue('pilot-E7-42')
  await page.getByRole('button',{name:'Animaux',exact:true}).click()
  await page.getByRole('checkbox').check()
  await shot('live-start')
  const starting=page.waitForResponse(r=>r.url().endsWith('/feed/session'))
  await page.getByRole('button',{name:'Démarrer la session'}).click()
  const start:Session=await (await starting).json()
  const base='/api/v1/feed/'+start.id
  const headers={'X-Session-Key':start.key!}
  const read=async():Promise<Session>=>(await request.get(base+'/state',{headers})).json()
  try{
    expect(start.recommendation!.provenance).toBe('pilot-E7-42')
    expect(start.recommendation!.scores.estimated_saturation).toBe(0)
    await expect(page.getByTestId('q-value')).not.toHaveText('—')
    await expect(page.getByTestId('watch')).not.toHaveText('0 s actives')
    await expect(page.getByLabel('Volume',{exact:true})).toHaveCount(0)
    await page.locator('.reel').press('Space')
    await expect(page.getByRole('button',{name:'Lecture',exact:true})).toBeVisible()
    const watch=page.getByTestId('watch'), paused=await watch.innerText()
    await page.getByLabel('Position de lecture').press('End')
    await expect.poll(()=>page.locator('video').evaluate((v:HTMLVideoElement)=>v.currentTime)).toBeGreaterThan(4)
    await page.waitForTimeout(350)
    expect(await watch.innerText()).toBe(paused)
    const video=page.locator('video')
    await video.evaluate(async(v:HTMLVideoElement)=>{v.currentTime=v.duration-.3;await v.play()})
    await expect.poll(()=>video.evaluate((v:HTMLVideoElement)=>v.ended)).toBe(true)
    await page.getByRole('button',{name:'Lecture',exact:true}).click()
    await expect(page.getByRole('button',{name:'Pause',exact:true})).toBeVisible()
    await page.getByRole('button',{name:'J’aime',exact:true}).click()
    await page.getByRole('button',{name:'Sauvegarder'}).click()
    await page.getByText('Crédits et licence du clip').click()
    await expect(page.getByRole('link',{name:/Source ·/})).toHaveAttribute('href',start.recommendation!.item.source_url)
    await page.getByRole('button',{name:'Masquer l’inspecteur'}).click()
    await expect(page.getByText('AI Inspector')).toHaveCount(0)
    await page.getByRole('button',{name:'Afficher l’inspecteur'}).click()
    // The server commits. Only the acknowledgment is lost. The retry must reuse the same UUID.
    let event=''
    await page.route('**/feedback',async route=>{
      event=route.request().postDataJSON().event_id
      const res=await route.fetch()
      expect(res.ok()).toBe(true)
      await route.fulfill({status:200,contentType:'application/json',body:'{'})
    },{times:1})
    await page.locator('.reel').press('ArrowDown')
    const retry=page.getByRole('button',{name:'Réessayer'})
    await expect(retry).toBeVisible()
    const committed=await read()
    expect(committed.history).toHaveLength(1)
    const retried=page.waitForRequest(r=>r.url().endsWith('/feedback'))
    await retry.click()
    expect((await retried).postDataJSON().event_id).toBe(event)
    await expect(page.getByText('Étape 2',{exact:true})).toBeVisible()
    expect(await read()).toEqual(committed)
    expect(committed.history[0].feedback).toMatchObject({like:true,save:true,ended:true,replays:1})
    expect(committed.recommendation!.scores.estimated_saturation!).toBeGreaterThan(0)
    await page.getByText(/Exposition avant lecture/).click()
    await page.getByText('Mémoire et fusion').click()
    await page.getByText(/Autres candidats/).click()
    await page.evaluate(()=>window.scrollTo(0,0))
    await shot('live-inspector')
    await page.reload()
    await expect(page.getByText('Étape 2',{exact:true})).toBeVisible()
    await page.setViewportSize({width:390,height:844})
    await shot('live-mobile')
    await page.getByRole('button',{name:'Masquer Animaux',exact:true}).click()
    await expect(page.getByText('Étape 3',{exact:true})).toBeVisible()
    expect((await read()).recommendation!.item.category_paths[0][0]).not.toBe('Animaux')
    await page.getByRole('button',{name:'Pas intéressé'}).click()
    await expect(page.getByText('Étape 4',{exact:true})).toBeVisible()
    await page.getByRole('button',{name:'Terminer',exact:true}).click()
    await expect(page.getByText('Session terminée')).toBeVisible()
    const final=await read()
    expect(final.status).toBe('ended')
    expect(final.history).toHaveLength(4)
    expect(final.history[2].feedback.dislike).toBe(true)
    page.once('dialog',dialog=>dialog.accept())
    await page.getByRole('button',{name:'Effacer et choisir de nouveaux thèmes'}).click()
    await expect(page.getByRole('checkbox')).not.toBeChecked()
    expect((await request.get(base+'/state',{headers})).status()).toBe(404)
    expect(errors).toEqual([])
  }finally{
    if((await request.get(base+'/state',{headers})).ok())await request.delete(base,{headers})
  }
})

test('Baseline explicite, volume, défilement et double événement',async({page,request})=>{
  await page.goto('/feed')
  await page.getByLabel('Modèle de recommandation').selectOption('baseline-thématique-v1')
  await page.getByRole('button',{name:'Nature',exact:true}).click()
  await page.getByRole('checkbox').check()
  const starting=page.waitForResponse(r=>r.url().endsWith('/feed/session'))
  await page.getByRole('button',{name:'Démarrer la session'}).click()
  const s:Session=await (await starting).json()
  const root='/api/v1/feed/'+s.id,headers={'X-Session-Key':s.key!}
  try{
    await expect(page.getByTestId('q-value')).toHaveText('—')
    await page.getByRole('button',{name:'Activer le son'}).click()
    await page.getByLabel('Volume',{exact:true}).press('ArrowLeft')
    expect(await page.locator('video').evaluate((v:HTMLVideoElement)=>[v.muted,v.volume])).toEqual([false,.95])
    await page.getByRole('button',{name:'Couper le son'}).click()
    await page.locator('.reel').evaluate(el=>{el.scrollTop=el.scrollHeight;el.dispatchEvent(new Event('scroll'));el.dispatchEvent(new Event('scroll'))})
    await expect(page.getByText('Étape 2',{exact:true})).toBeVisible()
    expect((await (await request.get(root+'/state',{headers})).json()).history).toHaveLength(1)
  }finally{await request.delete(root,{headers})}
})

test.describe('Live sur écran tactile',()=>{
  test.use({hasTouch:true,isMobile:true,viewport:{width:390,height:844}})
  test('Un balayage vertical avance exactement une fois',async({page,request})=>{
    await page.goto('/feed')
    await page.getByRole('checkbox').check()
    const response=page.waitForResponse(r=>r.url().endsWith('/feed/session'))
    await page.getByRole('button',{name:'Démarrer la session'}).tap()
    const s:Session=await (await response).json()
    const base='/api/v1/feed/'+s.id,headers={'X-Session-Key':s.key!}
    try{
      const reel=page.locator('.reel')
      await reel.scrollIntoViewIfNeeded()
      await expect(page.getByTestId('watch')).not.toHaveText('0 s actives')
      const b=(await reel.boundingBox())!
      const cdp=await page.context().newCDPSession(page)
      const point=(t:number)=>[{x:b.x+b.width*.38,y:b.y+b.height*t}]
      await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:point(.8)})
      for(let i=1;i<=12;i++)await cdp.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:point(.8-i*.055)})
      await cdp.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]})
      await expect(page.getByText('Étape 2',{exact:true})).toBeVisible()
      await expect(page.locator('video')).toHaveCount(1)
      await page.waitForTimeout(500)
      const stored=await (await request.get(base+'/state',{headers})).json()
      expect(stored.history).toHaveLength(1)
      expect(stored.history[0].watch_ms).toBeGreaterThan(0)
      expect(stored.recommendation.item.id).not.toBe(s.recommendation!.item.id)
      expect(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth)).toBeLessThanOrEqual(1)
      await page.screenshot({path:'../artifacts/qa/real/live-touch.png'})
    }finally{await request.delete(base,{headers})}
  })
})

test('KuaiRec · validation Big, export et simulation sans replay',async({page,request})=>{
  const errors:string[]=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
  const health=await (await request.get('/health')).json()
  expect(health.mode).toBe('real')
  expect(health.replay).toBe(false)
  const reports:Aggregate[]=await (await request.get('/api/v1/evaluation/aggregates')).json()
  const main=reports.find(r=>r.export_id==='pilot-main')!
  expect(main.seeds).toEqual([42,73,101])
  expect(main.split).toBe('val')
  const ndcg=main.metrics.find(m=>m.model==='E7'&&m.metric==='NDCG@10')!
  await page.goto('/results')
  await expect(page.getByText('Contrôle du simulateur').first()).toBeVisible()
  const comparison=page.getByRole('combobox',{name:'Comparaison',exact:true})
  const full=reports.find(r=>r.export_id==='full-main')
  await expect(comparison).toHaveValue(full?.export_id??main.export_id)
  if(full)await comparison.selectOption(main.export_id)
  await expect(page.getByText('Pilote · validation Big')).toBeVisible()
  await page.getByRole('combobox',{name:'Indicateur',exact:true}).selectOption('NDCG@10')
  const row=page.locator('tbody tr').filter({hasText:'AHSA-CQL'}).first()
  await expect(row).toContainText(ndcg.value!.toLocaleString('fr-FR',{maximumFractionDigits:5}))
  await page.screenshot({path:'../artifacts/qa/real/results.png'})
  const save=page.waitForEvent('download')
  await page.getByText('Synthèse JSON').click()
  expect((await save).suggestedFilename()).toBe(main.export_id+'.json')
  await comparison.selectOption('pilot-ablations')
  await expect(page.getByText('τ indépendant',{exact:true})).toBeVisible()
  await comparison.selectOption('pilot-e0')
  const controls=reports.find(r=>r.export_id==='pilot-e0')!
  for(const name of ['GRU4Rec','SASRec']){
    const score=controls.metrics.find(m=>m.model===name&&m.metric==='NDCG@10')!
    const control=page.locator('tbody tr').filter({hasText:name})
    await expect(control).toContainText(score.value!.toLocaleString('fr-FR',{maximumFractionDigits:5}))
  }
  const download=page.waitForEvent('download')
  await page.getByText('Synthèse JSON').click()
  const file=await download
  expect(file.suggestedFilename()).toBe('pilot-e0.json')
  const {readFile}=await import('node:fs/promises')
  expect(JSON.parse(await readFile(await file.path(),'utf8'))).toEqual(controls)
  await page.screenshot({path:'../artifacts/qa/real/results-e0.png'})
  await comparison.selectOption('pilot-main')
  await page.setViewportSize({width:390,height:844})
  expect(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth)).toBeLessThanOrEqual(1)
  await page.screenshot({path:'../artifacts/qa/real/mobile.png'})
  await page.setViewportSize({width:1440,height:960})
  await page.goto('/architecture?id=pilot-E7-42')
  await expect(page.getByText('Passage mesuré sur la validation')).toBeVisible()
  await page.getByRole('button',{name:'Exposition AHSA',exact:true}).click()
  await expect(page.getByText('exposure · 1 × 128 × 3',{exact:true})).toBeVisible()
  await page.screenshot({path:'../artifacts/qa/real/architecture.png',fullPage:true})
  await page.goto('/training')
  await expect(page.getByText('KuaiRec · entraînement complet')).toBeVisible()
  await page.screenshot({path:'../artifacts/qa/real/campaign.png'})
  await page.goto('/simulation')
  await expect(page.getByLabel('Environnement')).toHaveValue('contextual')
  await expect(page.locator('option[value=replay]')).toHaveCount(0)
  await page.getByLabel('Horizon').fill('2')
  await page.getByRole('button',{name:'Créer la simulation'}).click()
  await page.getByRole('button',{name:'Étape suivante'}).click()
  await expect(page.getByText('Décision · 1 / 2')).toBeVisible({timeout:60000})
  await page.getByRole('button',{name:'Étape suivante'}).click()
  await expect(page.getByText('Terminé · 2 / 2')).toBeVisible()
  await expect(page.getByText('Cumul du ratio normalisé prédit')).toBeVisible()
  await expect(page.locator('.chart svg')).toHaveCount(1)
  const sid=new URL(page.url()).searchParams.get('id')
  const state=await (await request.get('/api/v1/simulations/'+sid)).json()
  expect(Object.keys(state.policies)).toHaveLength(2)
  for(const rows of Object.values(state.policies) as {source:string;watch_ratio:number|null;normalized:number;judge_run:string}[][]){
    expect(rows).toHaveLength(2)
    for(const r of rows){
      expect(r.source).toBe('predicted')
      expect(r.watch_ratio).toBeNull()
      expect(r.normalized).toBeGreaterThanOrEqual(0)
      expect(r.normalized).toBeLessThanOrEqual(1)
      expect(r.judge_run).toBeTruthy()
    }
  }
  await page.screenshot({path:'../artifacts/qa/real/simulation.png',fullPage:true})
  expect(errors).toEqual([])
})
