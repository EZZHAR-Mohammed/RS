import { test, expect } from '@playwright/test'
import { readFileSync } from 'node:fs'

test('rapport agrégé de Small sans activer les sessions de replay',async ({page,request},info)=>{
  const errors:string[]=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
  const health=await (await request.get('/health')).json()
  expect(health).toMatchObject({mode:'real',replay:false,final_report:true,worker:true})
  const results=await (await request.get('/api/v1/evaluation/replay')).json()
  expect(results).toHaveLength(1)
  const report=results[0]
  expect(report).toMatchObject({export_id:'small-v04',users:1379,horizon:20,seed_order:[42,73,101],
    primary:{contrast:'E7-E2',interval_level:.975}})
  expect(JSON.stringify(report)).not.toMatch(/"(user_id|video_id|recommendation_id|session_id|traces)":/)
  const rows=await (await request.get('/api/v1/evaluation/compare')).json()
  expect(rows.some((r:{split:string})=>r.split==='small_eval')).toBe(false)
  await page.goto('/')
  await expect(page.locator('.study-banner')).toContainText('Évaluation finale')
  await page.screenshot({path:info.outputPath('overview.png')})
  await page.locator('.study-banner').click()
  const summary=page.locator('.final-summary')
  await expect(summary.locator('.effect-axis')).toHaveCount(2)
  await expect(summary.locator('.effect-interval')).toHaveCount(2)
  for (const width of [1440,390]){
    await page.setViewportSize({width,height:width===390?844:960})
    await summary.evaluate(el=>el.scrollIntoView({block:'center'}))
    await page.waitForTimeout(400)
    expect(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth)).toBeLessThanOrEqual(0)
    await summary.screenshot({path:info.outputPath('summary-'+width+'.png')})
  }
  await summary.locator('summary').click()
  await summary.getByRole('button',{name:'Diversité ILD'}).click()
  await expect(summary.locator('.seeds-strip b')).toHaveCount(3)
  await expect(summary).toContainText(report.protocol_hash)
  await expect(page.locator('.policy-glance > div')).toHaveCount(4)
  await page.getByRole('button',{name:'Greedy · détailler Diversité ILD',exact:true}).click()
  await expect(page.getByLabel('Mesure du replay')).toHaveValue('ILD')
  await page.getByLabel('Mesure du replay').selectOption('repeat_level_1')
  await expect(page.getByLabel('Mesure du replay')).toHaveValue('repeat_level_1')
  const downloading=page.waitForEvent('download')
  await summary.getByRole('button',{name:'Exporter la synthèse'}).click()
  const path=await (await downloading).path()
  expect(JSON.parse(readFileSync(path,'utf8'))).toEqual(report)
  await page.goto('/simulation')
  await expect(page.getByLabel('Environnement')).toHaveValue('contextual')
  await expect(page.getByLabel('Environnement').locator('option')).toHaveCount(1)
  expect(errors).toEqual([])
})
