import {chromium, expect} from '@playwright/test'
import {fileURLToPath} from 'node:url'
import {mkdirSync} from 'node:fs'

const destination=new URL('../../docs/paper/figures/',import.meta.url)
mkdirSync(destination,{recursive:true})
const browser=await chromium.launch({channel:process.platform==='win32'?'msedge':undefined,headless:true})
try{
  const page=await browser.newPage({baseURL:'http://127.0.0.1:5175',viewport:{width:1330,height:920},deviceScaleFactor:1.5,reducedMotion:'reduce'})
  page.setDefaultTimeout(30000)
  const read=async path=>{
    const response=await page.request.get(path)
    if(!response.ok())throw Error('RecLab API unavailable')
    return response.json()
  }
  const capture=async (locator,name)=>{
    await locator.waitFor()
    await page.evaluate(()=>document.fonts.ready)
    await locator.screenshot({path:fileURLToPath(new URL(name+'.png',destination)),animations:'disabled'})
  }
  const health=await read('/health')
  if(health.mode!=='real'||health.replay||!health.final_report)throw Error('Use the final summary server on port 5175')
  const report=(await read('/api/v1/evaluation/replay')).find(r=>r.export_id==='small-v04')
  if(report?.protocol_hash!=='7253ab471dd4c20f59699dbcb1b52494ab4c01cce2518031b836138cc3f396c1')throw Error('Missing approved aggregate')
  const rec=(await read('/api/v1/recommendations')).find(r=>r.model==='colab-full-E7-73'&&r.step===1)
  if(!rec)throw Error('First open a contextual E7 session at seed 73 with at least one decision')
  const decision=await read('/api/v1/recommendations/'+rec.id+'/explanation')
  if(decision.source!=='predicted'||!decision.exposure.length)throw Error('A contextual decision with exposure levels is required')
  await page.goto('/explain?id='+rec.id)
  const decay=page.locator('section.decision-lab:has(.decay-plot)')
  await decay.getByRole('button',{name:'60 s',exact:true}).click()
  await expect(decay.locator('.decay-value')).toContainText('36,79')
  await capture(decay,'exposure')
  await page.goto('/results')
  const summary=page.locator('.final-summary')
  await expect(summary.locator('.effect-axis')).toHaveCount(2)
  await capture(summary,'comparison')
  console.log('Captured two RecLab panels. No profile or session included.')
}finally{await browser.close()}
