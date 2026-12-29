import {defineConfig} from '@playwright/test'
const pilot=process.env.RECLAB_E2E==='pilot'
const final=process.env.RECLAB_E2E==='final'
const port=process.env.RECLAB_TEST_PORT
if(port && (!/^\d{1,5}$/.test(port)||Number(port)<1||Number(port)>65535))throw Error('Port de test invalide')
const baseURL='http://127.0.0.1:'+(port??(final?'5175':pilot?'5174':'5173'))
export default defineConfig({
  testDir:'tests',
  testMatch:final?'final.e2e.ts':pilot?'pilot.e2e.ts':'paths.e2e.ts',
  outputDir:final?'test-results/final':pilot?'test-results/real':'test-results/fixture',
  workers:1,
  timeout:120000,
  expect:{timeout:18000},
  use:{
    baseURL,
    channel:process.platform==='win32'?'msedge':undefined,
    viewport:{width:1440,height:960},
    reducedMotion:'reduce',
    screenshot:'only-on-failure',
    headless:true,
  },
  reporter:'line',
  webServer:(port||final)?undefined:{command:pilot?'npm run dev -- --port 5174':'npm run dev',url:baseURL,
    env:pilot?{API_PROXY:'http://127.0.0.1:8002'}:{},reuseExistingServer:true,timeout:80000}
})
