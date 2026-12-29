// Bundle the actual RecLab result and decay components as a single locally usable HTML file.
import {build} from 'vite'
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'

const root=fileURLToPath(new URL('../',import.meta.url))
const data=readFileSync(resolve(root,'../docs/paper/small_summary.json'))
if(createHash('sha256').update(data).digest('hex')!=='bcb07357ec5e90a21ec4a8b48d88e7c15087979de3bcbf8130d13a64fc010296'){
  throw Error('The aggregate does not match the audited Small results.')
}
const out=resolve(root,'../artifacts/submission/standalone')
const result=await build({
  root,configFile:resolve(root,'vite.config.ts'),publicDir:false,
  build:{write:false,cssCodeSplit:false,rollupOptions:{
    input:resolve(root,'src/standalone.tsx'),
    output:{format:'iife',inlineDynamicImports:true},
  }},
})
const outputs=result.output
const scripts=outputs.filter(o=>o.type==='chunk')
const styles=outputs.filter(o=>o.type==='asset'&&o.fileName.endsWith('.css'))
if(scripts.length!==1||styles.length!==1||outputs.length!==2)throw Error('Unexpected bundle contents')
const file=`<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'none'">
<title>RecLab AI · Résultats de KuaiRec Small</title>
<style>${styles[0].source}</style></head>
<body><div id="root"></div><noscript>Pour une consultation sans JavaScript, ouvrir docs/paper/article.pdf.</noscript>
<script type="application/json" id="aggregate">${JSON.stringify(JSON.parse(data)).replaceAll('<','\\u003c')}</script>
<script>${scripts[0].code.replace(/<\/script/gi,'<\\/script')}</script></body></html>`
const licenses=new Map()
for(const name of Object.keys(scripts[0].modules)){
  if(!name.includes('node_modules/')||!scripts[0].modules[name].renderedLength)continue
  const relative=name.split('node_modules/').pop()
  const pkg=relative.split('/').slice(0,relative.startsWith('@')?2:1).join('/')
  if(licenses.has(pkg))continue
  const dir=resolve(root,'node_modules',pkg)
  for(const filename of ['LICENSE','LICENSE.md','LICENSE.txt','LICENSE.MIT','LICENSE-MIT','LICENSE.rst','LICENSE-APACHE']){
    try{licenses.set(pkg,readFileSync(resolve(dir,filename),'utf8'));break}catch{}
  }
  if(!licenses.has(pkg))throw Error('Missing license for '+pkg)
}
mkdirSync(out,{recursive:true})
writeFileSync(resolve(out,'Resultats.html'),file)
writeFileSync(resolve(out,'LICENCES-Interface.txt'),[...licenses].map(([k,v])=>k+'\n'+v).join('\n\n'))
console.log('Offline report',file.length,'characters, packages',Array.from(licenses.keys()))
