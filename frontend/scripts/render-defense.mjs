// Rebuild the two French review PDFs from local text. Requires the frontend's Playwright installation.
import {chromium} from '@playwright/test'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
const docs=new URL('../../docs/', import.meta.url)
const input=name=>readFileSync(new URL(name,docs),'utf8').replaceAll('\r','')
const output=name=>fileURLToPath(new URL(name,docs))
const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const inline=s=>escape(s).replace(/\*\*(.*?)\*\*/g,'<strong>$1</strong>').replace(/\[(.*?)\]\(.*?\)/g,'$1')
const headings=['## 2.','## 4.','## 5.','### 6.2.','### 6.4.','## 8.']
const pages=['']
const add=s=>{pages[pages.length-1]+=s}
for(const block of input('memoire.md').trim().split(/\n\s*\n/)){
  if(headings.some(h=>block.startsWith(h)))pages.push('')
  const title=block.match(/^(#{1,3}) (.+)$/)
  if(title)add('<h'+title[1].length+'>'+inline(title[2])+'</h'+title[1].length+'>')
  else if(block.startsWith('|')){
    add('<table>')
    for(const [index,line] of block.split('\n').entries()){
      if(index===1)continue
      const cell=index?'td':'th'
      add('<tr>'+line.split('|').slice(1,-1).map(s=>'<'+cell+'>'+inline(s.trim())+'</'+cell+'>').join('')+'</tr>')
    }
    add('</table>')
  }else if(!block.startsWith('[Article scientifique en anglais]'))add('<p>'+inline(block)+'</p>')
}
pages.push('<h2>Références bibliographiques</h2><p>Les notices complètes figurent dans le fichier <b>paper/references.bib</b> et dans l’article scientifique.</p>')
const cited=new Set([...input('paper/article.tex').matchAll(/\\cite\{([^}]+)\}/g)].flatMap(m=>m[1].split(',')))
for(const entry of input('paper/references.bib').split(/^@/m).filter(Boolean)){
  if(!cited.has(entry.split('{')[1].split(',')[0]))continue
  const field=k=>(entry.match(new RegExp('(?:^|[ ,])'+k+'=\\{(.*?)\\}(?=,|\\})','ms'))?.[1]??'').replaceAll('{','').replaceAll('}','')
  const authors=field('author').split(' and ')
  const author=authors.length>2?authors[0]+' et al.':authors.join(' et ').replaceAll('Gr\\"unew\\"alder','Grünewälder')
  const source=field('journal')||field('booktitle')||field('howpublished')
  if(!author||!field('title')||!field('year'))throw Error('Incomplete bibliography entry')
  add('<p class="bib"><b>'+escape(author)+' ('+field('year')+').</b> '+escape(field('title').replaceAll('---',' — '))+'. <i>'+escape(source)+'</i>.</p>')
}
const html=`<!doctype html><html lang="fr"><meta charset="utf-8"><title>RecLab AI · Synthèse du mémoire · EZZHAR et EZZAHRI</title>
<style>
@page{size:A4;margin:0} *{box-sizing:border-box} body{margin:0;color:#15213c;font:11.5pt/1.51 "Segoe UI",Arial,sans-serif}
section{position:relative;width:210mm;height:296mm;break-after:page;padding:18mm 20mm 16mm}
section:last-child{break-after:auto} header,footer{font-size:9pt;letter-spacing:.085em;font-weight:650;text-transform:uppercase;display:flex;justify-content:space-between}
header{padding-bottom:3mm;margin-bottom:8mm;color:#006e60;border-bottom:2px solid #159685}
footer{position:absolute;bottom:12mm;left:20mm;right:20mm;border-top:1px solid #c1cadc;padding-top:3mm;color:#596680}
h1,h2,h3{line-height:1.19;letter-spacing:-.027em;margin:1.15em 0 .55em} h1{font-size:2.13em}h2{font-size:1.56em;color:#302f73}
h3{font-size:1.26em;color:#07594e}main>:first-child{margin-top:0}p{margin:.6em 0 .85em} .bib{font-size:.96em}
table{border-collapse:collapse;width:100%;font-size:.91em;margin:1.25em 0}
th,td{padding:.55em;text-align:left;border-bottom:1px solid #bdc7d9;vertical-align:top}th{background:#132549;color:white}tr:nth-child(odd){background:#f1f5f9}td:first-child{font-weight:600}
</style>`+pages.map((s,i)=>`<section><header><span>RecLab AI &nbsp; / &nbsp; Master 2 IA</span><span>AHSA-CQL</span></header><main>${s}</main><footer><span>Synthèse scientifique &nbsp; · &nbsp; 29 décembre 2026</span><span>${i+1} / ${pages.length}</span></footer></section>`).join('')+'</html>'
const browser=await chromium.launch({channel:process.platform==='win32'?'msedge':undefined,headless:true})
try{
  const page=await browser.newPage({viewport:{width:1280,height:720}})
  await page.setContent(html)
  if(await page.locator('.bib').count()!==cited.size)throw Error('Check references against the article')
  const sizes=await page.locator('section').evaluateAll(sections=>sections.map(s=>{
    const m=s.querySelector('main')
    const room=()=>s.querySelector('footer').getBoundingClientRect().top-m.getBoundingClientRect().bottom
    let size=12.2
    do{m.style.fontSize=size+'pt';size-=.1}while(room()<20 && size>=9.4)
    if(room()<20||m.scrollWidth>m.clientWidth+1)throw Error('Check page '+s.querySelector('footer').innerText)
    return Math.round(room())
  }))
  console.log('Memoire, remaining pixels above footer',sizes)
  await page.pdf({path:output('memoire.pdf'),preferCSSPageSize:true,printBackground:true})
  await page.goto(new URL('soutenance.html',docs).href)
  const total=await page.locator('section').count()
  for(let i=0;i<total;i++){
    const gap=await page.locator('section.current').evaluate(s=>{
      const f=s.querySelector('footer')
      return f.getBoundingClientRect().top-f.previousElementSibling.getBoundingClientRect().bottom
    })
    if(gap<1)throw Error('Check slide '+(i+1))
    await page.keyboard.press('ArrowRight')
  }
  await page.pdf({path:output('soutenance.pdf'),preferCSSPageSize:true,printBackground:true})
  console.log('Slides',total)
}finally{await browser.close()}
