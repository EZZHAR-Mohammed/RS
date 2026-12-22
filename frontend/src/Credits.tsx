import type {Video} from './api'

export function Credits({clips,label}:{clips:Video[];label:string}) {
  const licensed=clips.filter(c=>c.source_url.startsWith('https://'))
  if(!licensed.length)return null
  return <details className="credits">
    <summary>{label}</summary>
    {licensed.map(c=><div key={c.id} className="mb-3">
      <b>{c.title}</b>
      <small>{c.attribution}</small>
      <div className="actions">
        <a className="textlink" href={c.source_url} target="_blank" rel="noreferrer">Source · {c.author}</a>
        <a className="textlink" href={c.license_url} target="_blank" rel="noreferrer">{c.license_name}</a>
      </div>
    </div>)}
  </details>
}
