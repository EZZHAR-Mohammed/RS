import {createRoot} from 'react-dom/client'
import './styles.css'
import {ReplayPanel} from './Results'
import {DecayLab} from './DecayLab'

const report=JSON.parse(document.getElementById('aggregate')!.textContent!)
createRoot(document.getElementById('root')!).render(<main style={{maxWidth:1260}}>
  <header>
    <div className="eyebrow">RecLab AI · Résultats hors ligne</div>
    <h1>AHSA-CQL et la diversité des vidéos recommandées</h1>
    <p>Mohammed EZZHAR et Oussama EZZAHRI · FSTG, Université Cadi Ayyad, Marrakech</p>
  </header>
  <ReplayPanel report={{...report,export_id:'small-v04'}}/>
  <DecayLab/>
  <p>Cette copie autonome utilise les mesures agrégées vérifiées du test final. La courbe de décroissance illustre une exposition unitaire. Aucune réponse individuelle ni connexion réseau n’est nécessaire.</p>
</main>)
