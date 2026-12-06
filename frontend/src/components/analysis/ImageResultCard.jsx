import { motion } from 'framer-motion'
import ConfidenceRing from './ConfidenceRing'
import { fmt } from '../../utils/helpers'
import { AlertTriangle, CheckCircle2 } from 'lucide-react'

const DET = { efficientnet:'EfficientNet-B7', xception:'XceptionNet', vit:'ViT-Forensic', truthlens:'TruthLens-v3' }

export default function ImageResultCard({ result }) {
  if (!result) return null
  const isFake = result.verdict === 'FAKE'

  return (
    <motion.div initial={{ opacity:0, y:16 }} animate={{ opacity:1, y:0 }} className="card overflow-hidden">
      {/* Verdict banner */}
      <div className="px-5 py-3 flex items-center gap-2" style={{
        background: isFake ? 'rgba(255,45,120,0.08)' : 'rgba(0,229,255,0.06)',
        borderBottom: `1px solid ${isFake ? 'rgba(255,45,120,0.15)' : 'rgba(0,229,255,0.12)'}`
      }}>
        {isFake
          ? <AlertTriangle size={14} style={{ color:'var(--pink)' }}/>
          : <CheckCircle2 size={14} style={{ color:'var(--cyan)' }}/>
        }
        <span className="text-xs font-bold uppercase tracking-widest font-mono flex-1" style={{ color: isFake ? 'var(--pink)' : 'var(--cyan)' }}>
          {isFake ? 'Synthetic Media Detected' : 'Authentic Media Verified'}
        </span>
        <button 
          onClick={() => window.print()}
          className="btn btn-outline py-1 px-3 text-xs" 
          style={{ height: 'auto', background: 'transparent', borderColor: 'currentColor', color: 'inherit' }}
        >
          📄 Export PDF
        </button>
      </div>

      {/* Main info */}
      <div className="p-5 flex items-center justify-between gap-4 flex-wrap">
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <span className={`chip ${isFake ? 'chip-fake' : 'chip-real'}`}>
              <span className="w-1.5 h-1.5 rounded-full bg-current"/>
              {result.verdict}
            </span>
          </div>
          <p className="text-xs" style={{ color:'var(--muted)' }}>
            {fmt.time(result.processing_time || 0)} · 4 models · ensemble fusion
          </p>
        </div>
        <ConfidenceRing confidence={result.confidence} isFake={isFake} size={92}/>
      </div>

      {/* Data grid */}
      <div className="grid gap-px" style={{ gridTemplateColumns:'repeat(auto-fill,minmax(150px,1fr))', background:'rgba(255,255,255,0.04)' }}>
        {[
          { label:'Generator', value: result.generator || '—', color:'#FFB347' },
          { label:'Manipulation', value: result.manipulation_type || '—', color:'var(--ice2)' },
          ...Object.entries(result.detectors||{}).map(([k,v])=>({ label: DET[k]||k, value:`${Math.round(v)}%`, color:'var(--cyan)' }))
        ].map((c,i) => (
          <div key={i} className="px-4 py-3" style={{ background:'var(--obsidian3)' }}>
            <p className="text-[10px] uppercase tracking-widest mb-1" style={{ color:'var(--muted)' }}>{c.label}</p>
            <p className="text-sm font-semibold font-mono" style={{ color: c.color }}>{c.value}</p>
          </div>
        ))}
      </div>
    </motion.div>
  )
}
