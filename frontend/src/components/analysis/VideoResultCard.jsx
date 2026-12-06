import { motion } from 'framer-motion'
import ConfidenceRing from './ConfidenceRing'
import { fmt } from '../../utils/helpers'
import { AlertTriangle, CheckCircle2 } from 'lucide-react'

export default function VideoResultCard({ result }) {
  if (!result) return null
  const isFake = result.verdict === 'FAKE'
  const cells = [
    { label:'Total Frames', value: result.total_frames||'—' },
    { label:'Flagged Frames', value: result.flagged_frames??0, color: isFake?'var(--pink)':'var(--cyan)' },
    { label:'Duration', value: result.duration||'—' },
    { label:'Audio Sync', value: result.audio_sync||'—', color: result.audio_sync==='MISMATCH'?'var(--pink)':'var(--cyan)' },
    { label:'Temporal Score', value:`${Math.round(result.temporal_score||0)}%`, color:'var(--ice2)' },
    { label:'Processing', value: fmt.time(result.processing_time||0) },
  ]
  return (
    <motion.div initial={{ opacity:0, y:16 }} animate={{ opacity:1, y:0 }} className="card overflow-hidden">
      <div className="px-5 py-3 flex items-center gap-2" style={{
        background: isFake ? 'rgba(255,45,120,0.08)' : 'rgba(0,229,255,0.06)',
        borderBottom: `1px solid ${isFake ? 'rgba(255,45,120,0.15)' : 'rgba(0,229,255,0.12)'}`
      }}>
        {isFake ? <AlertTriangle size={14} style={{ color:'var(--pink)' }}/> : <CheckCircle2 size={14} style={{ color:'var(--cyan)' }}/>}
        <span className="text-xs font-bold uppercase tracking-widest font-mono flex-1" style={{ color: isFake?'var(--pink)':'var(--cyan)' }}>
          {isFake ? 'Deepfake Video Detected' : 'Authentic Video Verified'}
        </span>
        <button 
          onClick={() => window.print()}
          className="btn btn-outline py-1 px-3 text-xs" 
          style={{ height: 'auto', background: 'transparent', borderColor: 'currentColor', color: 'inherit' }}
        >
          📄 Export PDF
        </button>
      </div>
      <div className="p-5 flex items-center justify-between gap-4 flex-wrap">
        <div>
          <span className={`chip ${isFake?'chip-fake':'chip-real'}`}>
            <span className="w-1.5 h-1.5 rounded-full bg-current"/>
            {result.verdict}
          </span>
          <p className="text-xs mt-2" style={{ color:'var(--muted)' }}>{result.total_frames||0} frames processed</p>
        </div>
        <ConfidenceRing confidence={result.confidence} isFake={isFake} size={92}/>
      </div>
      <div className="grid gap-px" style={{ gridTemplateColumns:'repeat(auto-fill,minmax(140px,1fr))', background:'rgba(255,255,255,0.04)' }}>
        {cells.map((c,i)=>(
          <div key={i} className="px-4 py-3" style={{ background:'var(--obsidian3)' }}>
            <p className="text-[10px] uppercase tracking-widest mb-1" style={{ color:'var(--muted)' }}>{c.label}</p>
            <p className="text-sm font-semibold font-mono" style={{ color:c.color||'var(--ice)' }}>{String(c.value)}</p>
          </div>
        ))}
      </div>
      {result.timestamps?.length > 0 && (
        <div className="p-4" style={{ borderTop:'1px solid rgba(255,255,255,0.04)' }}>
          <p className="text-[10px] uppercase tracking-widest mb-2" style={{ color:'var(--muted)' }}>Suspicious Timestamps</p>
          <div className="flex gap-2 flex-wrap">
            {result.timestamps.map((t,i)=>(
              <span key={i} className={`chip ${t.severity==='HIGH'?'chip-fake':'chip-processing'}`}>⏱ {t.start}–{t.end} {t.severity}</span>
            ))}
          </div>
        </div>
      )}
    </motion.div>
  )
}
