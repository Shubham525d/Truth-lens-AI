import { motion } from 'framer-motion'

const INDS = [
  { key:'frequency_anomalies', label:'Frequency Anomalies', icon:'〰', invert:false },
  { key:'prnu_mismatch', label:'PRNU Mismatch', icon:'◈', invert:false },
  { key:'lighting', label:'Lighting Inconsistency', icon:'◎', invert:false },
  { key:'face_geometry', label:'Face Geometry', icon:'◉', invert:false },
  { key:'metadata_trust', label:'Metadata Trust', icon:'◇', invert:true },
  { key:'synthetic_fp', label:'Synthetic Fingerprint', icon:'⬡', invert:false },
]

function risk(score, invert) {
  const high = invert ? score > 65 : score > 55
  if (high) return { color:'var(--pink)', fill:'coral' }
  if (score > 30) return { color:'#FFB347', fill:'amber' }
  return { color:'var(--cyan)', fill:'acid' }
}

export default function ForensicIndicators({ data }) {
  if (!data) return null
  return (
    <div>
      <h3 className="font-display font-bold text-base mb-4 flex items-center gap-2" style={{ color:'var(--ice)' }}>
        <span style={{ color:'var(--cyan)' }}>⬡</span> Forensic Indicators
      </h3>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {INDS.map((ind, i) => {
          const score = Math.round(data[ind.key] ?? 0)
          const { color, fill } = risk(score, ind.invert)
          return (
            <motion.div key={ind.key} initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} transition={{ delay:i*0.06 }}
              className="f-card">
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <span className="text-sm" style={{ color:'var(--muted2)' }}>{ind.icon}</span>
                  <span className="text-xs font-semibold" style={{ color:'var(--ice)' }}>{ind.label}</span>
                </div>
                <span className="text-lg font-bold font-mono" style={{ color }}>{score}%</span>
              </div>
              <div className="meter-track">
                <motion.div className={`meter-fill-${fill === 'acid' ? 'acid' : fill === 'coral' ? 'coral' : 'ice'}`}
                  initial={{ width:0 }} animate={{ width:`${score}%` }} transition={{ delay:0.15+i*0.06, duration:1.1, ease:'easeOut' }}/>
              </div>
              <p className="text-[10px] mt-1.5" style={{ color:'var(--muted)' }}>
                {score > 55 && !ind.invert ? 'High risk — anomaly detected' : score > 30 && !ind.invert ? 'Moderate — review recommended' : ind.invert && score > 65 ? 'Low trust — tampered metadata' : 'Normal parameters'}
              </p>
            </motion.div>
          )
        })}
      </div>
    </div>
  )
}
