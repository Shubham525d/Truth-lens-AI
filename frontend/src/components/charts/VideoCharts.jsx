import { motion } from 'framer-motion'

export function FrameChart({ frames=[] }) {
  if (!frames.length) return null
  return (
    <div className="card p-5">
      <p className="text-[11px] uppercase tracking-widest font-semibold mb-4" style={{ color:'var(--muted)' }}>Frame Confidence</p>
      <div className="flex items-end gap-0.5 h-28">
        {frames.map((f,i)=>(
          <div key={i} className="flex-1 flex flex-col items-center group relative">
            <motion.div
              className="w-full rounded-sm"
              style={{ background: f.flagged ? 'var(--pink)' : 'var(--cyan)', opacity: f.flagged ? 1 : 0.7 }}
              initial={{ height:0 }}
              animate={{ height:`${f.conf}%` }}
              transition={{ delay:i*0.015, duration:0.5, ease:'easeOut' }}
              title={`F${f.i}: ${Math.round(f.conf)}%${f.flagged?' ⚠':''}`}
            />
            <div className="absolute bottom-full mb-1 left-1/2 -translate-x-1/2 hidden group-hover:block z-10 whitespace-nowrap">
              <div className="text-[10px] font-mono px-2 py-1 rounded-lg" style={{ background:'var(--obsidian5)', border:'1px solid rgba(255,255,255,0.08)', color:'var(--ice)' }}>
                F{f.i}: {Math.round(f.conf)}%{f.flagged && <span style={{color:'var(--pink)'}}> ⚠</span>}
              </div>
            </div>
          </div>
        ))}
      </div>
      <div className="flex gap-4 mt-3">
        <span className="flex items-center gap-1.5 text-[11px]" style={{ color:'var(--muted)' }}>
          <span className="w-2 h-2 rounded-sm inline-block" style={{ background:'var(--cyan)', opacity:0.7 }}/>Clean
        </span>
        <span className="flex items-center gap-1.5 text-[11px]" style={{ color:'var(--muted)' }}>
          <span className="w-2 h-2 rounded-sm inline-block" style={{ background:'var(--pink)' }}/>Flagged
        </span>
      </div>
    </div>
  )
}

export function TemporalTimeline({ segments=[], duration='02:34', timestamps=[] }) {
  return (
    <div className="card p-5">
      <p className="text-[11px] uppercase tracking-widest font-semibold mb-4" style={{ color:'var(--muted)' }}>Temporal Anomaly Map</p>
      <div className="h-1.5 rounded-full overflow-hidden mb-2" style={{ background:'rgba(255,255,255,0.06)' }}>
        <motion.div className="h-full rounded-full" style={{ background:'var(--cyan)' }}
          initial={{ width:0 }} animate={{ width:'100%' }} transition={{ duration:1.5, ease:'easeInOut' }}/>
      </div>
      <div className="flex gap-0.5 mt-2">
        {segments.map((s,i)=>(
          <motion.div key={i} initial={{ scaleY:0 }} animate={{ scaleY:1 }} transition={{ delay:i*0.012 }}
            className={`flex-1 h-5 rounded-sm ${s.flagged?'seg-flag':s.suspect?'seg-suspect':'seg-clean'}`}
            title={`Seg ${i}${s.flagged?' FLAGGED':s.suspect?' SUSPECT':''}`}/>
        ))}
      </div>
      <div className="flex justify-between mt-1">
        <span className="text-[10px] font-mono" style={{ color:'var(--muted)' }}>00:00</span>
        <span className="text-[10px] font-mono" style={{ color:'var(--muted)' }}>{duration}</span>
      </div>
      <div className="flex gap-4 mt-3">
        {[['seg-flag','var(--pink)','Flagged'],['seg-suspect','var(--cyan)','Suspect'],['seg-clean','rgba(255,255,255,0.1)','Clean']].map(([,c,l])=>(
          <span key={l} className="flex items-center gap-1.5 text-[11px]" style={{ color:'var(--muted)' }}>
            <span className="w-2.5 h-2.5 rounded-sm inline-block" style={{ background:c }}/>
            {l}
          </span>
        ))}
      </div>
      {timestamps.length > 0 && (
        <div className="mt-4 pt-3 space-y-1.5" style={{ borderTop:'1px solid rgba(255,255,255,0.05)' }}>
          <p className="text-[10px] uppercase tracking-widest mb-2" style={{ color:'var(--muted)' }}>Suspicious Segments</p>
          {timestamps.map((t,i)=>(
            <div key={i} className="flex items-center gap-2">
              <span className="w-1.5 h-1.5 rounded-full" style={{ background: t.severity==='HIGH'?'var(--pink)':'var(--cyan)' }}/>
              <span className="text-xs font-mono" style={{ color:'var(--ice2)' }}>{t.start} – {t.end}</span>
              <span className="text-[10px] font-bold ml-auto" style={{ color:t.severity==='HIGH'?'var(--pink)':'var(--cyan)' }}>{t.severity}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
