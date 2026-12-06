import { motion } from 'framer-motion'

export default function ConfidenceRing({ confidence = 0, isFake = false, size = 100 }) {
  const r = size * 0.36
  const circ = 2 * Math.PI * r
  const offset = circ * (1 - confidence / 100)
  const color = isFake ? 'var(--pink)' : 'var(--cyan)'
  const cx = size / 2, cy = size / 2

  return (
    <div className="relative flex-shrink-0" style={{ width: size, height: size }}>
      <svg width={size} height={size} style={{ transform: 'rotate(-90deg)' }}>
        <circle cx={cx} cy={cy} r={r} fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth={size*0.055}/>
        <motion.circle cx={cx} cy={cy} r={r} fill="none" stroke={color} strokeWidth={size*0.055}
          strokeLinecap="round" strokeDasharray={circ}
          initial={{ strokeDashoffset: circ }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 1.4, ease: 'easeOut' }}
          style={{ filter: `drop-shadow(0 0 6px ${isFake ? 'var(--pink)80' : 'var(--cyan)80'})` }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <motion.span initial={{ opacity:0 }} animate={{ opacity:1 }} transition={{ delay:0.5 }}
          className="font-mono font-bold leading-none" style={{ fontSize: size*0.18, color }}>
          {Math.round(confidence)}%
        </motion.span>
        <span className="text-[9px] uppercase tracking-widest mt-0.5 font-mono" style={{ color:'var(--muted)' }}>conf</span>
      </div>
    </div>
  )
}
