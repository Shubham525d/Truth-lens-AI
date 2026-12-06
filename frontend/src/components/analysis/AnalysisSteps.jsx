import { motion } from 'framer-motion'
import { Check } from 'lucide-react'

export default function AnalysisSteps({ steps, currentStep, title = 'Analyzing…' }) {
  return (
    <div className="card p-6" style={{ background: 'var(--obsidian3)' }}>
      <div className="flex items-center gap-2 mb-6">
        <div className="w-1.5 h-1.5 rounded-full animate-dot" style={{ background: 'var(--cyan)' }}/>
        <p className="text-sm font-semibold font-display" style={{ color: 'var(--cyan)' }}>{title}</p>
      </div>

      <div className="space-y-4">
        {steps.map((s, i) => {
          const done = i < currentStep
          const active = i === currentStep
          const pending = i > currentStep
          return (
            <motion.div key={i} initial={{ opacity:0, x:-8 }} animate={{ opacity: pending ? 0.3 : 1, x:0 }} transition={{ delay: i*0.04 }}
              className="flex items-center gap-4">
              <div className={`w-8 h-8 rounded-full border-2 flex items-center justify-center text-xs font-bold font-mono flex-shrink-0 transition-all duration-500 ${active ? 'step-active' : done ? 'step-done' : ''}`}
                style={{ borderColor: done || active ? 'var(--cyan)' : 'rgba(255,255,255,0.1)', color: done || active ? 'var(--cyan)' : 'var(--muted)' }}>
                {done ? <Check size={13}/> : i+1}
              </div>
              <div className="flex-1">
                <p className="text-sm font-medium transition-colors" style={{ color: active ? 'var(--ice)' : done ? 'var(--muted2)' : 'var(--muted)' }}>{s.label}</p>
                {s.sub && <p className="text-xs mt-0.5" style={{ color:'var(--muted)' }}>{s.sub}</p>}
              </div>
              {active && (
                <svg className="w-4 h-4 animate-spin flex-shrink-0" viewBox="0 0 24 24" fill="none">
                  <circle className="opacity-20" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3"/>
                  <path className="opacity-80" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" style={{ color:'var(--cyan)' }}/>
                </svg>
              )}
            </motion.div>
          )
        })}
      </div>

      {/* Progress */}
      <div className="mt-6 meter-track">
        <motion.div className="meter-fill-acid h-full" style={{ width: 0 }}
          animate={{ width: `${Math.round(((currentStep+1)/steps.length)*100)}%` }}
          transition={{ duration: 0.4 }}/>
      </div>
      <p className="text-right text-[10px] mt-1 font-mono" style={{ color:'var(--muted)' }}>
        {Math.round(((currentStep+1)/steps.length)*100)}%
      </p>
    </div>
  )
}
