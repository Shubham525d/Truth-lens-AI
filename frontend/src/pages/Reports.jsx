import { motion } from 'framer-motion'
import { Download, Trash2 } from 'lucide-react'
import PageWrapper from '../components/layout/PageWrapper'
import { useHistory } from '../hooks/useHistory'
import { downloadJSON, fmt } from '../utils/helpers'
import { GEN_DIST } from '../utils/mockData'
import toast from 'react-hot-toast'

export default function Reports() {
  const { history, stats, clear } = useHistory()

  return (
    <PageWrapper>
      <div className="max-w-6xl mx-auto px-6 py-12">
        <div className="flex items-start justify-between gap-4 mb-8 flex-wrap">
          <div>
            <span className="inline-block text-[11px] font-bold uppercase tracking-widest px-3 py-1 rounded-full mb-3"
              style={{ background: 'rgba(0,229,255,0.08)', border: '1px solid rgba(0,229,255,0.2)', color: 'var(--cyan)' }}>
              Analytics
            </span>
            <h2 className="font-display font-bold tracking-tight"
              style={{ fontSize: 'clamp(1.8rem,3.5vw,2.4rem)', color: 'var(--ice)', letterSpacing: '-1px' }}>
              Forensic Reports
            </h2>
            <p className="mt-1" style={{ color: 'var(--muted2)' }}>Session analytics and detection history</p>
          </div>
          <div className="flex gap-2 mt-2">
            <button
              onClick={() => { downloadJSON(history, 'truthlens-session.json'); toast.success('Session report exported!') }}
              className="btn btn-ghost py-2 px-3 text-xs">
              <Download size={12} /> Export
            </button>
            <button onClick={clear} className="btn text-xs py-2 px-3"
              style={{ background: 'rgba(255,45,120,0.1)', color: 'var(--pink)', border: '1px solid rgba(255,45,120,0.2)', borderRadius: '10px' }}>
              <Trash2 size={12} /> Clear
            </button>
          </div>
        </div>

        {/* Stats */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
          {[
            { label: 'Total Analyzed', value: stats.total, color: 'var(--cyan)' },
            { label: 'Fakes Detected', value: stats.fakes, color: 'var(--pink)' },
            { label: 'Authentic', value: stats.reals, color: 'var(--cyan)' },
            { label: 'Fake Rate', value: stats.total ? `${Math.round((stats.fakes / stats.total) * 100)}%` : '—', color: 'var(--ice2)' },
          ].map(s => (
            <div key={s.label} className="card p-5 text-center" style={{ background: 'var(--obsidian3)' }}>
              <div className="font-mono font-bold text-3xl" style={{ color: s.color }}>{s.value}</div>
              <div className="text-[10px] uppercase tracking-widest mt-1" style={{ color: 'var(--muted)' }}>{s.label}</div>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Generator distribution */}
          <div className="card p-5" style={{ background: 'var(--obsidian3)' }}>
            <p className="text-[11px] uppercase tracking-widest font-semibold mb-5" style={{ color: 'var(--muted)' }}>
              Generator Distribution
            </p>
            <div className="space-y-4">
              {GEN_DIST.map((g, i) => (
                <motion.div key={g.name} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.07 }}>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span style={{ color: 'var(--muted2)' }}>{g.name}</span>
                    <span className="font-mono" style={{ color: 'var(--cyan)' }}>{g.pct}%</span>
                  </div>
                  <div className="meter-track">
                    <motion.div className="meter-fill-acid"
                      initial={{ width: 0 }}
                      animate={{ width: `${g.pct}%` }}
                      transition={{ delay: 0.2 + i * 0.07, duration: 1, ease: 'easeOut' }} />
                  </div>
                </motion.div>
              ))}
            </div>
          </div>

          {/* History list */}
          <div className="card p-5 lg:col-span-2" style={{ background: 'var(--obsidian3)' }}>
            <p className="text-[11px] uppercase tracking-widest font-semibold mb-4" style={{ color: 'var(--muted)' }}>
              Analysis History ({history.length})
            </p>

            {history.length === 0 ? (
              <div className="text-center py-12">
                <div className="text-4xl mb-3 opacity-20">📊</div>
                <p className="text-sm" style={{ color: 'var(--muted)' }}>
                  No analyses yet.<br />Start on the Image or Video detection pages.
                </p>
              </div>
            ) : (
              <div className="space-y-2 overflow-y-auto thin-scroll" style={{ maxHeight: 400 }}>
                {history.map((e, i) => (
                  <motion.div key={e.id}
                    initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.03 }}
                    className="flex items-center justify-between rounded-xl px-4 py-3"
                    style={{ background: 'rgba(255,255,255,0.02)', border: '1px solid rgba(255,255,255,0.04)' }}>
                    <div className="flex items-center gap-3">
                      <div className="w-8 h-8 rounded-lg flex items-center justify-center text-base flex-shrink-0"
                        style={{
                          background: e.verdict === 'FAKE' ? 'rgba(255,45,120,0.1)' : 'rgba(0,229,255,0.07)',
                          border: `1px solid ${e.verdict === 'FAKE' ? 'rgba(255,45,120,0.2)' : 'rgba(0,229,255,0.15)'}`
                        }}>
                        {e.type === 'video' ? '🎞️' : '📷'}
                      </div>
                      <div>
                        <p className="text-sm font-semibold" style={{ color: 'var(--ice)' }}>
                          {e.type === 'video' ? 'Video' : 'Image'} Analysis
                        </p>
                        <p className="text-xs" style={{ color: 'var(--muted)' }}>
                          {e.date} · {e.ts}{e.time ? ` · ${fmt.time(e.time)}` : ''}
                        </p>
                      </div>
                    </div>
                    <div className="flex items-center gap-3 flex-shrink-0">
                      <span className={`chip ${e.verdict === 'FAKE' ? 'chip-fake' : 'chip-real'}`}>
                        <span className="w-1.5 h-1.5 rounded-full bg-current" />
                        {e.verdict}
                      </span>
                      <span className="font-mono text-sm font-bold" style={{ color: 'var(--cyan)' }}>
                        {e.conf}%
                      </span>
                    </div>
                  </motion.div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </PageWrapper>
  )
}
