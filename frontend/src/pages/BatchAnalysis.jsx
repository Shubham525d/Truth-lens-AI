import { motion } from 'framer-motion'
import { Search, Download, Trash2, ChevronUp, ChevronDown } from 'lucide-react'
import PageWrapper from '../components/layout/PageWrapper'
import UploadZone from '../components/ui/UploadZone'
import { useBatch } from '../hooks/useBatch'
import { downloadJSON, fmt } from '../utils/helpers'
import toast from 'react-hot-toast'

export default function BatchAnalysis() {
  const { items, allItems, stats, search, setSearch, filter, setFilter,
    sortKey, sortDir, sort, add, clear } = useBatch()

  const chipClass = (verdict, status) => {
    if (status === 'processing') return 'chip chip-processing'
    if (status === 'queued') return 'chip chip-queued'
    if (verdict === 'fake') return 'chip chip-fake'
    if (verdict === 'real') return 'chip chip-real'
    return 'chip chip-queued'
  }

  return (
    <PageWrapper>
      <div className="max-w-6xl mx-auto px-6 py-12">
        <div className="mb-8">
          <span className="inline-block text-[11px] font-bold uppercase tracking-widest px-3 py-1 rounded-full mb-3"
            style={{ background: 'rgba(0,229,255,0.08)', border: '1px solid rgba(0,229,255,0.2)', color: 'var(--cyan)' }}>
            Batch Analysis
          </span>
          <h2 className="font-display font-bold tracking-tight"
            style={{ fontSize: 'clamp(1.8rem,3.5vw,2.4rem)', color: 'var(--ice)', letterSpacing: '-1px' }}>
            Multi-File Processing Queue
          </h2>
          <p className="mt-1" style={{ color: 'var(--muted2)' }}>Upload up to 50 files for parallel forensic analysis</p>
        </div>

        {/* Stats row */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
          {[
            { label: 'Analyzed', value: stats.total, color: 'var(--cyan)' },
            { label: 'Fakes', value: stats.fakes, color: 'var(--pink)' },
            { label: 'Authentic', value: stats.reals, color: 'var(--cyan)' },
            { label: 'Pending', value: stats.pending, color: 'var(--ice2)' },
          ].map(s => (
            <div key={s.label} className="card p-5 text-center" style={{ background: 'var(--obsidian3)' }}>
              <div className="font-mono font-bold text-3xl" style={{ color: s.color }}>{s.value}</div>
              <div className="text-[10px] uppercase tracking-widest mt-1" style={{ color: 'var(--muted)' }}>{s.label}</div>
            </div>
          ))}
        </div>

        {/* Upload zone */}
        <div className="mb-8">
          <UploadZone multiple accept="image/*,video/*" onFiles={add} icon="📁"
            title="Drop multiple files here"
            subtitle="Images & videos · Up to 50 files · Auto-queued for parallel processing"
            formats={['.jpg', '.png', '.mp4', '.mov', '.webm']} />
        </div>

        {/* Controls */}
        <div className="flex flex-wrap gap-3 items-center justify-between mb-4">
          <div className="flex gap-3 flex-wrap">
            <div className="relative">
              <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2" style={{ color: 'var(--muted)' }} />
              <input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search files…"
                className="field pl-9 py-2 text-sm" style={{ borderRadius: '10px', width: '200px' }} />
            </div>
            <select value={filter} onChange={e => setFilter(e.target.value)}
              className="field py-2 text-sm" style={{ borderRadius: '10px', width: 'auto', paddingRight: '14px' }}>
              <option value="">All Status</option>
              <option value="fake">Fake</option>
              <option value="real">Authentic</option>
              <option value="processing">Processing</option>
              <option value="queued">Queued</option>
            </select>
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => { downloadJSON(allItems.filter(i => i.status === 'done'), 'truthlens-batch.json'); toast.success('Exported!') }}
              className="btn btn-ghost py-2 px-3 text-xs">
              <Download size={12} /> JSON
            </button>
            <button onClick={clear} className="btn text-xs py-2 px-3"
              style={{ background: 'rgba(255,45,120,0.1)', color: 'var(--pink)', border: '1px solid rgba(255,45,120,0.2)', borderRadius: '10px' }}>
              <Trash2 size={12} /> Clear
            </button>
          </div>
        </div>

        {/* Table */}
        <div className="card overflow-hidden" style={{ background: 'var(--obsidian3)', padding: 0 }}>
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  {[['name', 'File Name'], ['type', 'Type'], ['verdict', 'Verdict'], ['confidence', 'Confidence'], ['processingTime', 'Time']].map(([k, l]) => (
                    <th key={k} onClick={() => sort(k)} className="cursor-pointer hover:text-white transition-colors select-none">
                      <span className="flex items-center gap-1">
                        {l}
                        {sortKey === k
                          ? (sortDir === 'asc' ? <ChevronUp size={10} /> : <ChevronDown size={10} />)
                          : <ChevronUp size={10} style={{ opacity: 0.25 }} />}
                      </span>
                    </th>
                  ))}
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {items.length === 0
                  ? <tr><td colSpan={6} className="text-center py-12 text-sm" style={{ color: 'var(--muted)' }}>No files match your filter</td></tr>
                  : items.map((item, i) => (
                    <motion.tr key={item.id} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.03 }}>
                      <td><span className="font-mono text-xs" style={{ color: 'var(--muted2)' }}>{fmt.truncate(item.name, 30)}</span></td>
                      <td><span className="text-xs" style={{ color: 'var(--muted)' }}>{item.type}</span></td>
                      <td>
                        <span className={chipClass(item.verdict, item.status !== 'done' ? item.status : null)}>
                          <span className={`w-1.5 h-1.5 rounded-full bg-current ${item.status === 'processing' ? 'animate-pulse' : ''}`} />
                          {item.status !== 'done' ? item.status : item.verdict?.toUpperCase() || '—'}
                        </span>
                      </td>
                      <td>
                        <span className="font-mono text-sm" style={{ color: 'var(--cyan)' }}>
                          {item.confidence != null ? `${item.confidence}%` : '—'}
                        </span>
                      </td>
                      <td>
                        <span className="text-xs font-mono" style={{ color: 'var(--muted)' }}>
                          {item.processingTime != null ? fmt.time(item.processingTime) : '—'}
                        </span>
                      </td>
                      <td>
                        <button
                          onClick={() => toast(`Details: ${item.name}`, { icon: '📋' })}
                          className="text-[11px] px-2.5 py-1 rounded-lg font-semibold transition-all"
                          style={{ color: 'var(--cyan)', border: '1px solid rgba(0,229,255,0.2)', background: 'rgba(0,229,255,0.05)' }}>
                          View
                        </button>
                      </td>
                    </motion.tr>
                  ))}
              </tbody>
            </table>
          </div>
          <div className="px-5 py-3 flex items-center justify-between" style={{ borderTop: '1px solid rgba(255,255,255,0.04)' }}>
            <span className="text-xs" style={{ color: 'var(--muted)' }}>{items.length} file{items.length !== 1 ? 's' : ''} shown</span>
            {stats.pending > 0 && (
              <span className="text-xs font-semibold animate-pulse" style={{ color: 'var(--cyan)' }}>{stats.pending} processing…</span>
            )}
          </div>
        </div>
      </div>
    </PageWrapper>
  )
}
