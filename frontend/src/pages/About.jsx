import { motion } from 'framer-motion'
import { useNavigate } from 'react-router-dom'
import PageWrapper from '../components/layout/PageWrapper'

const TIMELINE = [
  { v: 'v1.0', title: 'EfficientNet Baseline', desc: 'Initial deepfake detector — 94.2% accuracy on FF++ benchmark. Binary classification pipeline.' },
  { v: 'v2.0', title: 'Multimodal Fusion Layer', desc: 'Added PRNU noise analysis, metadata chain verification, and frequency-domain anomaly detection.' },
  { v: 'v2.5', title: 'Video Temporal Analysis', desc: 'Frame-level optical flow coherence checks enabling video deepfake detection with temporal anomaly mapping.' },
  { v: 'v3.0', title: 'TruthLens-v3 Foundation Model', desc: 'Custom-trained on 4.2M synthetic media samples. 99.1% accuracy across 18 generator architectures.' },
]

const ENDPOINTS = [
  { m: 'POST', p: '/predict', d: 'Image deepfake prediction' },
  { m: 'POST', p: '/predict-video', d: 'Video temporal analysis' },
  { m: 'POST', p: '/analyze', d: 'Deep forensic analysis' },
  { m: 'GET', p: '/results/{job_id}', d: 'Poll job results' },
  { m: 'GET', p: '/forensics/{job_id}/heatmap', d: 'Grad-CAM heatmap' },
]

const HIGHLIGHTS = [
  { icon: '🎯', title: 'Smart India Hackathon 2024', desc: 'PS-1847: AI-Powered Deepfake Detection for National Security' },
  { icon: '🇮🇳', title: 'MeitY Digital India', desc: "Developed under Ministry of Electronics & IT initiative for media authenticity" },
  { icon: '🔒', title: 'Zero Data Retention', desc: 'All media processed in-memory only. Full GDPR compliance guaranteed.' },
  { icon: '⚡', title: 'Sub-3s Inference', desc: 'GPU-accelerated backend with horizontal scaling support.' },
]

export default function About() {
  const nav = useNavigate()

  return (
    <PageWrapper>
      <div className="max-w-5xl mx-auto px-6 py-12">
        {/* Header */}
        <div className="mb-12">
          <span className="inline-block text-[11px] font-bold uppercase tracking-widest px-3 py-1 rounded-full mb-3"
            style={{ background: 'rgba(0,229,255,0.08)', border: '1px solid rgba(0,229,255,0.2)', color: 'var(--cyan)' }}>
            About
          </span>
          <h2 className="font-display font-bold tracking-tight"
            style={{ fontSize: 'clamp(1.8rem,3.5vw,2.4rem)', color: 'var(--ice)', letterSpacing: '-1px' }}>
            Fighting Synthetic Media<br />at the Speed of Truth
          </h2>
        </div>

        {/* Intro split */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 mb-16 items-center">
          <motion.div initial={{ opacity: 0, x: -16 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.5 }}>
            <p className="text-base leading-relaxed mb-4" style={{ color: 'var(--muted2)' }}>
              TruthLens AI is an enterprise-grade forensic intelligence platform built for law enforcement,
              media organizations, financial institutions, and government agencies to detect AI-generated synthetic media.
            </p>
            <p className="text-base leading-relaxed mb-6" style={{ color: 'var(--muted2)' }}>
              Our six-layer multimodal detection pipeline combines computer vision, frequency analysis,
              biometric forensics, and provenance verification — delivering verdicts in under 3 seconds with 99.1% accuracy.
            </p>
            <div className="flex gap-3 flex-wrap">
              <button onClick={() => nav('/image')} className="btn btn-acid py-3 px-6 text-sm">Try Detection</button>
              <button onClick={() => nav('/batch')} className="btn btn-outline py-3 px-6 text-sm">Batch Mode</button>
            </div>
          </motion.div>

          <motion.div initial={{ opacity: 0, x: 16 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.5, delay: 0.1 }}>
            <div className="card p-6" style={{ background: 'var(--obsidian3)' }}>
              {HIGHLIGHTS.map((item, i) => (
                <div key={i} className={`flex gap-4 items-start ${i < HIGHLIGHTS.length - 1 ? 'mb-5' : ''}`}>
                  <div className="w-9 h-9 rounded-xl flex items-center justify-center text-lg flex-shrink-0"
                    style={{ background: 'rgba(0,229,255,0.07)', border: '1px solid rgba(0,229,255,0.12)' }}>
                    {item.icon}
                  </div>
                  <div>
                    <p className="font-semibold text-sm mb-0.5" style={{ color: 'var(--ice)' }}>{item.title}</p>
                    <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>{item.desc}</p>
                  </div>
                </div>
              ))}
            </div>
          </motion.div>
        </div>

        {/* Timeline */}
        <h3 className="font-display font-bold text-xl mb-8" style={{ color: 'var(--ice)' }}>Technology Timeline</h3>
        <div className="relative pl-8 mb-16">
          <div className="absolute left-2 top-2 bottom-2 w-px"
            style={{ background: 'linear-gradient(180deg, var(--cyan), rgba(0,229,255,0.05))' }} />
          {TIMELINE.map((t, i) => (
            <motion.div key={i}
              initial={{ opacity: 0, x: -12 }} whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }} transition={{ delay: i * 0.1 }}
              className="relative mb-5 pl-5">
              {/* Dot */}
              <div className="absolute left-[-1.85rem] top-2 w-3.5 h-3.5 rounded-full flex items-center justify-center"
                style={{ background: 'var(--obsidian)', border: '2px solid var(--cyan)' }}>
                <div className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--cyan)' }} />
              </div>
              <div className="card p-5 hover:-translate-y-0.5 transition-transform" style={{ background: 'var(--obsidian3)' }}>
                <span className="inline-block font-mono text-[10px] font-bold px-2 py-0.5 rounded mb-2"
                  style={{ background: 'rgba(0,229,255,0.1)', color: 'var(--cyan)' }}>
                  {t.v}
                </span>
                <h4 className="font-semibold text-sm mb-1" style={{ color: 'var(--ice)' }}>{t.title}</h4>
                <p className="text-sm leading-relaxed" style={{ color: 'var(--muted)' }}>{t.desc}</p>
              </div>
            </motion.div>
          ))}
        </div>

        {/* API Reference */}
        <motion.div initial={{ opacity: 0, y: 16 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}
          className="card p-8 text-center"
          style={{ background: 'var(--obsidian3)', border: '1px solid rgba(0,229,255,0.1)' }}>
          <h3 className="font-display font-bold text-xl mb-2" style={{ color: 'var(--ice)' }}>Backend API Reference</h3>
          <p className="text-sm mb-2" style={{ color: 'var(--muted2)' }}>Connected to FastAPI backend at</p>
          <code className="inline-block px-3 py-1.5 rounded-lg text-sm font-mono mb-6"
            style={{ background: 'rgba(0,229,255,0.08)', border: '1px solid rgba(0,229,255,0.15)', color: 'var(--cyan)' }}>
            http://127.0.0.1:8000/api/v1
          </code>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-left">
            {ENDPOINTS.map(ep => (
              <div key={ep.p} className="rounded-xl p-3 transition-all"
                style={{ background: 'rgba(255,255,255,0.02)', border: '1px solid rgba(255,255,255,0.05)' }}>
                <div className="flex items-center gap-2 mb-1">
                  <span className="text-[10px] font-bold font-mono px-1.5 py-0.5 rounded"
                    style={{
                      background: ep.m === 'POST' ? 'rgba(0,229,255,0.12)' : 'rgba(168,200,232,0.12)',
                      color: ep.m === 'POST' ? 'var(--cyan)' : 'var(--ice2)'
                    }}>
                    {ep.m}
                  </span>
                  <code className="text-[11px] font-mono" style={{ color: 'var(--muted2)' }}>{ep.p}</code>
                </div>
                <p className="text-[11px]" style={{ color: 'var(--muted)' }}>{ep.d}</p>
              </div>
            ))}
          </div>
        </motion.div>
      </div>
    </PageWrapper>
  )
}
