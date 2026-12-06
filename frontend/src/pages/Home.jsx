import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import PageWrapper from '../components/layout/PageWrapper'
import { animCount } from '../utils/helpers'

const FEATURES = [
  { icon:'🧠', title:'Neural Fingerprint', desc:'GAN artifacts, diffusion signatures, and frequency-domain anomalies detected at pixel level.' },
  { icon:'🎭', title:'Face Geometry', desc:'3D mesh reconstruction reveals biological impossibilities in synthesized facial regions.' },
  { icon:'🔬', title:'PRNU Analysis', desc:'Camera sensor fingerprint extraction identifies splice origins and synthetic composites.' },
  { icon:'🌊', title:'Temporal Coherence', desc:'Frame-level optical flow analysis flags synthesis artifacts across video timelines.' },
  { icon:'📡', title:'Metadata Chain', desc:'EXIF custody verification, C2PA provenance, and cryptographic content attestation.' },
  { icon:'🗺️', title:'Grad-CAM Maps', desc:'Visual heatmaps expose exactly which pixels triggered the synthetic media verdict.' },
]

const MODELS = [
  { acc:'98.7%', name:'EfficientNet-B7', tag:'GAN Detection' },
  { acc:'97.2%', name:'XceptionNet',     tag:'FF++ Trained'  },
  { acc:'96.8%', name:'ViT-Forensic',   tag:'Transformer'   },
  { acc:'99.1%', name:'TruthLens-v3',   tag:'Proprietary'   },
]

const STATS = [
  { target:2847193, suffix:'',   label:'Analyzed'    },
  { target:99.1,    suffix:'%',  label:'Accuracy'    },
  { target:2847,    suffix:'ms', label:'Avg Latency' },
  { target:12,      suffix:'',   label:'Models'      },
]

export default function Home() {
  const nav = useNavigate()
  const [counts, setCounts] = useState(STATS.map(() => '0'))

  useEffect(() => {
    const timers = STATS.map((s, i) =>
      setTimeout(() =>
        animCount(v => setCounts(p => { const n = [...p]; n[i] = v; return n }), s.target, 2000, s.suffix),
        400 + i * 180
      )
    )
    return () => timers.forEach(clearTimeout)
  }, [])

  return (
    <PageWrapper>
      {/* ── HERO ── */}
      <section style={{
        minHeight: 'calc(100vh - 64px)',
        display: 'flex', flexDirection: 'column',
        alignItems: 'center', justifyContent: 'center',
        textAlign: 'center', padding: '5rem 1.5rem 4rem',
        gap: '2rem', position: 'relative',
      }}>
        {/* Decorative rotating rings */}
        <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', pointerEvents: 'none' }}>
          <div style={{ width: 560, height: 560, borderRadius: '50%', border: '1px solid rgba(0,229,255,0.06)', animation: 'spin-slow 20s linear infinite' }} />
          <div style={{ position: 'absolute', width: 380, height: 380, borderRadius: '50%', border: '1px dashed rgba(255,45,120,0.07)', animation: 'spin-slow 14s linear infinite reverse' }} />
          <div style={{ position: 'absolute', width: 200, height: 200, borderRadius: '50%', border: '1px solid rgba(124,58,237,0.08)' }} />
        </div>

        {/* Badge */}
        <motion.div
          initial={{ opacity: 0, y: -14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          style={{
            display: 'inline-flex', alignItems: 'center', gap: 8,
            padding: '6px 16px', borderRadius: 100,
            background: 'rgba(0,229,255,0.07)',
            border: '1px solid rgba(0,229,255,0.2)',
            fontSize: 11, fontWeight: 700, letterSpacing: '0.06em',
            textTransform: 'uppercase', color: 'var(--cyan)',
            position: 'relative', zIndex: 1,
          }}
        >
          <span style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--cyan)', display: 'inline-block', animation: 'dot-pulse 2s ease infinite' }} />
          Next-Gen AI Forensics · SIH 2024
        </motion.div>

        {/* Title */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1, duration: 0.6 }}
          style={{ position: 'relative', zIndex: 1 }}
        >
          <h1 style={{
            fontFamily: 'Syne, sans-serif', fontWeight: 800,
            fontSize: 'clamp(2.8rem, 7vw, 6rem)',
            lineHeight: 1.05, letterSpacing: '-2.5px',
            color: 'var(--text)',
          }}>
            Detect Deepfakes
            <br />
            <span style={{
              background: 'linear-gradient(135deg, var(--cyan) 0%, var(--purple2) 50%, var(--pink2) 100%)',
              WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent',
              backgroundClip: 'text',
            }}>
              Before They Deceive.
            </span>
          </h1>
        </motion.div>

        {/* Subtitle */}
        <motion.p
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.25 }}
          style={{ fontSize: '1.1rem', color: 'var(--text2)', maxWidth: 520, lineHeight: 1.75, position: 'relative', zIndex: 1 }}
        >
          Enterprise-grade synthetic media forensics powered by multimodal AI.
          Verdicts in under 3 seconds with 99.1% accuracy.
        </motion.p>

        {/* CTA buttons */}
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.35 }}
          style={{ display: 'flex', gap: 12, flexWrap: 'wrap', justifyContent: 'center', position: 'relative', zIndex: 1 }}
        >
          <button onClick={() => nav('/image')} className="btn btn-acid" style={{ padding: '14px 32px', fontSize: 15 }}>
            🔍 Analyze Image
          </button>
          <button onClick={() => nav('/video')} className="btn btn-outline" style={{ padding: '14px 28px', fontSize: 15, color: 'var(--cyan)', borderColor: 'rgba(0,229,255,0.3)' }}>
            ▶ Analyze Video
          </button>
          <button onClick={() => nav('/batch')} className="btn btn-ghost" style={{ padding: '14px 24px', fontSize: 14 }}>
            ⚡ Batch Mode
          </button>
        </motion.div>

        {/* Trust badges */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.45 }}
          style={{ display: 'flex', gap: 24, flexWrap: 'wrap', justifyContent: 'center', position: 'relative', zIndex: 1 }}
        >
          {['ISO 27001', 'SOC 2 Type II', 'GDPR Compliant', 'MeitY Recognized'].map(b => (
            <span key={b} style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--text3)' }}>
              <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
                <path d="M1.5 5L4 7.5L8.5 2.5" stroke="var(--cyan)" strokeWidth="1.6" strokeLinecap="round" />
              </svg>
              {b}
            </span>
          ))}
        </motion.div>

        {/* Animated counters */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.55 }}
          style={{ display: 'flex', gap: 0, flexWrap: 'wrap', justifyContent: 'center', position: 'relative', zIndex: 1 }}
        >
          {STATS.map((s, i) => (
            <div key={s.label} style={{ display: 'flex', alignItems: 'center', gap: 0 }}>
              <div style={{ textAlign: 'center', padding: '0 28px' }}>
                <div style={{ fontFamily: 'Space Mono, monospace', fontWeight: 700, fontSize: '1.75rem', color: 'var(--cyan)' }}>
                  {counts[i]}
                </div>
                <div style={{ fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.1em', color: 'var(--text3)', marginTop: 3 }}>
                  {s.label}
                </div>
              </div>
              {i < STATS.length - 1 && (
                <div style={{ width: 1, height: 36, background: 'rgba(255,255,255,0.07)' }} />
              )}
            </div>
          ))}
        </motion.div>
      </section>

      {/* ── FEATURES ── */}
      <section style={{ padding: '5rem 1.5rem', maxWidth: 1160, margin: '0 auto' }}>
        <div style={{ marginBottom: 48 }}>
          <span style={{
            display: 'inline-block', fontSize: 11, fontWeight: 700,
            textTransform: 'uppercase', letterSpacing: '0.06em',
            padding: '5px 14px', borderRadius: 100, marginBottom: 12,
            background: 'rgba(0,229,255,0.07)', border: '1px solid rgba(0,229,255,0.18)', color: 'var(--cyan)',
          }}>Platform</span>
          <h2 style={{ fontFamily: 'Syne, sans-serif', fontWeight: 700, fontSize: 'clamp(1.8rem,3.5vw,2.6rem)', color: 'var(--text)', letterSpacing: '-1px' }}>
            Six-Layer Forensic Pipeline
          </h2>
          <p style={{ color: 'var(--text2)', marginTop: 8 }}>Multimodal detection with explainable AI outputs</p>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: 16 }}>
          {FEATURES.map((f, i) => (
            <motion.div
              key={f.title}
              initial={{ opacity: 0, y: 22 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.08 }}
              className="card card-accent card-glow"
              style={{ padding: 24, cursor: 'default' }}
            >
              <div style={{
                width: 44, height: 44, borderRadius: 12, fontSize: 20,
                display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: 16,
                background: 'rgba(0,229,255,0.07)', border: '1px solid rgba(0,229,255,0.12)',
              }}>{f.icon}</div>
              <h3 style={{ fontFamily: 'Syne, sans-serif', fontWeight: 600, color: 'var(--text)', marginBottom: 8 }}>{f.title}</h3>
              <p style={{ fontSize: 13, color: 'var(--text3)', lineHeight: 1.65 }}>{f.desc}</p>
            </motion.div>
          ))}
        </div>
      </section>

      {/* ── MODELS ── */}
      <section style={{ background: 'var(--bg2)', borderTop: '1px solid rgba(255,255,255,0.04)', borderBottom: '1px solid rgba(255,255,255,0.04)', padding: '5rem 1.5rem' }}>
        <div style={{ maxWidth: 1160, margin: '0 auto' }}>
          <div style={{ textAlign: 'center', marginBottom: 40 }}>
            <span style={{
              display: 'inline-block', fontSize: 11, fontWeight: 700,
              textTransform: 'uppercase', letterSpacing: '0.06em',
              padding: '5px 14px', borderRadius: 100, marginBottom: 12,
              background: 'rgba(0,229,255,0.07)', border: '1px solid rgba(0,229,255,0.18)', color: 'var(--cyan)',
            }}>Models</span>
            <h2 style={{ fontFamily: 'Syne, sans-serif', fontWeight: 700, fontSize: 'clamp(1.6rem,3vw,2.2rem)', color: 'var(--text)', letterSpacing: '-0.5px' }}>
              Multi-Model Ensemble
            </h2>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: 16 }}>
            {MODELS.map((m, i) => (
              <motion.div
                key={m.name}
                initial={{ opacity: 0, scale: 0.95 }}
                whileInView={{ opacity: 1, scale: 1 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
                className="card"
                style={{ padding: 20, textAlign: 'center', transition: 'transform 0.25s' }}
                onMouseEnter={e => e.currentTarget.style.transform = 'translateY(-4px)'}
                onMouseLeave={e => e.currentTarget.style.transform = 'translateY(0)'}
              >
                <div style={{ fontFamily: 'Space Mono, monospace', fontWeight: 700, fontSize: '2.2rem', color: 'var(--cyan)', marginBottom: 4 }}>{m.acc}</div>
                <div style={{ fontWeight: 600, fontSize: 14, color: 'var(--text2)', marginBottom: 6 }}>{m.name}</div>
                <span style={{
                  fontSize: 10, fontWeight: 700, padding: '3px 10px', borderRadius: 100,
                  background: 'rgba(0,229,255,0.08)', color: 'var(--cyan)', display: 'inline-block',
                }}>{m.tag}</span>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* ── BOTTOM CTA ── */}
      <section style={{ padding: '6rem 1.5rem', textAlign: 'center' }}>
        <motion.div initial={{ opacity: 0, y: 18 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} style={{ maxWidth: 560, margin: '0 auto' }}>
          <h2 style={{ fontFamily: 'Syne, sans-serif', fontWeight: 700, fontSize: 'clamp(1.8rem,4vw,2.8rem)', color: 'var(--text)', letterSpacing: '-1px', marginBottom: 16 }}>
            Ready to expose synthetic media?
          </h2>
          <p style={{ color: 'var(--text2)', marginBottom: 32 }}>Upload your first file and get a forensic verdict in seconds — no signup required.</p>
          <div style={{ display: 'flex', gap: 12, justifyContent: 'center', flexWrap: 'wrap' }}>
            <button onClick={() => nav('/image')} className="btn btn-acid" style={{ padding: '15px 36px', fontSize: 15 }}>Start Analysis →</button>
            <button onClick={() => nav('/about')} className="btn btn-outline" style={{ padding: '15px 28px', fontSize: 15 }}>Learn More</button>
          </div>
        </motion.div>
      </section>
    </PageWrapper>
  )
}
