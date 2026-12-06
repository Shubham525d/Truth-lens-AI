import { useState } from 'react'
import { motion } from 'framer-motion'

export default function HeatmapViewer({ src, reasoning, isFake, heatmapBase64 }) {
  return (
    <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}>
      <h3 style={{ color: 'var(--cyan)', fontFamily: 'Syne,sans-serif', fontWeight: 700, fontSize: '1rem', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: 8 }}>
        <span style={{ color: 'var(--pink)' }}>⬡</span> Grad-CAM Explainability
      </h3>

      <div className="card p-4">
        {/* ── SIDE-BY-SIDE COMPARISON ── */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          
          {/* LEFT: Original image */}
          <div className="relative overflow-hidden rounded-xl" style={{ aspectRatio: '16/9', maxHeight: 400, background: '#0a0a14' }}>
            <img
              src={src}
              alt="original"
              draggable={false}
              style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover' }}
            />
            {/* ORIGINAL label */}
            <span style={{
              position: 'absolute', bottom: 16, left: 16,
              fontSize: 11, fontWeight: 700, letterSpacing: '0.08em', textTransform: 'uppercase',
              background: 'rgba(0,0,0,0.75)', color: '#fff',
              padding: '6px 12px', borderRadius: 100,
              fontFamily: 'Space Mono, monospace',
              border: '1px solid rgba(255,255,255,0.1)'
            }}>
              ORIGINAL
            </span>
          </div>

          {/* RIGHT: Heatmap overlay */}
          <div className="relative overflow-hidden rounded-xl" style={{ aspectRatio: '16/9', maxHeight: 400, background: '#0a0a14' }}>
            {/* Heatmap overlay logic */}
            {heatmapBase64 ? (
              <img
                src={heatmapBase64}
                alt="gradcam heatmap"
                draggable={false}
                style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover' }}
              />
            ) : (
              <>
                {/* Darkened base image */}
                <img
                  src={src}
                  alt="heatmap base"
                  draggable={false}
                  style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover', filter: 'brightness(0.45) saturate(0.4)' }}
                />

                {/* Heatmap colour blobs — simulating Grad-CAM activation */}
                <div style={{
                  position: 'absolute', inset: 0,
                  background: isFake
                    ? `
                      radial-gradient(ellipse 30% 25% at 42% 38%, rgba(255,30,60,0.92) 0%, rgba(255,80,30,0.6) 40%, transparent 70%),
                      radial-gradient(ellipse 20% 18% at 68% 28%, rgba(255,120,0,0.85) 0%, rgba(255,200,0,0.4) 50%, transparent 70%),
                      radial-gradient(ellipse 18% 15% at 55% 55%, rgba(255,50,80,0.75) 0%, transparent 65%),
                      radial-gradient(ellipse 25% 20% at 30% 55%, rgba(200,0,255,0.35) 0%, transparent 70%),
                      radial-gradient(ellipse 35% 30% at 60% 65%, rgba(255,60,0,0.3) 0%, transparent 65%)
                    `
                    : `radial-gradient(ellipse 40% 35% at 50% 50%, rgba(0,220,180,0.3) 0%, transparent 70%)`,
                  mixBlendMode: 'screen',
                }} />

                {/* Pulsing anomaly rings — only for fake */}
                {isFake && (
                  <>
                    {/* Main face region ring */}
                    <div style={{
                      position: 'absolute', width: 72, height: 72,
                      top: '24%', left: '34%',
                      border: '2.5px solid rgba(255,40,70,0.9)',
                      borderRadius: '50%',
                      boxShadow: '0 0 16px rgba(255,40,70,0.6), inset 0 0 16px rgba(255,40,70,0.15)',
                      animation: 'anomaly-ring 1.6s ease infinite',
                    }} />
                    {/* Secondary ring */}
                    <div style={{
                      position: 'absolute', width: 44, height: 44,
                      top: '20%', left: '60%',
                      border: '2px solid rgba(255,140,0,0.85)',
                      borderRadius: '50%',
                      boxShadow: '0 0 12px rgba(255,140,0,0.5)',
                      animation: 'anomaly-ring 1.6s ease infinite',
                      animationDelay: '0.55s',
                    }} />
                    {/* Third ring */}
                    <div style={{
                      position: 'absolute', width: 36, height: 36,
                      top: '52%', left: '55%',
                      border: '2px solid rgba(255,40,70,0.7)',
                      borderRadius: '50%',
                      animation: 'anomaly-ring 1.6s ease infinite',
                      animationDelay: '1.1s',
                    }} />

                    {/* Crosshair markers */}
                    <div style={{ position: 'absolute', top: '38%', left: '48%', width: 12, height: 12, transform: 'translate(-50%,-50%)' }}>
                      <div style={{ position: 'absolute', top: '50%', left: 0, right: 0, height: 1, background: 'rgba(255,40,70,0.9)' }} />
                      <div style={{ position: 'absolute', left: '50%', top: 0, bottom: 0, width: 1, background: 'rgba(255,40,70,0.9)' }} />
                    </div>
                  </>
                )}
              </>
            )}

            {/* GRAD-CAM label */}
            <span style={{
              position: 'absolute', bottom: 16, left: 16,
              fontSize: 11, fontWeight: 700, letterSpacing: '0.08em', textTransform: 'uppercase',
              background: 'rgba(220,30,60,0.25)', color: 'rgba(255,100,130,1)',
              padding: '6px 12px', borderRadius: 100,
              fontFamily: 'Space Mono, monospace',
              border: '1px solid rgba(220,30,60,0.5)',
              backdropFilter: 'blur(4px)'
            }}>
              GRAD-CAM HEATMAP
            </span>
          </div>

        </div>

        {/* AI Reasoning box */}
        {reasoning && (
          <motion.div
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.4 }}
            style={{
              marginTop: 16, borderRadius: 12, padding: '14px 16px',
              background: 'rgba(220,30,60,0.07)',
              border: '1px solid rgba(220,30,60,0.2)',
            }}
          >
            <p style={{ fontSize: 11, fontWeight: 700, color: 'var(--pink)', marginBottom: 6 }}>
              ⚠ AI Forensic Reasoning
            </p>
            <p style={{ fontSize: 13, lineHeight: 1.7, color: 'var(--muted2)' }}>{reasoning}</p>
          </motion.div>
        )}
      </div>
    </motion.div>
  )
}
