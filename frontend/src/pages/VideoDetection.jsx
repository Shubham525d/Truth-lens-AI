import { motion, AnimatePresence } from 'framer-motion'
import { X, Zap } from 'lucide-react'
import PageWrapper from '../components/layout/PageWrapper'
import UploadZone from '../components/ui/UploadZone'
import AnalysisSteps from '../components/analysis/AnalysisSteps'
import VideoResultCard from '../components/analysis/VideoResultCard'
import { FrameChart, TemporalTimeline } from '../components/charts/VideoCharts'
import { useVideoAnalysis } from '../hooks/useAnalysis'

export default function VideoDetection() {
  const { file, previewURL, step, result, loading, load, analyze, reset, STEPS } = useVideoAnalysis()
  const isFake = result?.verdict === 'FAKE'

  return (
    <PageWrapper>
      <div className="max-w-6xl mx-auto px-6 py-12">
        <div className="mb-8">
          <span className="inline-block text-[11px] font-bold uppercase tracking-widest px-3 py-1 rounded-full mb-3"
            style={{ background:'rgba(0,229,255,0.08)', border:'1px solid rgba(0,229,255,0.2)', color:'var(--cyan)' }}>
            Video Detection
          </span>
          <h2 className="font-display font-bold tracking-tight"
            style={{ fontSize:'clamp(1.8rem,3.5vw,2.4rem)', color:'var(--ice)', letterSpacing:'-1px' }}>
            Deepfake Video Analyzer
          </h2>
          <p className="mt-1" style={{ color:'var(--muted2)' }}>
            Frame-by-frame temporal analysis with anomaly detection timeline
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
          {/* Upload / Preview */}
          <div className="space-y-4">
            {!previewURL ? (
              <UploadZone
                accept="video/*"
                onFiles={load}
                icon="🎬"
                title="Drop video here"
                subtitle="MP4 · MOV · AVI · WebM up to 500MB"
                formats={['.mp4', '.mov', '.avi', '.webm']}
              />
            ) : (
              <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-4">
                <div className="card p-2">
                  <video src={previewURL} controls className="w-full rounded-xl" style={{ maxHeight: 320 }} />
                </div>
                <div className="flex gap-3">
                  <button
                    onClick={analyze}
                    disabled={loading || !!result}
                    className="btn btn-acid flex-1 py-3 text-sm justify-center"
                    style={{ opacity: loading || result ? 0.6 : 1, cursor: loading || result ? 'not-allowed' : 'pointer' }}
                  >
                    <Zap size={14} />{result ? 'Complete' : 'Analyze Video'}
                  </button>
                  <button onClick={reset} className="btn btn-ghost py-3 px-4"><X size={15} /></button>
                </div>
                {result && (
                  <button onClick={reset} className="btn btn-outline w-full py-2.5 text-sm justify-center">
                    ↑ Upload New Video
                  </button>
                )}
              </motion.div>
            )}
          </div>

          {/* Results */}
          <div>
            <AnimatePresence mode="wait">
              {!file && (
                <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                  className="card p-12 text-center" style={{ background: 'var(--obsidian3)' }}>
                  <div className="text-5xl mb-3 opacity-20">🎞️</div>
                  <p className="text-sm" style={{ color: 'var(--muted)' }}>Upload a video to begin<br />temporal analysis</p>
                </motion.div>
              )}
              {loading && step >= 0 && (
                <motion.div key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <AnalysisSteps steps={STEPS} currentStep={step} title="Processing video…" />
                </motion.div>
              )}
              {result && (
                <motion.div key="result" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
                  <VideoResultCard result={result} />
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* Charts */}
        <AnimatePresence>
          {result && (
            <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}
              className="mt-8 grid grid-cols-1 lg:grid-cols-2 gap-6">
              <FrameChart frames={result.frames || []} />
              <TemporalTimeline
                segments={result.segments || []}
                duration={result.duration}
                timestamps={result.timestamps || []}
              />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </PageWrapper>
  )
}
