// ─────────────────────────────────────────────
// ImageDetection.jsx
// ─────────────────────────────────────────────
import { motion, AnimatePresence } from 'framer-motion'
import { X, Zap } from 'lucide-react'
import PageWrapper from '../components/layout/PageWrapper'
import UploadZone from '../components/ui/UploadZone'
import AnalysisSteps from '../components/analysis/AnalysisSteps'
import ImageResultCard from '../components/analysis/ImageResultCard'
import ForensicIndicators from '../components/analysis/ForensicIndicators'
import HeatmapViewer from '../components/analysis/HeatmapViewer'
import { useImageAnalysis } from '../hooks/useAnalysis'
import { addEntry } from '../hooks/useHistory'

export function ImageDetection() {
  const { file, preview, step, result, loading, load, analyze, reset, STEPS } = useImageAnalysis()
  const isFake = result?.verdict === 'FAKE'

  const run = async () => {
    await analyze()
  }

  return (
    <PageWrapper>
      <div className="max-w-6xl mx-auto px-6 py-12">
        <div className="mb-8">
          <span className="inline-block text-[11px] font-bold uppercase tracking-widest px-3 py-1 rounded-full mb-3" style={{ background:'rgba(0,229,255,0.08)', border:'1px solid rgba(0,229,255,0.2)', color:'var(--cyan)' }}>Image Detection</span>
          <h2 className="font-display font-bold tracking-tight" style={{ fontSize:'clamp(1.8rem,3.5vw,2.4rem)', color:'var(--ice)', letterSpacing:'-1px' }}>Deepfake Image Analyzer</h2>
          <p className="mt-1" style={{ color:'var(--muted2)' }}>Upload any image for instant forensic analysis — results in under 3 seconds</p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
          {/* Upload / Preview */}
          <div className="space-y-4">
            {!preview ? (
              <UploadZone accept="image/*" onFiles={load} icon="📷" title="Drop image here" subtitle="PNG · JPG · WEBP · TIFF · BMP" formats={['.jpg','.png','.webp','.tiff']}/>
            ) : (
              <motion.div initial={{ opacity:0 }} animate={{ opacity:1 }} className="space-y-4">
                <div className="card p-2">
                  <div className="relative rounded-xl overflow-hidden">
                    <img src={preview} alt="Upload" className="w-full object-cover rounded-xl" style={{ maxHeight:360 }}/>
                    {loading && <div className="scan-line"/>}
                    {result && (
                      <div className="absolute top-3 right-3 px-3 py-1 rounded-full text-xs font-bold font-mono" style={{ background: isFake?'rgba(255,45,120,0.9)':'rgba(0,229,255,0.9)', color:isFake?'#fff':'#000' }}>
                        {isFake ? '⚠ SYNTHETIC' : '✓ AUTHENTIC'}
                      </div>
                    )}
                  </div>
                </div>
                <div className="flex gap-3">
                  <button onClick={run} disabled={loading||!!result} className="btn btn-acid flex-1 py-3 text-sm justify-center" style={{ opacity:loading||result?0.6:1, cursor:loading||result?'not-allowed':'pointer' }}>
                    <Zap size={14}/>{result ? 'Complete' : 'Analyze Now'}
                  </button>
                  <button onClick={reset} className="btn btn-ghost py-3 px-4"><X size={15}/></button>
                </div>
                {result && <button onClick={reset} className="btn btn-outline w-full py-2.5 text-sm justify-center">↑ Upload New Image</button>}
              </motion.div>
            )}
          </div>

          {/* Results panel */}
          <div>
            <AnimatePresence mode="wait">
              {!file && (
                <motion.div key="empty" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}
                  className="card p-12 text-center" style={{ background:'var(--obsidian3)' }}>
                  <div className="text-5xl mb-3 opacity-20">🔍</div>
                  <p className="text-sm" style={{ color:'var(--muted)' }}>Upload an image to begin<br/>forensic analysis</p>
                </motion.div>
              )}
              {loading && step >= 0 && (
                <motion.div key="loading" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}>
                  <AnalysisSteps steps={STEPS} currentStep={step}/>
                </motion.div>
              )}
              {result && (
                <motion.div key="result" initial={{ opacity:0 }} animate={{ opacity:1 }}>
                  <ImageResultCard result={result}/>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* Extended results */}
        <AnimatePresence>
          {result && (
            <motion.div initial={{ opacity:0, y:20 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.2 }} className="mt-8 space-y-8">
              <ForensicIndicators data={result.forensics}/>
              <HeatmapViewer src={preview} reasoning={result.reasoning} isFake={isFake} heatmapBase64={result.xai?.heatmap}/>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </PageWrapper>
  )
}
