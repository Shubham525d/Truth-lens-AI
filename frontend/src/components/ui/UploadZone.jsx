import { useRef, useState } from 'react'
import { motion } from 'framer-motion'
import { UploadCloud } from 'lucide-react'

export default function UploadZone({ accept='image/*', multiple=false, onFiles, icon='📷', title, subtitle, formats=[], disabled=false }) {
  const ref = useRef(null)
  const [dragging, setDragging] = useState(false)

  const handle = (files) => { if (!disabled && files?.length) onFiles(multiple ? files : files[0]) }
  const onDrop = e => { e.preventDefault(); setDragging(false); handle(e.dataTransfer.files) }
  const onChange = e => { handle(e.target.files); e.target.value = '' }

  return (
    <motion.div
      onClick={() => !disabled && ref.current?.click()}
      onDragOver={e => { e.preventDefault(); !disabled && setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      whileHover={!disabled ? { scale: 1.005 } : {}}
      className={`upload-zone p-10 text-center select-none transition-all duration-300 ${dragging ? 'drag-over' : ''} ${disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}`}
    >
      <input ref={ref} type="file" accept={accept} multiple={multiple} onChange={onChange} className="hidden" disabled={disabled}/>

      {/* Animated icon */}
      <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl mb-5 text-3xl animate-float"
        style={{ background: 'rgba(184,255,0,0.07)', border: '1px solid rgba(184,255,0,0.15)' }}>
        {icon}
      </div>

      <h3 className="font-display font-semibold text-base mb-1.5" style={{ color: 'var(--ice)' }}>{title}</h3>
      <p className="text-sm mb-4" style={{ color: 'var(--muted)' }}>{subtitle}</p>

      {formats.length > 0 && (
        <div className="flex gap-2 justify-center flex-wrap">
          {formats.map(f => (
            <span key={f} className="font-mono text-[11px] px-2.5 py-0.5 rounded-full"
              style={{ background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.08)', color: 'var(--muted)' }}>
              {f}
            </span>
          ))}
        </div>
      )}

      {dragging && (
        <motion.p initial={{ opacity:0 }} animate={{ opacity:1 }} className="mt-4 text-sm font-semibold" style={{ color:'var(--acid)' }}>
          ↓ Drop to upload
        </motion.p>
      )}
    </motion.div>
  )
}
