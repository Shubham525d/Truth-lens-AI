import { useEffect, useRef } from 'react'

export default function ParticleCanvas() {
  const ref = useRef(null)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const ctx = c.getContext('2d')
    let id
    const pts = []
    const resize = () => { c.width = window.innerWidth; c.height = window.innerHeight }
    resize()
    for (let i = 0; i < 55; i++) pts.push({
      x: Math.random() * c.width, y: Math.random() * c.height,
      vx: (Math.random() - 0.5) * 0.25, vy: (Math.random() - 0.5) * 0.25,
      r: Math.random() * 1.2 + 0.3, a: Math.random() * 0.25 + 0.05,
    })
    const draw = () => {
      ctx.clearRect(0, 0, c.width, c.height)
      pts.forEach((p, i) => {
        p.x += p.vx; p.y += p.vy
        if (p.x < 0 || p.x > c.width) p.vx *= -1
        if (p.y < 0 || p.y > c.height) p.vy *= -1
        ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2)
        ctx.fillStyle = `rgba(184,255,0,${p.a})`; ctx.fill()
        pts.slice(i + 1).forEach(q => {
          const d = Math.hypot(p.x - q.x, p.y - q.y)
          if (d < 110) {
            ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y)
            ctx.strokeStyle = `rgba(184,255,0,${0.05 * (1 - d / 110)})`
            ctx.lineWidth = 0.5; ctx.stroke()
          }
        })
      })
      id = requestAnimationFrame(draw)
    }
    draw()
    const onResize = () => { resize() }
    window.addEventListener('resize', onResize)
    return () => { cancelAnimationFrame(id); window.removeEventListener('resize', onResize) }
  }, [])
  return <canvas ref={ref} className="fixed inset-0 z-0 pointer-events-none" aria-hidden/>
}
