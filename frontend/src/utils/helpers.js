export const fmt = {
  time: (ms) => ms < 1000 ? `${Math.round(ms)}ms` : `${(ms/1000).toFixed(1)}s`,
  conf: (n) => `${parseFloat(n).toFixed(1)}%`,
  num: (n) => n.toLocaleString(),
  truncate: (s, n=30) => s.length > n ? s.slice(0,n)+'…' : s,
}

export function fileToURL(file) {
  return new Promise((res, rej) => {
    const r = new FileReader()
    r.onload = e => res(e.target.result)
    r.onerror = rej
    r.readAsDataURL(file)
  })
}

export function downloadJSON(data, name='truthlens-report.json') {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  URL.revokeObjectURL(a.href)
}

export function uid() {
  return `id_${Date.now()}_${Math.random().toString(36).slice(2,7)}`
}

export function animCount(set, target, duration=1800, suffix='') {
  const steps = 60
  const inc = target / steps
  let cur = 0
  const t = setInterval(() => {
    cur += inc
    if (cur >= target) { cur = target; clearInterval(t) }
    const isFloat = String(target).includes('.')
    set((isFloat ? cur.toFixed(1) : Math.floor(cur)) + suffix)
  }, duration / steps)
  return () => clearInterval(t)
}
