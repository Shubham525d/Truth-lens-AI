const BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1'

async function req(method, path, body, isForm = false) {
  const opts = { method, headers: {} }
  if (body) { if (isForm) opts.body = body; else { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body) } }
  const res = await fetch(BASE + path, opts)
  if (!res.ok) throw new Error((await res.json())?.detail || 'API error')
  return res.json()
}

export const api = {
  predictImage: (file) => { const f = new FormData(); f.append('file', file); return req('POST', '/predict', f, true) },
  predictVideo: (file) => { const f = new FormData(); f.append('file', file); return req('POST', '/predict-video', f, true) },
  analyze: (file) => { const f = new FormData(); f.append('file', file); return req('POST', '/analyze', f, true) },
  getResults: (id) => req('GET', `/results/${id}`),
  getHeatmap: (id) => fetch(BASE + `/forensics/${id}/heatmap`).then(r => r.blob()),
}

export async function pollResults(jobId, max = 30, ms = 2000) {
  for (let i = 0; i < max; i++) {
    const r = await api.getResults(jobId)
    if (r.status === 'completed' || r.verdict) return r
    if (r.status === 'failed') throw new Error('Analysis failed')
    await new Promise(r => setTimeout(r, ms))
  }
  throw new Error('Timed out')
}
