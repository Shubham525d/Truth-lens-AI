import { useState, useCallback } from 'react'
import toast from 'react-hot-toast'
import { mockImage, mockVideo, DEMO_BATCH } from '../utils/mockData'
import { uid } from '../utils/helpers'

export function useBatch() {
  const [items, setItems] = useState(DEMO_BATCH)
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState('')
  const [sortKey, setSortKey] = useState('name')
  const [sortDir, setSortDir] = useState('asc')

  const add = useCallback((files) => {
    const arr = Array.from(files)
    const newItems = arr.map(f => ({
      id: uid(), name: f.name, file: f,
      type: f.type.startsWith('video') ? 'Video' : 'Image',
      verdict: null, confidence: null, processingTime: null, status: 'queued'
    }))
    setItems(p => [...p, ...newItems])
    toast(`${arr.length} file${arr.length>1?'s':''} queued`, { icon: '📁' })
    newItems.forEach(item => {
      const delay = 1000 + Math.random() * 2000
      setTimeout(() => {
        setItems(p => p.map(i => i.id === item.id ? { ...i, status: 'processing' } : i))
        setTimeout(() => {
          const start = Date.now()
          const res = item.type === 'Video' ? mockVideo() : mockImage()
          setItems(p => p.map(i => i.id === item.id ? {
            ...i, verdict: res.verdict.toLowerCase(),
            confidence: Math.round(res.confidence),
            processingTime: Date.now() - start + Math.floor(Math.random()*2000),
            status: 'done'
          } : i))
        }, 2000 + Math.random() * 2000)
      }, delay)
    })
  }, [])

  const sort = useCallback((key) => {
    setSortDir(d => sortKey === key ? (d === 'asc' ? 'desc' : 'asc') : 'asc')
    setSortKey(key)
  }, [sortKey])

  const clear = useCallback(() => { setItems([]); toast('Queue cleared', { icon: '🗑️' }) }, [])

  const filtered = items
    .filter(i => {
      const q = search.toLowerCase()
      const ms = !q || i.name.toLowerCase().includes(q)
      const mf = !filter || (filter === 'fake' && i.verdict === 'fake') ||
        (filter === 'real' && i.verdict === 'real') ||
        (filter === 'processing' && i.status === 'processing') ||
        (filter === 'queued' && i.status === 'queued')
      return ms && mf
    })
    .sort((a, b) => {
      const v1 = a[sortKey] ?? ''; const v2 = b[sortKey] ?? ''
      const c = String(v1).localeCompare(String(v2), undefined, { numeric: true })
      return sortDir === 'asc' ? c : -c
    })

  const stats = {
    total: items.filter(i => i.status === 'done').length,
    fakes: items.filter(i => i.verdict === 'fake').length,
    reals: items.filter(i => i.verdict === 'real').length,
    pending: items.filter(i => i.status !== 'done').length,
  }

  return { items: filtered, allItems: items, stats, search, setSearch, filter, setFilter, sortKey, sortDir, sort, add, clear }
}
