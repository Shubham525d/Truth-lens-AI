import { useState, useCallback } from 'react'

let _h = []
let _listeners = []
const notify = () => _listeners.forEach(fn => fn([..._h]))

export function addEntry(e) {
  _h.unshift({ ...e, id: Date.now(), ts: new Date().toLocaleTimeString([], { hour:'2-digit', minute:'2-digit' }), date: new Date().toLocaleDateString() })
  notify()
}
export function clearStore() { _h = []; notify() }

export function useHistory() {
  const [history, setHistory] = useState([..._h])

  useState(() => {
    _listeners.push(setHistory)
    return () => { _listeners = _listeners.filter(l => l !== setHistory) }
  })

  const clear = useCallback(() => { clearStore(); setHistory([]) }, [])
  const stats = {
    total: history.length,
    fakes: history.filter(h => h.verdict === 'FAKE').length,
    reals: history.filter(h => h.verdict === 'REAL').length,
  }
  return { history, stats, clear }
}
