import { createContext, useContext, useState, useCallback, useEffect } from 'react'
import toast from 'react-hot-toast'

const AuthContext = createContext(null)

export const DEMO_USERS = [
  { id: 'u1', email: 'admin@truthlens.ai', password: 'Admin@123', name: 'Admin User', role: 'admin', initials: 'AU' },
  { id: 'u2', email: 'analyst@truthlens.ai', password: 'Analyst@123', name: 'Forensic Analyst', role: 'analyst', initials: 'FA' },
]

export function validateEmail(v) {
  if (!v) return 'Email is required'
  if (!/^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$/.test(v)) return 'Enter a valid email address'
  return null
}
export function validatePassword(v) {
  if (!v) return 'Password is required'
  if (v.length < 6) return 'At least 6 characters required'
  return null
}
export function validateStrongPassword(v) {
  if (!v) return 'Password is required'
  if (v.length < 8) return 'Minimum 8 characters'
  if (!/[A-Z]/.test(v)) return 'Need at least one uppercase letter'
  if (!/[0-9]/.test(v)) return 'Need at least one number'
  if (!/[^A-Za-z0-9]/.test(v)) return 'Need at least one special character'
  return null
}
export function validateName(v) {
  if (!v?.trim()) return 'Full name is required'
  if (v.trim().length < 2) return 'Name must be at least 2 characters'
  if (!/^[a-zA-Z\s'-]+$/.test(v)) return 'Name contains invalid characters'
  return null
}
export function passwordStrength(v) {
  if (!v) return { score: 0, label: '', color: '' }
  let s = 0
  if (v.length >= 8) s++
  if (v.length >= 12) s++
  if (/[A-Z]/.test(v)) s++
  if (/[0-9]/.test(v)) s++
  if (/[^A-Za-z0-9]/.test(v)) s++
  const levels = [
    { label: 'Very Weak', color: '#FF4D6A' },
    { label: 'Weak', color: '#FF4D6A' },
    { label: 'Fair', color: '#FFB347' },
    { label: 'Good', color: '#B8FF00' },
    { label: 'Strong', color: '#B8FF00' },
  ]
  return { score: s, ...levels[Math.min(s, 4)] }
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    try { const s = sessionStorage.getItem('tl_user'); if (s) setUser(JSON.parse(s)) } catch {}
    setLoading(false)
  }, [])

  const persist = (u) => {
    setUser(u)
    u ? sessionStorage.setItem('tl_user', JSON.stringify(u)) : sessionStorage.removeItem('tl_user')
  }

  const login = useCallback(async (email, password) => {
    const ee = validateEmail(email); if (ee) return { ok: false, field: 'email', message: ee }
    const pe = validatePassword(password); if (pe) return { ok: false, field: 'password', message: pe }
    try {
      const res = await fetch('http://127.0.0.1:8000/api/v1/auth/login', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password })
      })
      if (res.ok) { const d = await res.json(); persist({ ...d, email }); toast.success(`Welcome back, ${d.name || email.split('@')[0]}!`); return { ok: true } }
    } catch {}
    const demo = DEMO_USERS.find(u => u.email.toLowerCase() === email.toLowerCase() && u.password === password)
    if (demo) { const { password: _, ...safe } = demo; persist(safe); toast.success(`Welcome back, ${safe.name}!`); return { ok: true } }
    return { ok: false, field: 'password', message: 'Invalid email or password' }
  }, [])

  const register = useCallback(async (name, email, password) => {
    const ne = validateName(name); if (ne) return { ok: false, field: 'name', message: ne }
    const ee = validateEmail(email); if (ee) return { ok: false, field: 'email', message: ee }
    const pe = validateStrongPassword(password); if (pe) return { ok: false, field: 'password', message: pe }
    if (DEMO_USERS.some(u => u.email.toLowerCase() === email.toLowerCase()))
      return { ok: false, field: 'email', message: 'Email already registered' }
    const newUser = { id: `u_${Date.now()}`, name, email, role: 'analyst', initials: name.charAt(0).toUpperCase() }
    persist(newUser); toast.success(`Account created! Welcome, ${name}!`); return { ok: true }
  }, [])

  const logout = useCallback(() => { persist(null); toast('Signed out', { icon: '👋' }) }, [])

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout, isAuthenticated: !!user }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be inside AuthProvider')
  return ctx
}
