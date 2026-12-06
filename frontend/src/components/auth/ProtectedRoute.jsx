import { Navigate, useLocation } from 'react-router-dom'
import { useAuth } from '../../context/AuthContext'

export default function ProtectedRoute({ children }) {
  const { isAuthenticated, loading } = useAuth()
  const location = useLocation()

  if (loading) return (
    <div className="min-h-screen flex items-center justify-center" style={{ background: 'var(--obsidian)' }}>
      <div className="flex flex-col items-center gap-4">
        <div className="w-10 h-10 rounded-xl flex items-center justify-center font-display font-bold text-black animate-pulse" style={{ background: 'var(--cyan)' }}>TL</div>
        <div className="w-5 h-5 rounded-full border-2 animate-spin" style={{ borderColor: 'var(--cyan)', borderTopColor: 'transparent' }}/>
      </div>
    </div>
  )

  if (!isAuthenticated) return <Navigate to="/login" state={{ from: location }} replace/>
  return children
}
