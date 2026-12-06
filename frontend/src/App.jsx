import { Routes, Route, useLocation } from 'react-router-dom'
import { AnimatePresence } from 'framer-motion'
import { Toaster } from 'react-hot-toast'
import { AuthProvider } from './context/AuthContext'
import ProtectedRoute from './components/auth/ProtectedRoute'
import Navbar from './components/layout/Navbar'
import ParticleCanvas from './components/effects/ParticleCanvas'
import LoginPage from './pages/LoginPage'
import Home from './pages/Home'
import { ImageDetection } from './pages/ImageDetection'
import VideoDetection from './pages/VideoDetection'
import BatchAnalysis from './pages/BatchAnalysis'
import Reports from './pages/Reports'
import About from './pages/About'

function Shell() {
  const location = useLocation()
  const isLogin = location.pathname === '/login'

  return (
    <div style={{ minHeight: '100vh', background: 'var(--obsidian)' }}>
      {/* Backgrounds — hidden on login page (it has its own) */}
      {!isLogin && (
        <>
          <div className="mesh-bg" />
          <div className="grid-lines" />
          <ParticleCanvas />
        </>
      )}

      {/* Navbar — hidden on login page */}
      {!isLogin && <Navbar />}

      {/* Toast notifications */}
      <Toaster
        position="bottom-right"
        toastOptions={{
          style: {
            background: 'var(--obsidian4)',
            color: 'var(--ice)',
            border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: '12px',
            fontFamily: '"DM Sans", sans-serif',
            fontSize: '13px',
            boxShadow: '0 16px 48px rgba(0,0,0,0.5)',
          },
          success: {
            iconTheme: { primary: '#B8FF00', secondary: '#000' },
            style: { borderColor: 'rgba(184,255,0,0.2)' },
          },
          error: {
            iconTheme: { primary: '#FF4D6A', secondary: '#fff' },
            style: { borderColor: 'rgba(255,77,106,0.2)' },
          },
        }}
      />

      <AnimatePresence mode="wait">
        <Routes location={location} key={location.pathname}>
          {/* Public route */}
          <Route path="/login" element={<LoginPage />} />

          {/* Protected routes */}
          <Route path="/" element={<ProtectedRoute><Home /></ProtectedRoute>} />
          <Route path="/image" element={<ProtectedRoute><ImageDetection /></ProtectedRoute>} />
          <Route path="/video" element={<ProtectedRoute><VideoDetection /></ProtectedRoute>} />
          <Route path="/batch" element={<ProtectedRoute><BatchAnalysis /></ProtectedRoute>} />
          <Route path="/reports" element={<ProtectedRoute><Reports /></ProtectedRoute>} />
          <Route path="/about" element={<ProtectedRoute><About /></ProtectedRoute>} />
        </Routes>
      </AnimatePresence>
    </div>
  )
}

export default function App() {
  return (
    <AuthProvider>
      <Shell />
    </AuthProvider>
  )
}
