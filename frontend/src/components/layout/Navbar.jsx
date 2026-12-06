import { useState, useEffect, useRef } from 'react'
import { NavLink, useNavigate } from 'react-router-dom'
import { Menu, X, ChevronDown, LogOut, User, Scan, Sun, Moon } from 'lucide-react'
import { motion, AnimatePresence } from 'framer-motion'
import { useAuth } from '../../context/AuthContext'

const LINKS = [
  { to: '/',       label: 'Home',    end: true },
  { to: '/image',  label: 'Image'             },
  { to: '/video',  label: 'Video'             },
  { to: '/batch',  label: 'Batch'             },
  { to: '/reports',label: 'Reports'           },
  { to: '/about',  label: 'About'             },
]

function UserDropdown({ user, logout }) {
  const [open, setOpen] = useState(false)
  const ref = useRef(null)

  useEffect(() => {
    const h = e => { if (ref.current && !ref.current.contains(e.target)) setOpen(false) }
    document.addEventListener('mousedown', h)
    return () => document.removeEventListener('mousedown', h)
  }, [])

  return (
    <div className="relative" ref={ref}>
      <button
        onClick={() => setOpen(o => !o)}
        style={{
          display: 'flex', alignItems: 'center', gap: 10,
          padding: '7px 14px', borderRadius: 10,
          background: 'rgba(255,255,255,0.04)',
          border: '1px solid rgba(255,255,255,0.09)',
          cursor: 'pointer', transition: 'all 0.2s',
        }}
        onMouseEnter={e => { e.currentTarget.style.borderColor = 'rgba(0,229,255,0.25)'; e.currentTarget.style.background = 'rgba(0,229,255,0.06)' }}
        onMouseLeave={e => { e.currentTarget.style.borderColor = 'rgba(255,255,255,0.09)'; e.currentTarget.style.background = 'rgba(255,255,255,0.04)' }}
      >
        {/* Avatar circle */}
        <div style={{
          width: 28, height: 28, borderRadius: 8,
          background: 'linear-gradient(135deg, var(--cyan), var(--purple))',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: 11, fontWeight: 700, color: '#000', flexShrink: 0,
          fontFamily: 'Syne, sans-serif',
        }}>
          {user.initials || user.name?.charAt(0).toUpperCase() || '?'}
        </div>
        <div style={{ textAlign: 'left' }} className="hide-mobile">
          <p style={{ fontSize: 12, fontWeight: 600, color: 'var(--text)', lineHeight: 1.2 }}>{user.name}</p>
          <p style={{ fontSize: 10, color: 'var(--text3)', textTransform: 'capitalize', marginTop: 1 }}>{user.role}</p>
        </div>
        <ChevronDown size={12} style={{ color: 'var(--text3)', transition: 'transform 0.2s', transform: open ? 'rotate(180deg)' : 'none' }} />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: 8, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 4, scale: 0.97 }}
            transition={{ duration: 0.15 }}
            style={{
              position: 'absolute', right: 0, top: 'calc(100% + 8px)',
              width: 220, borderRadius: 14,
              background: 'var(--bg4)',
              border: '1px solid rgba(255,255,255,0.09)',
              boxShadow: '0 20px 60px rgba(0,0,0,0.7)',
              overflow: 'hidden', zIndex: 60,
            }}
          >
            {/* User info */}
            <div style={{ padding: '14px 16px', borderBottom: '1px solid rgba(255,255,255,0.06)' }}>
              <p style={{ fontSize: 13, fontWeight: 600, color: 'var(--text)' }}>{user.name}</p>
              <p style={{ fontSize: 11, color: 'var(--text3)', marginTop: 2, wordBreak: 'break-all' }}>{user.email}</p>
              <span style={{
                display: 'inline-block', marginTop: 6,
                fontSize: 10, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em',
                padding: '2px 8px', borderRadius: 100,
                background: 'rgba(0,229,255,0.1)', color: 'var(--cyan)',
                fontFamily: 'Space Mono, monospace',
              }}>
                {user.role}
              </span>
            </div>

            {/* Menu items */}
            <div style={{ padding: '6px' }}>
              {[{ icon: <User size={13} />, label: 'Profile Settings' }].map(item => (
                <button key={item.label} style={{
                  width: '100%', display: 'flex', alignItems: 'center', gap: 10,
                  padding: '10px 12px', borderRadius: 8, border: 'none', cursor: 'pointer',
                  background: 'transparent', color: 'var(--text2)', fontSize: 13,
                  fontFamily: 'DM Sans, sans-serif', textAlign: 'left', transition: 'all 0.15s',
                }}
                  onMouseEnter={e => { e.currentTarget.style.background = 'rgba(255,255,255,0.05)'; e.currentTarget.style.color = 'var(--text)' }}
                  onMouseLeave={e => { e.currentTarget.style.background = 'transparent'; e.currentTarget.style.color = 'var(--text2)' }}
                >
                  {item.icon} {item.label}
                </button>
              ))}
            </div>

            {/* Sign out */}
            <div style={{ padding: '6px', borderTop: '1px solid rgba(255,255,255,0.06)' }}>
              <button
                onClick={() => { setOpen(false); logout() }}
                style={{
                  width: '100%', display: 'flex', alignItems: 'center', gap: 10,
                  padding: '10px 12px', borderRadius: 8, border: 'none', cursor: 'pointer',
                  background: 'transparent', color: 'var(--pink)', fontSize: 13,
                  fontFamily: 'DM Sans, sans-serif', textAlign: 'left', transition: 'all 0.15s',
                }}
                onMouseEnter={e => e.currentTarget.style.background = 'rgba(255,45,120,0.09)'}
                onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
              >
                <LogOut size={13} /> Sign Out
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export default function Navbar() {
  const [scrolled, setScrolled] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [theme, setTheme] = useState('dark')
  const navigate = useNavigate()
  const { user, isAuthenticated, logout } = useAuth()

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  useEffect(() => {
    const h = () => setScrolled(window.scrollY > 24)
    window.addEventListener('scroll', h)
    return () => window.removeEventListener('scroll', h)
  }, [])

  return (
    <>
      {/* ── MAIN NAV BAR ── */}
      <nav style={{
        position: 'fixed', top: 0, left: 0, right: 0, zIndex: 50,
        height: 64,
        display: 'flex', alignItems: 'center',
        padding: '0 32px',
        backdropFilter: 'blur(24px)',
        WebkitBackdropFilter: 'blur(24px)',
        background: scrolled ? 'rgba(6,8,15,0.96)' : 'rgba(6,8,15,0.75)',
        borderBottom: `1px solid ${scrolled ? 'rgba(0,229,255,0.09)' : 'rgba(255,255,255,0.05)'}`,
        transition: 'all 0.3s',
      }}>
        {/* Logo */}
        <button
          onClick={() => navigate('/')}
          style={{
            display: 'flex', alignItems: 'center', gap: 10,
            background: 'none', border: 'none', cursor: 'pointer', flexShrink: 0,
          }}
        >
          <div style={{
            width: 30, height: 30, borderRadius: 8,
            background: 'linear-gradient(135deg, var(--cyan) 0%, var(--purple) 100%)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            boxShadow: '0 0 14px rgba(0,229,255,0.35)',
          }}>
            <Scan size={15} color="#000" strokeWidth={2.5} />
          </div>
          <span style={{
            fontFamily: 'Syne, sans-serif', fontWeight: 700, fontSize: 17,
            color: 'var(--text)', letterSpacing: '-0.3px',
          }}>
            Truth<span style={{ color: 'var(--cyan)' }}>Lens</span>
          </span>
        </button>

        {/* ── DESKTOP LINKS — wider gaps ── */}
        <div className="hide-mobile" style={{
          display: 'flex', alignItems: 'center',
          gap: 36,          /* ← increased from 4px padding to 36px gap */
          marginLeft: 48,   /* ← breathing room from logo */
          flex: 1,
        }}>
          {LINKS.map(l => (
            <NavLink
              key={l.to}
              to={l.to}
              end={l.end}
              style={({ isActive }) => ({
                fontFamily: 'DM Sans, sans-serif',
                fontSize: 14,
                fontWeight: 500,
                color: isActive ? 'var(--cyan)' : 'var(--text2)',
                textDecoration: 'none',
                position: 'relative',
                padding: '4px 0',
                transition: 'color 0.2s',
                whiteSpace: 'nowrap',
              })}
            >
              {({ isActive }) => (
                <>
                  {l.label}
                  {isActive && (
                    <span style={{
                      position: 'absolute', bottom: -3, left: 0, right: 0,
                      height: 1.5, background: 'var(--cyan)',
                      borderRadius: 1, boxShadow: '0 0 6px var(--cyan)',
                    }} />
                  )}
                </>
              )}
            </NavLink>
          ))}
        </div>

        {/* Right side */}
        <div className="hide-mobile" style={{ display: 'flex', alignItems: 'center', gap: 16, marginLeft: 'auto' }}>
          {/* Theme Toggle */}
          <button 
            onClick={() => setTheme(t => t === 'dark' ? 'light' : 'dark')}
            style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text2)', display: 'flex' }}
            title="Toggle theme"
          >
            {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
          </button>
          
          {isAuthenticated && user
            ? <UserDropdown user={user} logout={logout} />
            : (
              <button onClick={() => navigate('/login')} className="btn btn-acid" style={{ fontSize: 13, padding: '9px 20px' }}>
                Sign In →
              </button>
            )
          }
        </div>

        {/* Hamburger */}
        <button
          className="show-mobile"
          onClick={() => setMobileOpen(o => !o)}
          style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text2)', marginLeft: 'auto' }}
        >
          {mobileOpen ? <X size={22} /> : <Menu size={22} />}
        </button>
      </nav>

      {/* ── MOBILE MENU ── */}
      <AnimatePresence>
        {mobileOpen && (
          <motion.div
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            transition={{ duration: 0.2 }}
            style={{
              position: 'fixed', top: 64, left: 0, right: 0, zIndex: 40,
              background: 'rgba(6,8,15,0.98)',
              backdropFilter: 'blur(24px)',
              borderBottom: '1px solid rgba(255,255,255,0.07)',
              display: 'flex', flexDirection: 'column', padding: '8px 0',
            }}
          >
            {LINKS.map(l => (
              <NavLink
                key={l.to} to={l.to} end={l.end}
                onClick={() => setMobileOpen(false)}
                style={({ isActive }) => ({
                  padding: '13px 24px', fontSize: 15, fontWeight: 500,
                  color: isActive ? 'var(--cyan)' : 'var(--text2)',
                  textDecoration: 'none',
                  background: isActive ? 'rgba(0,229,255,0.05)' : 'transparent',
                  transition: 'all 0.15s',
                })}
              >
                {l.label}
              </NavLink>
            ))}
            <div style={{ padding: '12px 24px 8px', borderTop: '1px solid rgba(255,255,255,0.06)', marginTop: 4 }}>
              {isAuthenticated
                ? (
                  <button onClick={() => { logout(); setMobileOpen(false) }} style={{
                    display: 'flex', alignItems: 'center', gap: 8,
                    fontSize: 14, color: 'var(--pink)', background: 'none', border: 'none',
                    cursor: 'pointer', fontFamily: 'DM Sans, sans-serif',
                  }}>
                    <LogOut size={14} /> Sign Out
                  </button>
                )
                : (
                  <button onClick={() => { navigate('/login'); setMobileOpen(false) }} className="btn btn-acid" style={{ width: '100%', justifyContent: 'center', padding: '12px' }}>
                    Sign In
                  </button>
                )
              }
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}
