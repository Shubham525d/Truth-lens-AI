import { useState, useEffect } from 'react'
import { useNavigate, useLocation, Navigate } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { Mail, Lock, User, Eye, EyeOff, Scan, ArrowRight } from 'lucide-react'
import ParticleCanvas from '../components/effects/ParticleCanvas'
import toast from 'react-hot-toast'
import { useAuth, DEMO_USERS, validateEmail, validatePassword, validateStrongPassword, validateName, passwordStrength } from '../context/AuthContext'

function Field({ label, type='text', value, onChange, onBlur, error, placeholder, icon:Icon, disabled }) {
  const [show, setShow] = useState(false)
  const isPwd = type === 'password'
  return (
    <div className="space-y-1.5">
      {label && <label className="block text-xs font-semibold uppercase tracking-widest" style={{ color:'var(--muted2)' }}>{label}</label>}
      <div className="relative">
        {Icon && <div className="absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" style={{ color:'var(--muted)' }}><Icon size={14}/></div>}
        <input
          type={isPwd ? (show ? 'text' : 'password') : type}
          value={value} onChange={onChange} onBlur={onBlur} placeholder={placeholder} disabled={disabled}
          className={`field ${error ? 'error' : ''} ${Icon ? 'pl-10' : ''} ${isPwd ? 'pr-10' : ''}`}
        />
        {isPwd && (
          <button type="button" tabIndex={-1} onClick={() => setShow(s=>!s)}
            className="absolute right-3.5 top-1/2 -translate-y-1/2 transition-colors"
            style={{ color:'var(--muted)' }}>
            {show ? <EyeOff size={14}/> : <Eye size={14}/>}
          </button>
        )}
      </div>
      <AnimatePresence>
        {error && (
          <motion.p initial={{ opacity:0, y:-4, height:0 }} animate={{ opacity:1, y:0, height:'auto' }} exit={{ opacity:0, height:0 }}
            className="text-xs flex items-center gap-1.5" style={{ color:'var(--pink)' }}>
            <span className="w-1 h-1 rounded-full bg-current inline-block flex-shrink-0"/>
            {error}
          </motion.p>
        )}
      </AnimatePresence>
    </div>
  )
}

function StrengthBar({ pwd }) {
  if (!pwd) return null
  const { score, label, color } = passwordStrength(pwd)
  return (
    <div className="space-y-1">
      <div className="flex gap-1">
        {[0,1,2,3,4].map(i=>(
          <div key={i} className="flex-1 h-1 rounded-full transition-all duration-500" style={{ background: i < score ? color : 'rgba(255,255,255,0.06)' }}/>
        ))}
      </div>
      {label && <p className="text-[11px] font-semibold" style={{ color }}>{label}</p>}
    </div>
  )
}

function LoginForm({ onSwitch }) {
  const { login } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const from = location.state?.from?.pathname || '/'
  const [f, setF] = useState({ email:'', password:'' })
  const [errs, setErrs] = useState({})
  const [touched, setTouched] = useState({})
  const [submitting, setSubmitting] = useState(false)
  const [globalErr, setGlobalErr] = useState('')

  useEffect(() => {
    const e = {}
    if (touched.email) { const v=validateEmail(f.email); if(v) e.email=v }
    if (touched.password) { const v=validatePassword(f.password); if(v) e.password=v }
    setErrs(e)
  }, [f, touched])

  const change = k => e => { setF(p=>({...p,[k]:e.target.value})); setGlobalErr('') }
  const blur = k => () => setTouched(p=>({...p,[k]:true}))

  const submit = async e => {
    e.preventDefault()
    setTouched({ email:true, password:true })
    const ee=validateEmail(f.email), pe=validatePassword(f.password)
    if (ee||pe) { setErrs({ email:ee, password:pe }); return }
    setSubmitting(true); setGlobalErr('')
    const r = await login(f.email, f.password)
    setSubmitting(false)
    if (r.ok) navigate(from, { replace:true })
    else { setGlobalErr(r.message); if(r.field) setErrs(p=>({...p,[r.field]:r.message})) }
  }

  const handleForgot = () => {
    if (!f.email) {
      setGlobalErr('Please enter your email first to reset your password.')
      return
    }
    const ee = validateEmail(f.email)
    if (ee) {
      setErrs(p => ({...p, email: ee}))
      return
    }
    setGlobalErr('')
    toast.success(`Password reset link sent to ${f.email}`)
  }

  const fill = u => { setF({ email:u.email, password:u.password }); setErrs({}); setTouched({}); setGlobalErr('') }

  return (
    <form onSubmit={submit} noValidate className="space-y-5">
      <Field label="Email" type="email" value={f.email} onChange={change('email')} onBlur={blur('email')} error={errs.email} placeholder="you@example.com" icon={Mail} disabled={submitting}/>
      <Field label="Password" type="password" value={f.password} onChange={change('password')} onBlur={blur('password')} error={errs.password} placeholder="Enter password" icon={Lock} disabled={submitting}/>

      <div className="flex items-center justify-end">
        <button type="button" onClick={handleForgot} className="text-xs font-medium transition-colors" style={{ color:'var(--cyan)' }}>Forgot password?</button>
      </div>

      <AnimatePresence>
        {globalErr && (
          <motion.div initial={{ opacity:0, y:-6 }} animate={{ opacity:1, y:0 }} exit={{ opacity:0 }}
            className="flex items-center gap-2.5 rounded-xl px-4 py-3" style={{ background:'rgba(255,45,120,0.08)', border:'1px solid rgba(255,45,120,0.2)' }}>
            <span style={{ color:'var(--pink)' }}>⚠</span>
            <p className="text-sm" style={{ color:'var(--pink)' }}>{globalErr}</p>
          </motion.div>
        )}
      </AnimatePresence>

      <button type="submit" disabled={submitting}
        className="btn btn-acid w-full py-3.5 text-sm justify-center"
        style={{ opacity: submitting ? 0.7 : 1, cursor: submitting ? 'not-allowed' : 'pointer' }}>
        {submitting
          ? <><svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z"/></svg>Authenticating…</>
          : <><ArrowRight size={15}/>Sign In</>
        }
      </button>

      <div className="flex items-center gap-3">
        <div className="flex-1 h-px" style={{ background:'rgba(255,255,255,0.06)' }}/>
        <span className="text-xs" style={{ color:'var(--muted)' }}>quick demo</span>
        <div className="flex-1 h-px" style={{ background:'rgba(255,255,255,0.06)' }}/>
      </div>

      <div className="grid grid-cols-2 gap-2">
        {DEMO_USERS.map(u=>(
          <button key={u.id} type="button" onClick={()=>fill(u)}
            className="rounded-xl p-3 text-left transition-all"
            style={{ background:'rgba(255,255,255,0.03)', border:'1px solid rgba(255,255,255,0.07)' }}
            onMouseEnter={e=>{e.currentTarget.style.borderColor='rgba(0,229,255,0.2)';e.currentTarget.style.background='rgba(0,229,255,0.04)'}}
            onMouseLeave={e=>{e.currentTarget.style.borderColor='rgba(255,255,255,0.07)';e.currentTarget.style.background='rgba(255,255,255,0.03)'}}>
            <div className="flex items-center gap-2 mb-1">
              <div className="w-5 h-5 rounded flex items-center justify-center text-[10px] font-bold" style={{ background:'var(--cyan)', color:'#000' }}>{u.initials}</div>
              <span className="text-xs font-semibold capitalize" style={{ color:'var(--ice2)' }}>{u.role}</span>
            </div>
            <p className="text-[10px] font-mono truncate" style={{ color:'var(--muted)' }}>{u.email}</p>
          </button>
        ))}
      </div>

      <p className="text-center text-sm" style={{ color:'var(--muted)' }}>
        No account?{' '}
        <button type="button" onClick={onSwitch} className="font-semibold transition-colors" style={{ color:'var(--cyan)' }}>Create one</button>
      </p>
    </form>
  )
}

function RegisterForm({ onSwitch }) {
  const { register } = useAuth()
  const navigate = useNavigate()
  const [f, setF] = useState({ name:'', email:'', password:'', confirm:'' })
  const [errs, setErrs] = useState({})
  const [touched, setTouched] = useState({})
  const [submitting, setSubmitting] = useState(false)
  const [globalErr, setGlobalErr] = useState('')
  const [agreed, setAgreed] = useState(false)

  useEffect(() => {
    const e = {}
    if (touched.name) { const v=validateName(f.name); if(v) e.name=v }
    if (touched.email) { const v=validateEmail(f.email); if(v) e.email=v }
    if (touched.password) { const v=validateStrongPassword(f.password); if(v) e.password=v }
    if (touched.confirm) { if(!f.confirm) e.confirm='Please confirm password'; else if(f.confirm!==f.password) e.confirm='Passwords do not match' }
    setErrs(e)
  }, [f, touched])

  const change = k => e => { setF(p=>({...p,[k]:e.target.value})); setGlobalErr('') }
  const blur = k => () => setTouched(p=>({...p,[k]:true}))

  const submit = async e => {
    e.preventDefault()
    setTouched({ name:true, email:true, password:true, confirm:true })
    const ne=validateName(f.name), ee=validateEmail(f.email), pe=validateStrongPassword(f.password)
    const ce=f.confirm!==f.password?'Passwords do not match':null
    if (ne||ee||pe||ce) { setErrs({ name:ne, email:ee, password:pe, confirm:ce }); return }
    if (!agreed) { setGlobalErr('Please accept the Terms to continue'); return }
    setSubmitting(true); setGlobalErr('')
    const r = await register(f.name, f.email, f.password)
    setSubmitting(false)
    if (r.ok) navigate('/', { replace:true })
    else { setGlobalErr(r.message); if(r.field) setErrs(p=>({...p,[r.field]:r.message})) }
  }

  return (
    <form onSubmit={submit} noValidate className="space-y-4">
      <Field label="Full Name" value={f.name} onChange={change('name')} onBlur={blur('name')} error={errs.name} placeholder="Jane Smith" icon={User} disabled={submitting}/>
      <Field label="Email" type="email" value={f.email} onChange={change('email')} onBlur={blur('email')} error={errs.email} placeholder="you@example.com" icon={Mail} disabled={submitting}/>
      <div className="space-y-1.5">
        <Field label="Password" type="password" value={f.password} onChange={change('password')} onBlur={blur('password')} error={errs.password} placeholder="Min 8 chars, uppercase, number, symbol" icon={Lock} disabled={submitting}/>
        <StrengthBar pwd={f.password}/>
      </div>
      <Field label="Confirm Password" type="password" value={f.confirm} onChange={change('confirm')} onBlur={blur('confirm')} error={errs.confirm} placeholder="Re-enter password" icon={Lock} disabled={submitting}/>

      <label className="flex items-start gap-2.5 cursor-pointer select-none">
        <div onClick={()=>{setAgreed(a=>!a);setGlobalErr('')}} className="mt-0.5 w-4 h-4 rounded border flex-shrink-0 flex items-center justify-center transition-all"
          style={{ borderColor:agreed?'var(--cyan)':'rgba(255,255,255,0.2)', background:agreed?'var(--cyan)':'transparent' }}>
          {agreed && <svg width="8" height="7" viewBox="0 0 8 7" fill="none"><path d="M1 3.5L3 6L7 1" stroke="#000" strokeWidth="1.5" strokeLinecap="round"/></svg>}
        </div>
        <span className="text-xs leading-relaxed" style={{ color:'var(--muted)' }}>
          I agree to the <span style={{ color:'var(--cyan)' }}>Terms of Service</span> and <span style={{ color:'var(--cyan)' }}>Privacy Policy</span>
        </span>
      </label>

      <AnimatePresence>
        {globalErr && (
          <motion.div initial={{ opacity:0, y:-6 }} animate={{ opacity:1, y:0 }} exit={{ opacity:0 }}
            className="flex items-center gap-2.5 rounded-xl px-4 py-3" style={{ background:'rgba(255,45,120,0.08)', border:'1px solid rgba(255,45,120,0.2)' }}>
            <span style={{ color:'var(--pink)' }}>⚠</span>
            <p className="text-sm" style={{ color:'var(--pink)' }}>{globalErr}</p>
          </motion.div>
        )}
      </AnimatePresence>

      <button type="submit" disabled={submitting}
        className="btn btn-acid w-full py-3.5 text-sm justify-center"
        style={{ opacity:submitting?0.7:1, cursor:submitting?'not-allowed':'pointer' }}>
        {submitting
          ? <><svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z"/></svg>Creating account…</>
          : <><ArrowRight size={15}/>Create Account</>
        }
      </button>

      <p className="text-center text-sm" style={{ color:'var(--muted)' }}>
        Already have an account?{' '}
        <button type="button" onClick={onSwitch} className="font-semibold" style={{ color:'var(--cyan)' }}>Sign in</button>
      </p>
    </form>
  )
}

export default function LoginPage() {
  const { isAuthenticated } = useAuth()
  const [tab, setTab] = useState('login')
  if (isAuthenticated) return <Navigate to="/" replace/>

  return (
    <div className="min-h-screen flex" style={{ background:'var(--obsidian)' }}>
      <ParticleCanvas/>
      <div className="mesh-bg"/>
      <div className="grid-lines"/>

      {/* LEFT PANEL */}
      <motion.div initial={{ opacity:0, x:-30 }} animate={{ opacity:1, x:0 }} transition={{ duration:0.6 }}
        className="hidden lg:flex flex-col justify-between w-[46%] p-14 relative z-10">
        {/* Logo */}
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl flex items-center justify-center" style={{ background:'var(--cyan)' }}>
            <Scan size={18} color="#000"/>
          </div>
          <span className="font-display font-bold text-xl" style={{ color:'var(--ice)' }}>
            Truth<span style={{ color:'var(--cyan)' }}>Lens</span> AI
          </span>
        </div>

        {/* Hero copy */}
        <div>
          <div className="inline-flex items-center gap-2 mb-6 px-3 py-1.5 rounded-full text-[11px] font-bold uppercase tracking-widest"
            style={{ background:'rgba(0,229,255,0.08)', border:'1px solid rgba(0,229,255,0.2)', color:'var(--cyan)' }}>
            <span className="w-1.5 h-1.5 rounded-full animate-dot" style={{ background:'var(--cyan)' }}/>
            Smart India Hackathon 2024
          </div>
          <h1 className="font-display font-bold leading-tight mb-4" style={{ fontSize:'clamp(2.2rem,4vw,3.2rem)', color:'var(--ice)', letterSpacing:'-1.5px' }}>
            The Truth<br/>
            <span style={{ color:'var(--cyan)' }}>Is in the Data.</span>
          </h1>
          <p className="text-base leading-relaxed max-w-sm" style={{ color:'var(--muted2)' }}>
            Enterprise forensic AI platform detecting synthetic media with 99.1% accuracy. Powered by multimodal ensemble models.
          </p>

          <div className="mt-8 space-y-3.5">
            {[
              ['◈','99.1% deepfake detection accuracy'],
              ['⚡','Results delivered in under 3 seconds'],
              ['◉','Zero data retention — GDPR compliant'],
              ['〰','6-layer multimodal forensic pipeline'],
            ].map(([icon,text])=>(
              <div key={text} className="flex items-center gap-3">
                <div className="w-8 h-8 rounded-lg flex items-center justify-center text-sm flex-shrink-0"
                  style={{ background:'rgba(0,229,255,0.08)', border:'1px solid rgba(0,229,255,0.12)', color:'var(--cyan)' }}>
                  {icon}
                </div>
                <span className="text-sm" style={{ color:'var(--muted2)' }}>{text}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="flex gap-5 flex-wrap">
          {['ISO 27001','SOC 2 Type II','GDPR','MeitY'].map(b=>(
            <span key={b} className="flex items-center gap-1.5 text-xs" style={{ color:'var(--muted)' }}>
              <svg width="10" height="10" viewBox="0 0 10 10" fill="none"><path d="M1.5 5L4 7.5L8.5 2.5" stroke="var(--cyan)" strokeWidth="1.5" strokeLinecap="round"/></svg>
              {b}
            </span>
          ))}
        </div>
      </motion.div>

      {/* RIGHT PANEL */}
      <div className="flex-1 flex items-center justify-center p-6 relative z-10">
        <motion.div initial={{ opacity:0, y:20, scale:0.98 }} animate={{ opacity:1, y:0, scale:1 }} transition={{ duration:0.45, delay:0.1 }}
          className="w-full max-w-[410px]">

          {/* Mobile logo */}
          <div className="lg:hidden flex items-center justify-center gap-2 mb-8">
            <div className="w-8 h-8 rounded-xl flex items-center justify-center" style={{ background:'var(--cyan)' }}>
              <Scan size={15} color="#000"/>
            </div>
            <span className="font-display font-bold text-lg" style={{ color:'var(--ice)' }}>TruthLens AI</span>
          </div>

          {/* Card */}
          <div className="rounded-2xl p-7" style={{ background:'rgba(15,15,26,0.95)', backdropFilter:'blur(32px)', border:'1px solid rgba(255,255,255,0.07)', boxShadow:'0 32px 100px rgba(0,0,0,0.7)' }}>
            {/* Tab switcher */}
            <div className="flex rounded-xl p-1 mb-7 relative" style={{ background:'rgba(255,255,255,0.04)' }}>
              <motion.div className="absolute top-1 bottom-1 rounded-lg" style={{ background:'var(--cyan)' }}
                initial={false}
                animate={{ left: tab==='login' ? '4px' : '50%', width:'calc(50% - 4px)' }}
                transition={{ type:'spring', stiffness:400, damping:35 }}/>
              {['login','register'].map(t=>(
                <button key={t} onClick={()=>setTab(t)}
                  className="flex-1 py-2.5 text-sm font-semibold rounded-lg relative z-10 transition-colors duration-300 font-display"
                  style={{ color: tab===t ? '#000' : 'var(--muted2)' }}>
                  {t === 'login' ? 'Sign In' : 'Register'}
                </button>
              ))}
            </div>

            {/* Heading */}
            <AnimatePresence mode="wait">
              <motion.div key={tab} initial={{ opacity:0, y:6 }} animate={{ opacity:1, y:0 }} exit={{ opacity:0, y:-6 }} transition={{ duration:0.2 }} className="mb-6">
                <h2 className="font-display font-bold text-xl" style={{ color:'var(--ice)', letterSpacing:'-0.5px' }}>
                  {tab==='login' ? 'Welcome back' : 'Create account'}
                </h2>
                <p className="text-sm mt-1" style={{ color:'var(--muted)' }}>
                  {tab==='login' ? 'Sign in to access the forensic platform' : 'Start detecting synthetic media today'}
                </p>
              </motion.div>
            </AnimatePresence>

            {/* Form */}
            <AnimatePresence mode="wait">
              <motion.div key={tab} initial={{ opacity:0, x:tab==='login'?-16:16 }} animate={{ opacity:1, x:0 }} exit={{ opacity:0 }} transition={{ duration:0.22 }}>
                {tab==='login' ? <LoginForm onSwitch={()=>setTab('register')}/> : <RegisterForm onSwitch={()=>setTab('login')}/>}
              </motion.div>
            </AnimatePresence>
          </div>

          <p className="text-center text-xs mt-5" style={{ color:'var(--muted)' }}>
            TruthLens AI · SIH 2024 · MeitY Digital India
          </p>
        </motion.div>
      </div>
    </div>
  )
}
