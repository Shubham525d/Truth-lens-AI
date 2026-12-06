import { motion } from 'framer-motion'
export default function PageWrapper({ children }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.3, ease: 'easeOut' }}
      className="relative z-10 pt-[60px] min-h-screen"
    >
      {children}
    </motion.div>
  )
}
