export function mockImage(fake = null) {
  const isFake = fake !== null ? fake : Math.random() > 0.4
  return {
    verdict: isFake ? 'FAKE' : 'REAL',
    confidence: isFake ? 72 + Math.random() * 25 : 85 + Math.random() * 13,
    generator: isFake ? ['Stable Diffusion v3','Midjourney v6','DALL-E 3','FaceSwap Pro','DeepFaceLab'][Math.floor(Math.random()*5)] : null,
    manipulation_type: isFake ? ['Face Synthesis','Full Image GAN','Inpainting','Face Swap','Diffusion Edit'][Math.floor(Math.random()*5)] : 'None Detected',
    processing_time: 1200 + Math.random() * 1800,
    detectors: {
      efficientnet: (isFake ? 65 : 90) + Math.random() * 10,
      xception: (isFake ? 70 : 88) + Math.random() * 10,
      vit: (isFake ? 68 : 92) + Math.random() * 10,
      truthlens: (isFake ? 78 : 95) + Math.random() * 5,
    },
    forensics: {
      frequency_anomalies: isFake ? 60 + Math.random()*35 : 4 + Math.random()*12,
      prnu_mismatch: isFake ? 55 + Math.random()*38 : 3 + Math.random()*10,
      lighting: isFake ? 40 + Math.random()*45 : 6 + Math.random()*18,
      face_geometry: isFake ? 58 + Math.random()*37 : 4 + Math.random()*14,
      metadata_trust: isFake ? 22 + Math.random()*48 : 72 + Math.random()*26,
      synthetic_fp: isFake ? 68 + Math.random()*28 : 5 + Math.random()*12,
    },
    reasoning: isFake
      ? `High-frequency GAN artifacts detected in boundary regions. Gradient activations concentrated near jaw, eyes, and hairline. PRNU mismatch (σ=0.31) confirms synthetic origin. Blending inconsistencies suggest ${['Stable Diffusion v3','Midjourney v6','DALL-E 3'][Math.floor(Math.random()*3)]} architecture.`
      : 'No significant anomalies. PRNU fingerprint consistent with authentic sensor. Frequency domain within normal parameters. Metadata chain-of-custody verified.',
  }
}

export function mockVideo() {
  const isFake = Math.random() > 0.4
  return {
    verdict: isFake ? 'FAKE' : 'REAL',
    confidence: isFake ? 75 + Math.random()*20 : 85 + Math.random()*13,
    total_frames: 156 + Math.floor(Math.random()*80),
    flagged_frames: isFake ? Math.floor(15 + Math.random()*40) : 0,
    duration: '02:34',
    processing_time: 3200 + Math.random()*2000,
    audio_sync: isFake ? 'MISMATCH' : 'NORMAL',
    temporal_score: isFake ? 55 + Math.random()*30 : 4 + Math.random()*10,
    timestamps: isFake ? [{ start:'00:42', end:'01:01', severity:'HIGH' },{ start:'01:49', end:'02:15', severity:'MEDIUM' }] : [],
    frames: Array.from({length:24},(_,i)=>({
      i, conf: (isFake&&(i>8&&i<12||i>18&&i<21)) ? 55+Math.random()*35 : 72+Math.random()*22,
      flagged: isFake&&(i>8&&i<12||i>18&&i<21)
    })),
    segments: Array.from({length:40},(_,i)=>({
      i, flagged: isFake&&(i>10&&i<15||i>28&&i<34),
      suspect: isFake&&(i===10||i===28)
    })),
    forensics: {
      temporal: isFake ? 62+Math.random()*28 : 5+Math.random()*10,
      optical_flow: isFake ? 48+Math.random()*38 : 6+Math.random()*12,
      audio_sync_score: isFake ? 52+Math.random()*35 : 4+Math.random()*10,
      identity: isFake ? 56+Math.random()*36 : 3+Math.random()*9,
    },
  }
}

export const DEMO_BATCH = [
  {id:'b1', name:'face_swap_sample.jpg', type:'Image', verdict:'fake', confidence:87, processingTime:1240, status:'done'},
  {id:'b2', name:'stable_diff_portrait.png', type:'Image', verdict:'fake', confidence:92, processingTime:1890, status:'done'},
  {id:'b3', name:'authentic_photo_001.jpg', type:'Image', verdict:'real', confidence:96, processingTime:2100, status:'done'},
  {id:'b4', name:'midjourney_render.webp', type:'Image', verdict:'fake', confidence:79, processingTime:1560, status:'done'},
  {id:'b5', name:'video_deepfake.mp4', type:'Video', verdict:'fake', confidence:83, processingTime:3200, status:'done'},
  {id:'b6', name:'press_conference.mp4', type:'Video', verdict:'real', confidence:94, processingTime:4100, status:'done'},
]

export const GEN_DIST = [
  {name:'Stable Diffusion', pct:34},
  {name:'Midjourney', pct:22},
  {name:'FaceSwap', pct:18},
  {name:'DALL-E', pct:14},
  {name:'Other', pct:12},
]
