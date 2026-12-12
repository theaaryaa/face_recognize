export type EmotionLabel =
  | 'Happy'
  | 'Excited'
  | 'Surprised'
  | 'Angry'
  | 'Sad'
  | 'Fearful'
  | 'Disgusted'
  | 'Contempt'
  | 'Confused'
  | 'Playful'
  | 'Sleepy'
  | 'Neutral';

export const ALL_EMOTIONS: EmotionLabel[] = [
  'Happy',
  'Excited',
  'Neutral',
  'Surprised',
  'Angry',
  'Sad',
  'Fearful',
  'Disgusted',
  'Contempt',
  'Confused',
  'Playful',
  'Sleepy',
];

export interface BlendshapeCategory {
  categoryName: string;
  score: number;
}

export type BlendshapeMap = Record<string, number>;

export interface EmotionPrediction {
  emotion: EmotionLabel;
  confidence: number; // 0..1
  scores: Record<EmotionLabel, number>; // normalized 0..1 distribution across all 12 emotions
}

function createZeroEmotionScores(): Record<EmotionLabel, number> {
  return {
    Happy: 0,
    Excited: 0,
    Neutral: 0,
    Surprised: 0,
    Angry: 0,
    Sad: 0,
    Fearful: 0,
    Disgusted: 0,
    Contempt: 0,
    Confused: 0,
    Playful: 0,
    Sleepy: 0,
  };
}

export function getEmotionBarClass(emotion: EmotionLabel): string {
  switch (emotion) {
    case 'Happy':
      return 'bg-emerald-500';
    case 'Excited':
      return 'bg-teal-400';
    case 'Surprised':
      return 'bg-sky-400';
    case 'Angry':
      return 'bg-red-400';
    case 'Sad':
      return 'bg-indigo-400';
    case 'Fearful':
      return 'bg-amber-400';
    case 'Disgusted':
      return 'bg-lime-400';
    case 'Contempt':
      return 'bg-orange-400';
    case 'Confused':
      return 'bg-violet-400';
    case 'Playful':
      return 'bg-pink-400';
    case 'Sleepy':
      return 'bg-cyan-400';
    case 'Neutral':
    default:
      return 'bg-slate-400';
  }
}

const WIDTH_STEP_CLASSES = [
  'w-[2%]',
  'w-[5%]',
  'w-[10%]',
  'w-[15%]',
  'w-[20%]',
  'w-[25%]',
  'w-[30%]',
  'w-[35%]',
  'w-[40%]',
  'w-[45%]',
  'w-[50%]',
  'w-[55%]',
  'w-[60%]',
  'w-[65%]',
  'w-[70%]',
  'w-[75%]',
  'w-[80%]',
  'w-[85%]',
  'w-[90%]',
  'w-[95%]',
  'w-full',
] as const;

export function getBarWidthClass(score01: number): string {
  const clamped = Math.max(0, Math.min(1, score01));
  const idx = Math.round(clamped * 20);
  return WIDTH_STEP_CLASSES[idx] ?? 'w-[2%]';
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export function blendshapesToMap(
  categories: ReadonlyArray<BlendshapeCategory>
): BlendshapeMap {
  const map: BlendshapeMap = {};
  for (const item of categories) {
    map[item.categoryName] = item.score;
  }
  return map;
}

/**
 * Classify 52 MediaPipe ARKit facial blendshapes into 12 distinct facial emotions:
 * Happy, Excited, Surprised, Angry, Sad, Fearful, Disgusted, Contempt, Confused,
 * Playful (wink/grin), Sleepy (drooping eyes/yawn), and Neutral.
 */
export function classifyEmotionFromBlendshapes(
  categories: ReadonlyArray<BlendshapeCategory>,
  baseline?: BlendshapeMap | null
): EmotionPrediction {
  if (categories.length === 0) {
    const scores = createZeroEmotionScores();
    scores.Neutral = 1;
    return {
      emotion: 'Neutral',
      confidence: 1,
      scores,
    };
  }

  const raw: BlendshapeMap = blendshapesToMap(categories);

  const get = (name: string): number => {
    const val = raw[name] ?? 0;
    if (!baseline) return val;
    const base = baseline[name] ?? 0;
    return Math.max(0, val - base * 0.85);
  };

  const pair = (leftName: string, rightName: string): number => {
    const l = get(leftName);
    const r = get(rightName);
    return ((l + r) / 2) * 0.7 + Math.max(l, r) * 0.3;
  };

  const blinkL = get('eyeBlinkLeft');
  const blinkR = get('eyeBlinkRight');
  const blink = (blinkL + blinkR) / 2;
  const minBlink = Math.min(blinkL, blinkR);
  const winkDiff = Math.abs(blinkL - blinkR);

  const smileL = get('mouthSmileLeft');
  const smileR = get('mouthSmileRight');
  const smile = pair('mouthSmileLeft', 'mouthSmileRight');
  const smileAsym = Math.abs(smileL - smileR);
  const minSmile = Math.min(smileL, smileR);

  const cheekSquint = Math.max(0, pair('cheekSquintLeft', 'cheekSquintRight') - blink * 0.25);
  const dimpleL = get('mouthDimpleLeft');
  const dimpleR = get('mouthDimpleRight');
  const mouthDimple = pair('mouthDimpleLeft', 'mouthDimpleRight');
  const dimpleAsym = Math.abs(dimpleL - dimpleR);

  const browDown = pair('browDownLeft', 'browDownRight');
  const browInnerUp = get('browInnerUp');
  const browOuterUpL = get('browOuterUpLeft');
  const browOuterUpR = get('browOuterUpRight');
  const browOuterUp = pair('browOuterUpLeft', 'browOuterUpRight');
  const browAsym = Math.abs(browOuterUpL - browOuterUpR);

  const eyeWide = pair('eyeWideLeft', 'eyeWideRight');
  const eyeSquint = Math.max(0, pair('eyeSquintLeft', 'eyeSquintRight') - blink * 0.35);

  const jawOpen = get('jawOpen');
  const jawForward = get('jawForward');
  const mouthFrown = pair('mouthFrownLeft', 'mouthFrownRight');
  const mouthPress = pair('mouthPressLeft', 'mouthPressRight');
  const mouthStretch = pair('mouthStretchLeft', 'mouthStretchRight');
  const mouthUpperUp = pair('mouthUpperUpLeft', 'mouthUpperUpRight');
  const mouthLowerDown = pair('mouthLowerDownLeft', 'mouthLowerDownRight');
  const mouthShrugLower = get('mouthShrugLower');
  const mouthShrugUpper = get('mouthShrugUpper');
  const mouthPucker = get('mouthPucker');
  const mouthSide = Math.max(get('mouthLeft'), get('mouthRight'));

  const sneerL = get('noseSneerLeft');
  const sneerR = get('noseSneerRight');
  const noseSneer = pair('noseSneerLeft', 'noseSneerRight');
  const sneerAsym = Math.abs(sneerL - sneerR);

  const innerBrowSad = Math.max(0, browInnerUp - browOuterUp * 0.55);
  const expressiveJaw = Math.max(0, jawOpen - 0.12);
  const nonSmileEyeSquint = Math.max(0, eyeSquint - smile * 0.75);

  // 1. Happy (genuine smile without wide open-mouth cheer)
  const happyRaw = clamp01(
    smile * 1.2 +
      cheekSquint * 0.3 +
      mouthDimple * 0.2 -
      mouthFrown * 0.45 -
      browDown * 0.2 -
      (smile >= 0.4 && jawOpen >= 0.3 ? (jawOpen - 0.24) * 0.65 : 0)
  );

  // 2. Excited (big open-mouth laugh / joyful excitement)
  const excitedRaw =
    smile >= 0.36 && jawOpen >= 0.24
      ? clamp01(
          smile * 0.78 +
            Math.max(0, jawOpen - 0.18) * 1.2 +
            cheekSquint * 0.26 +
            browOuterUp * 0.22 -
            browDown * 0.45
        )
      : 0;

  // 3. Surprised (raised brows, wide eyes, dropped jaw)
  const surprisedRaw = clamp01(
    browOuterUp * 0.68 +
      browInnerUp * 0.32 +
      eyeWide * 0.72 +
      expressiveJaw * 0.85 -
      browDown * 0.55 -
      mouthStretch * 0.35 -
      smile * 0.38
  );

  // 4. Angry (furrowed brows, tense gaze, pressed mouth)
  const angryRaw = clamp01(
    browDown * 1.05 +
      nonSmileEyeSquint * 0.24 +
      mouthPress * 0.42 +
      jawForward * 0.26 +
      mouthShrugUpper * 0.16 +
      noseSneer * 0.15 -
      smile * 1.15 -
      cheekSquint * 0.35 -
      browOuterUp * 0.35
  );

  // 5. Sad (downturned mouth frown, oblique inner brow raise, chin shrug)
  const sadRaw = clamp01(
    mouthFrown * 1.35 +
      innerBrowSad * 0.85 +
      mouthShrugLower * 0.42 +
      mouthShrugUpper * 0.18 +
      mouthPucker * 0.12 -
      smile * 1.0 -
      eyeWide * 0.35 -
      Math.max(0, jawOpen - 0.18) * 0.45 -
      noseSneer * 0.25
  );

  // 6. Fearful (wide eyes, inner brow up, horizontal mouth stretch)
  const fearfulRaw = clamp01(
    eyeWide * 0.68 +
      browInnerUp * 0.52 +
      mouthStretch * 1.15 +
      mouthLowerDown * 0.32 +
      Math.max(0, jawOpen - 0.1) * 0.22 -
      smile * 0.75
  );

  // 7. Disgusted (nose wrinkle, raised upper lip)
  const disgustedRaw = clamp01(
    noseSneer * 1.35 +
      mouthUpperUp * 0.72 +
      mouthShrugUpper * 0.45 +
      mouthFrown * 0.25 -
      smile * 1.05 -
      cheekSquint * 0.3 -
      eyeWide * 0.25
  );

  // 8. Contempt (unilateral one-sided smirk / lip corner pull)
  const contemptRaw =
    smileAsym >= 0.18 && minSmile < 0.32
      ? clamp01(
          smileAsym * 1.55 + dimpleAsym * 0.55 + sneerAsym * 0.35 - minSmile * 0.9
        )
      : 0;

  // 9. Confused (asymmetric eyebrow or brow knit + mouth pucker / sideways pull)
  const confusedRaw = clamp01(
    browAsym * 1.35 +
      Math.min(browDown, browInnerUp) * 1.05 +
      mouthPucker * 0.48 +
      mouthSide * 0.65 -
      smile * 0.9 -
      eyeWide * 0.3
  );

  // 10. Playful (deliberate single-eye wink + smile or cheeky pucker)
  const playfulRaw =
    winkDiff >= 0.32 && minBlink < 0.32
      ? clamp01(winkDiff * 1.35 + smile * 0.38 + mouthPucker * 0.32 - browDown * 0.45)
      : 0;

  // 11. Sleepy (heavy drooping eyelids on both eyes or relaxed yawn)
  const sleepyRaw =
    minBlink >= 0.34 || (jawOpen >= 0.42 && minBlink >= 0.22 && browOuterUp < 0.2)
      ? clamp01(
          Math.max(0, minBlink - 0.26) * 1.65 +
            (jawOpen >= 0.42 && minBlink >= 0.22 ? jawOpen * 0.55 : 0) -
            smile * 0.55 -
            browDown * 0.45 -
            eyeWide * 0.5
        )
      : 0;

  const rawMap: Record<EmotionLabel, number> = {
    Happy: happyRaw,
    Excited: excitedRaw,
    Surprised: surprisedRaw,
    Angry: angryRaw,
    Sad: sadRaw,
    Fearful: fearfulRaw,
    Disgusted: disgustedRaw,
    Contempt: contemptRaw,
    Confused: confusedRaw,
    Playful: playfulRaw,
    Sleepy: sleepyRaw,
    Neutral: 0,
  };

  let nonNeutralMax = 0;
  for (const label of ALL_EMOTIONS) {
    if (label === 'Neutral') continue;
    if (rawMap[label] > nonNeutralMax) {
      nonNeutralMax = rawMap[label];
    }
  }

  // 12. Neutral (calm resting face when all active expressions stay low)
  rawMap.Neutral = clamp01(0.45 - nonNeutralMax * 0.95);

  let bestEmotion: EmotionLabel = 'Neutral';
  let bestRaw = rawMap.Neutral;
  for (const label of ALL_EMOTIONS) {
    if (label === 'Neutral') continue;
    const score = rawMap[label];
    if (score >= 0.24 && score > bestRaw) {
      bestRaw = score;
      bestEmotion = label;
    }
  }

  const shaped = createZeroEmotionScores();
  let sum = 0;
  for (const label of ALL_EMOTIONS) {
    const v = Math.pow(rawMap[label], 1.35);
    shaped[label] = v;
    sum += v;
  }

  const normalized = createZeroEmotionScores();
  if (sum > 0) {
    for (const label of ALL_EMOTIONS) {
      normalized[label] = Number((shaped[label] / sum).toFixed(4));
    }
  } else {
    normalized.Neutral = 1;
  }

  const confidence = clamp01(
    bestEmotion === 'Neutral'
      ? Math.max(0.58, 1 - nonNeutralMax * 0.85)
      : Math.min(0.99, Math.max(normalized[bestEmotion], 0.5 + bestRaw * 0.49))
  );

  return {
    emotion: bestEmotion,
    confidence: Number(confidence.toFixed(4)),
    scores: normalized,
  };
}

interface SmoothedTrackState {
  scores: Record<EmotionLabel, number>;
  lastWinner: EmotionLabel;
  lastSeenFrame: number;
}

/**
 * Per-track Exponential Moving Average (EMA) emotion smoother with gentle hysteresis.
 * Eliminates single-frame blink/lighting flicker on live webcams while staying responsive.
 */
export class EmotionSmoother {
  private readonly alpha: number;
  private readonly hysteresis: number;
  private readonly states: Map<number, SmoothedTrackState> = new Map();
  private frameCounter = 0;

  constructor(alpha = 0.48, hysteresis = 0.04) {
    this.alpha = alpha;
    this.hysteresis = hysteresis;
  }

  reset(): void {
    this.states.clear();
    this.frameCounter = 0;
  }

  smooth(trackId: number, prediction: EmotionPrediction): EmotionPrediction {
    this.frameCounter += 1;

    const prev = this.states.get(trackId);
    let nextScores: Record<EmotionLabel, number>;

    if (!prev) {
      nextScores = { ...prediction.scores };
    } else {
      nextScores = createZeroEmotionScores();
      let total = 0;
      for (const label of ALL_EMOTIONS) {
        const blended =
          this.alpha * (prediction.scores[label] ?? 0) +
          (1 - this.alpha) * (prev.scores[label] ?? 0);
        nextScores[label] = blended;
        total += blended;
      }
      if (total > 0) {
        for (const label of ALL_EMOTIONS) {
          nextScores[label] = Number((nextScores[label] / total).toFixed(4));
        }
      }
    }

    const prevWinner = prev?.lastWinner ?? prediction.emotion;
    let winner: EmotionLabel = prevWinner;
    let bestEffective = (nextScores[prevWinner] ?? 0) + (prev ? this.hysteresis : 0);

    for (const label of ALL_EMOTIONS) {
      const effective = nextScores[label] + (prev && label === prevWinner ? this.hysteresis : 0);
      if (effective > bestEffective) {
        bestEffective = effective;
        winner = label;
      }
    }

    this.states.set(trackId, {
      scores: nextScores,
      lastWinner: winner,
      lastSeenFrame: this.frameCounter,
    });

    if (this.states.size > 24) {
      for (const [id, st] of this.states.entries()) {
        if (this.frameCounter - st.lastSeenFrame > 40) {
          this.states.delete(id);
        }
      }
    }

    const smoothedConfidence = clamp01(
      Math.max(
        nextScores[winner],
        prediction.emotion === winner ? prediction.confidence : nextScores[winner] * 0.95
      )
    );

    return {
      emotion: winner,
      confidence: Number(smoothedConfidence.toFixed(4)),
      scores: nextScores,
    };
  }
}

/**
 * Aggregate per-face emotion predictions into a dominant emotion and counts across a frame.
 */
export function summarizeFrameEmotions(
  predictions: ReadonlyArray<{ emotion?: EmotionLabel; emotionConfidence?: number }>
): {
  dominantEmotion: EmotionLabel | null;
  counts: Record<EmotionLabel, number>;
} {
  const counts = createZeroEmotionScores();
  const confidenceTotals = createZeroEmotionScores();

  let totalTagged = 0;
  for (const item of predictions) {
    if (!item.emotion) continue;
    counts[item.emotion] += 1;
    confidenceTotals[item.emotion] += item.emotionConfidence ?? 0.5;
    totalTagged += 1;
  }

  if (totalTagged === 0) {
    return { dominantEmotion: null, counts };
  }

  let dominant: EmotionLabel = 'Neutral';
  let bestCount = -1;
  let bestConfTotal = -1;

  for (const label of ALL_EMOTIONS) {
    const c = counts[label];
    const confSum = confidenceTotals[label];
    if (c > bestCount || (c === bestCount && confSum > bestConfTotal)) {
      bestCount = c;
      bestConfTotal = confSum;
      dominant = label;
    }
  }

  return { dominantEmotion: dominant, counts };
}
