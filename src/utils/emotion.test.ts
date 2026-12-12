import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ALL_EMOTIONS,
  classifyEmotionFromBlendshapes,
  EmotionSmoother,
  summarizeFrameEmotions,
} from './emotion';

test('ALL_EMOTIONS exposes 12 distinct emotions', () => {
  assert.equal(ALL_EMOTIONS.length, 12);
});

test('classifyEmotionFromBlendshapes returns Neutral on empty, relaxed, or casual talking blendshapes', () => {
  const empty = classifyEmotionFromBlendshapes([]);
  assert.equal(empty.emotion, 'Neutral');
  assert.equal(empty.confidence, 1);

  const relaxed = classifyEmotionFromBlendshapes([
    { categoryName: 'mouthSmileLeft', score: 0.05 },
    { categoryName: 'mouthSmileRight', score: 0.06 },
    { categoryName: 'browDownLeft', score: 0.04 },
    { categoryName: 'jawOpen', score: 0.03 },
  ]);
  assert.equal(relaxed.emotion, 'Neutral');
  assert.ok(relaxed.confidence >= 0.55);

  const talking = classifyEmotionFromBlendshapes([
    { categoryName: 'jawOpen', score: 0.24 },
    { categoryName: 'browOuterUpLeft', score: 0.04 },
    { categoryName: 'eyeWideLeft', score: 0.05 },
  ]);
  assert.equal(talking.emotion, 'Neutral');
});

test('classifyEmotionFromBlendshapes detects Happy, Duchenne smile, and Excited distinctly', () => {
  const subtle = classifyEmotionFromBlendshapes([
    { categoryName: 'mouthSmileLeft', score: 0.28 },
    { categoryName: 'mouthSmileRight', score: 0.30 },
    { categoryName: 'cheekSquintLeft', score: 0.14 },
  ]);
  assert.equal(subtle.emotion, 'Happy');

  const duchenneSmile = classifyEmotionFromBlendshapes([
    { categoryName: 'mouthSmileLeft', score: 0.72 },
    { categoryName: 'mouthSmileRight', score: 0.75 },
    { categoryName: 'cheekSquintLeft', score: 0.58 },
    { categoryName: 'cheekSquintRight', score: 0.56 },
    { categoryName: 'eyeSquintLeft', score: 0.62 },
    { categoryName: 'eyeSquintRight', score: 0.6 },
    { categoryName: 'browDownLeft', score: 0.32 },
    { categoryName: 'browDownRight', score: 0.3 },
    { categoryName: 'noseSneerLeft', score: 0.22 },
  ]);
  assert.equal(duchenneSmile.emotion, 'Happy');
  assert.ok(duchenneSmile.scores.Angry < 0.05);

  const excited = classifyEmotionFromBlendshapes([
    { categoryName: 'mouthSmileLeft', score: 0.76 },
    { categoryName: 'mouthSmileRight', score: 0.78 },
    { categoryName: 'jawOpen', score: 0.56 },
    { categoryName: 'cheekSquintLeft', score: 0.45 },
    { categoryName: 'browOuterUpLeft', score: 0.35 },
    { categoryName: 'browOuterUpRight', score: 0.35 },
  ]);
  assert.equal(excited.emotion, 'Excited');
});

test('classifyEmotionFromBlendshapes detects Surprised vs Fearful distinctly', () => {
  const surprised = classifyEmotionFromBlendshapes([
    { categoryName: 'browOuterUpLeft', score: 0.62 },
    { categoryName: 'browOuterUpRight', score: 0.6 },
    { categoryName: 'browInnerUp', score: 0.55 },
    { categoryName: 'eyeWideLeft', score: 0.55 },
    { categoryName: 'eyeWideRight', score: 0.52 },
    { categoryName: 'jawOpen', score: 0.64 },
  ]);
  assert.equal(surprised.emotion, 'Surprised');
  assert.ok(surprised.confidence > 0.75);

  const fearful = classifyEmotionFromBlendshapes([
    { categoryName: 'eyeWideLeft', score: 0.48 },
    { categoryName: 'eyeWideRight', score: 0.45 },
    { categoryName: 'browInnerUp', score: 0.45 },
    { categoryName: 'mouthStretchLeft', score: 0.42 },
    { categoryName: 'mouthStretchRight', score: 0.40 },
    { categoryName: 'jawOpen', score: 0.22 },
  ]);
  assert.equal(fearful.emotion, 'Fearful');
});

test('classifyEmotionFromBlendshapes detects Angry, Sad, and Disgusted reliably', () => {
  const angry = classifyEmotionFromBlendshapes([
    { categoryName: 'browDownLeft', score: 0.34 },
    { categoryName: 'browDownRight', score: 0.32 },
    { categoryName: 'eyeSquintLeft', score: 0.22 },
    { categoryName: 'mouthPressLeft', score: 0.18 },
    { categoryName: 'mouthPressRight', score: 0.20 },
  ]);
  assert.equal(angry.emotion, 'Angry');

  const sad = classifyEmotionFromBlendshapes([
    { categoryName: 'mouthFrownLeft', score: 0.22 },
    { categoryName: 'mouthFrownRight', score: 0.24 },
    { categoryName: 'browInnerUp', score: 0.32 },
    { categoryName: 'mouthShrugLower', score: 0.25 },
  ]);
  assert.equal(sad.emotion, 'Sad');

  const disgusted = classifyEmotionFromBlendshapes([
    { categoryName: 'noseSneerLeft', score: 0.30 },
    { categoryName: 'noseSneerRight', score: 0.28 },
    { categoryName: 'mouthUpperUpLeft', score: 0.24 },
    { categoryName: 'mouthShrugUpper', score: 0.22 },
  ]);
  assert.equal(disgusted.emotion, 'Disgusted');
});

test('classifyEmotionFromBlendshapes detects Contempt, Confused, Playful, and Sleepy', () => {
  const contempt = classifyEmotionFromBlendshapes([
    { categoryName: 'mouthSmileLeft', score: 0.52 },
    { categoryName: 'mouthSmileRight', score: 0.04 },
    { categoryName: 'mouthDimpleLeft', score: 0.4 },
    { categoryName: 'mouthDimpleRight', score: 0.02 },
  ]);
  assert.equal(contempt.emotion, 'Contempt');

  const confused = classifyEmotionFromBlendshapes([
    { categoryName: 'browOuterUpLeft', score: 0.55 },
    { categoryName: 'browOuterUpRight', score: 0.04 },
    { categoryName: 'browDownRight', score: 0.3 },
    { categoryName: 'mouthPucker', score: 0.38 },
  ]);
  assert.equal(confused.emotion, 'Confused');

  const playful = classifyEmotionFromBlendshapes([
    { categoryName: 'eyeBlinkLeft', score: 0.85 },
    { categoryName: 'eyeBlinkRight', score: 0.05 },
    { categoryName: 'mouthSmileLeft', score: 0.35 },
    { categoryName: 'mouthSmileRight', score: 0.32 },
  ]);
  assert.equal(playful.emotion, 'Playful');

  const sleepy = classifyEmotionFromBlendshapes([
    { categoryName: 'eyeBlinkLeft', score: 0.72 },
    { categoryName: 'eyeBlinkRight', score: 0.70 },
  ]);
  assert.equal(sleepy.emotion, 'Sleepy');
});

test('classifyEmotionFromBlendshapes respects neutral baseline calibration', () => {
  const restingFace = [
    { categoryName: 'browDownLeft', score: 0.34 },
    { categoryName: 'browDownRight', score: 0.32 },
  ];
  assert.equal(classifyEmotionFromBlendshapes(restingFace).emotion, 'Angry');

  const baseline = { browDownLeft: 0.34, browDownRight: 0.32 };
  const calibrated = classifyEmotionFromBlendshapes(restingFace, baseline);
  assert.equal(calibrated.emotion, 'Neutral');
});

test('EmotionSmoother suppresses single-frame noise spikes while following real transitions', () => {
  const smoother = new EmotionSmoother(0.48, 0.04);
  const happy = classifyEmotionFromBlendshapes([
    { categoryName: 'mouthSmileLeft', score: 0.78 },
    { categoryName: 'mouthSmileRight', score: 0.8 },
  ]);
  const blip = classifyEmotionFromBlendshapes([
    { categoryName: 'browDownLeft', score: 0.34 },
    { categoryName: 'browDownRight', score: 0.32 },
  ]);

  smoother.smooth(1, happy);
  smoother.smooth(1, happy);
  const afterOneBlip = smoother.smooth(1, blip);
  assert.equal(afterOneBlip.emotion, 'Happy');

  smoother.smooth(1, blip);
  const sustained = smoother.smooth(1, blip);
  assert.equal(sustained.emotion, 'Angry');
});

test('summarizeFrameEmotions picks the most frequent emotion and breaks ties by confidence', () => {
  const summary = summarizeFrameEmotions([
    { emotion: 'Happy', emotionConfidence: 0.91 },
    { emotion: 'Neutral', emotionConfidence: 0.75 },
    { emotion: 'Happy', emotionConfidence: 0.88 },
  ]);
  assert.equal(summary.dominantEmotion, 'Happy');
  assert.equal(summary.counts.Happy, 2);
  assert.equal(summary.counts.Neutral, 1);

  const empty = summarizeFrameEmotions([]);
  assert.equal(empty.dominantEmotion, null);
});
