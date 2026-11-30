export interface TestScene {
  id: string;
  label: string;
  shortLabel: string;
  description: string;
  imageUrl: string;
  expectedFaces: number;
  lighting: string;
}

export const TEST_SCENES: TestScene[] = [
  {
    id: 'team-meeting',
    label: 'Study Group (3 Faces)',
    shortLabel: 'Study Group',
    description: 'Three students at a desk in natural daylight for multi-face detection and tracking.',
    imageUrl: '/src/assets/images/scene_team_meeting_1796036266418.jpg',
    expectedFaces: 3,
    lighting: 'Daylight Window',
  },
  {
    id: 'single-portrait',
    label: 'Desk Webcam (1 Face)',
    shortLabel: 'Desk Webcam',
    description: 'Single-person laptop webcam framing under mixed warm lamp and monitor light.',
    imageUrl: '/src/assets/images/scene_single_portrait_1796036266136.jpg',
    expectedFaces: 1,
    lighting: 'Mixed Desk Lamp',
  },
  {
    id: 'classroom-group',
    label: 'Engineering Lab (4+ Faces)',
    shortLabel: 'Engineering Lab',
    description: 'Wide-angle lab scene with varied head angles and background depth.',
    imageUrl: '/src/assets/images/scene_classroom_group_1796036265570.jpg',
    expectedFaces: 4,
    lighting: 'Overhead Lab',
  },
];
