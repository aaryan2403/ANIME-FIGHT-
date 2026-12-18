import { CalculateMetadataFunction, Composition } from "remotion";
import { AnimeCut, CutProps } from "./AnimeCut";

const defaultProps: CutProps = {
  fps: 48,
  width: 1920,
  height: 1080,
  durationInFrames: 720,
  shots: [],
  sfx: [],
  dialogue: [],
  ambience: null,
};

const calculateMetadata: CalculateMetadataFunction<CutProps> = ({ props }) => ({
  durationInFrames: props.durationInFrames,
  fps: props.fps,
  width: props.width,
  height: props.height,
});

export const RemotionRoot: React.FC = () => (
  <Composition
    id="AnimeCut"
    component={AnimeCut}
    durationInFrames={defaultProps.durationInFrames}
    fps={defaultProps.fps}
    width={defaultProps.width}
    height={defaultProps.height}
    defaultProps={defaultProps}
    calculateMetadata={calculateMetadata}
  />
);
