import {
  Close,
  Download,
  GraphicEq,
  MyLocation,
  PlayArrow,
  Refresh,
  Stop,
  Upload,
} from '@mui/icons-material';
import Tooltip from '@mui/material/Tooltip';
import {UpdateDialog} from '@magenta-rt/common';
import {useEffect, useState} from 'react';
import {A2aButton} from './components/A2aButton';
import {CalibrationCallout} from './components/CalibrationCallout';
import {CalibrationFlow} from './components/CalibrationFlow';
import {DiscoverTuneIcon} from './components/DiscoverTuneIcon';
import {MidiIcon} from './components/MidiIcon';
import {Onboarding} from './components/Onboarding';
import {VolumeButton} from './components/VolumeButton';
import {DEFAULT_MIC_CALIBRATION} from './constants';
import {ErrorAnchor, ErrorProvider, useErrors} from './components/ErrorAnchor';
import {DISPLAY_MODES, Display, type DisplayMode} from './display/Display';
import {OffsetStepper} from './display/OffsetStepper';
import {onNativeEvent, sendParam, useA2aState} from './hooks/useA2aState';
import {ScrollFade} from './components/ScrollFade';
import {A2aParamIndex, isAUv3, postA2aMessage} from './ipc';
import {MidiLearnable} from './midi/MidiLearnable';
import {MidiLearnProvider, useMidiLearnState} from './midi/useMidiLearn';
import {AudioDevicesSection} from './sections/AudioDevicesSection';
import {CalibrationSection} from './sections/CalibrationSection';
import {EngineSettingsSection} from './sections/EngineSettingsSection';
import {
  GenerationDevSection,
  GenerationSection,
} from './sections/GenerationSection';
import {LoopbackSection} from './sections/LoopbackSection';
import {MicCalibrationSection} from './sections/MicCalibrationSection';
import {MirrorSection} from './sections/MirrorSection';
import {usePresets} from './hooks/usePresets';
import {PresetSection} from './sections/PresetSection';
import {PromptDevSection, PromptSection} from './sections/PromptSection';
import {CurrentPromptSection} from './sections/CurrentPromptSection';
import {RoleSection} from './sections/RoleSection';
import {StatsSection} from './sections/StatsSection';
import {StyleTweaksSection} from './sections/StyleTweaksSection';
import styles from './App.module.css';

function formatMinutes(seconds: number) {
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

export default function App() {
  const {state} = useA2aState();
  const [showWorkbench, setShowWorkbench] = useState(false);
  useEffect(
    () => onNativeEvent('toggleDevDrawer', () => setShowWorkbench(s => !s)),
    [],
  );
  const [displayMode, setDisplayMode] = useState<DisplayMode>('Waveform');
  // The calibration flow takes over the right-hand column while open.
  const [calibrating, setCalibrating] = useState(false);
  const [settings, setSettings] = useState(false);
  const [micCalibration, setMicCalibration] = useState(DEFAULT_MIC_CALIBRATION);
  const presets = usePresets(state);
  const canSave = !!state.canSave;
  const midi = useMidiLearnState(state.uiPrefs?.midiMappings ?? {}, {
    presetIds: new Set(
      state.promptPresets?.flatMap(g => g.presets.map(pr => pr.id)),
    ),
    paramSpecs: state.paramSpecs,
  });
  const closeCalibration = () => {
    if (state.isCalibrating) postA2aMessage({type: 'cancelCalibration'});
    setCalibrating(false);
  };
  const transportDisabled = !state.settings?.modelName || state.isLoading;
  // Demos play bundled files, so `inputFile` alone includes them.
  const usingFile = !!state.settings?.inputFile && !state.settings?.demo;
  const devicePair = `${state.inputDevices?.find(d => d.selected)?.id}|${state.outputDevices?.find(d => d.selected)?.id}`;
  // Dismissing the callout clears the outline too, until the device pair
  // changes.
  const [calibrationCalloutDismissedFor, setCalibrationCalloutDismissedFor] =
    useState<string>();
  if (
    calibrationCalloutDismissedFor !== undefined &&
    calibrationCalloutDismissedFor !== devicePair
  ) {
    setCalibrationCalloutDismissedFor(undefined);
  }
  const needsCalibration =
    !!state.ioOffsetEstimated && calibrationCalloutDismissedFor !== devicePair;
  const showCalibrationCallout =
    needsCalibration && !calibrating && !state.resourcesMissing;
  const errors = useErrors(state);
  return (
    <MidiLearnProvider value={midi}>
      <ErrorProvider value={errors}>
        <div className={styles.frame}>
          <div className={`${styles.column} ${styles.main}`}>
            <header className={styles.topBar}>
              <MidiLearnable id="play" className={styles.learnableButton}>
                <A2aButton
                  className={styles.play}
                  primary
                  icon={
                    state.isLoading ? (
                      <span className={`magenta-spinner ${styles.spinner}`} />
                    ) : state.isPlaying ? (
                      <Stop />
                    ) : (
                      <PlayArrow />
                    )
                  }
                  label={state.isPlaying ? 'Stop' : state.controlLabels?.play}
                  disabled={transportDisabled}
                  onClick={() =>
                    postA2aMessage({
                      type: 'togglePlay',
                      value: !state.isPlaying,
                    })
                  }
                />
              </MidiLearnable>
              <div className={styles.volume}>
                <VolumeButton
                  value={state.params[A2aParamIndex.Volume] ?? 0}
                  onChange={v => sendParam(A2aParamIndex.Volume, v)}
                />
              </div>
              <MidiLearnable id="reset" className={styles.learnableButton}>
                <Tooltip
                  title={transportDisabled ? '' : 'Reset the engine'}
                  placement="bottom"
                  arrow
                >
                  <A2aButton
                    icon={<Refresh />}
                    aria-label={state.controlLabels?.reset}
                    disabled={transportDisabled}
                    onClick={() => postA2aMessage({type: 'resetModel'})}
                  />
                </Tooltip>
              </MidiLearnable>
              <ErrorAnchor kind="inputFile">
                <span className={styles.anchor}>
                  <Tooltip
                    title={
                      usingFile
                        ? 'Back to live input'
                        : 'Use an audio file as input'
                    }
                    placement="bottom"
                    arrow
                  >
                    <A2aButton
                      icon={<Upload />}
                      aria-label="Audio file input"
                      selected={usingFile}
                      onClick={() => {
                        if (state.settings?.inputFile) {
                          postA2aMessage({type: 'clearInputFile'});
                        }
                        if (!usingFile) postA2aMessage({type: 'pickInputFile'});
                      }}
                    />
                  </Tooltip>
                </span>
              </ErrorAnchor>
              {/* A DAW records the plugin's output itself. */}
              {!isAUv3 && (
                <Tooltip
                  title={canSave ? 'Save all audio since last reset' : ''}
                  placement="bottom"
                  arrow
                >
                  <A2aButton
                    icon={<Download />}
                    label={
                      canSave && !calibrating ? (
                        <span className={styles.saveTime}>
                          {formatMinutes(state.exportSeconds ?? 0)}
                        </span>
                      ) : undefined
                    }
                    aria-label="Save audio"
                    disabled={!canSave}
                    onClick={() => postA2aMessage({type: 'saveAudio'})}
                  />
                </Tooltip>
              )}
              <div className={styles.spacer} />
              <div className={styles.displayModes}>
                {DISPLAY_MODES.map(m => (
                  <A2aButton
                    key={m}
                    icon={m === 'Waveform' ? <GraphicEq /> : undefined}
                    aria-label={m}
                    selected={m === displayMode}
                    onClick={() => setDisplayMode(m)}
                  />
                ))}
              </div>
              {/* In a DAW the plugin keeps its default offset, so neither
                  Offset nor Calibrate shows. */}
              {!isAUv3 && (
                <>
                  <OffsetStepper state={state} className={styles.offset} />
                  <CalibrationCallout
                    open={showCalibrationCallout}
                    message={
                      <>
                        <b>New audio config detected.</b> Calibrate for better
                        sync.
                      </>
                    }
                    onDismiss={() =>
                      setCalibrationCalloutDismissedFor(devicePair)
                    }
                  >
                    <A2aButton
                      className={[
                        styles.lastButton,
                        needsCalibration &&
                          !calibrating &&
                          styles.needsCalibration,
                      ]
                        .filter(Boolean)
                        .join(' ')}
                      icon={<MyLocation />}
                      label="Calibrate"
                      selected={calibrating}
                      disabled={!!state.settings?.inputFile}
                      onClick={() =>
                        calibrating ? closeCalibration() : setCalibrating(true)
                      }
                    />
                  </CalibrationCallout>
                </>
              )}
            </header>
            <Display state={state} mode={displayMode} />
          </div>
          <div className={`${styles.column} ${styles.side}`}>
            {calibrating ? (
              <CalibrationFlow
                state={state}
                micOptions={micCalibration}
                onClose={() => setCalibrating(false)}
              />
            ) : (
              <>
                <div className={styles.topBar}>
                  <span className={styles.demoLabel}>Demo</span>
                  {[1, 2, 3].map(index => (
                    <A2aButton
                      key={index}
                      className={styles.demoButton}
                      label={String(index)}
                      aria-label={`Demo ${index}`}
                      selected={state.settings?.demo === index}
                      disabled={transportDisabled}
                      onClick={() =>
                        postA2aMessage(
                          state.settings?.demo === index
                            ? {type: 'clearInputFile'}
                            : {type: 'startDemo', index},
                        )
                      }
                    />
                  ))}
                  <div className={styles.spacer} />
                  {/* A DAW maps MIDI to the plugin's parameters itself. */}
                  {!isAUv3 && (
                    <Tooltip
                      title={midi.learning ? '' : 'MIDI Mapping'}
                      placement="bottom"
                      arrow
                    >
                      <A2aButton
                        icon={<MidiIcon />}
                        aria-label="MIDI map"
                        selected={midi.learning}
                        onClick={() => midi.setLearning(!midi.learning)}
                      />
                    </Tooltip>
                  )}
                  <Tooltip
                    title={settings ? '' : 'Settings'}
                    placement="bottom"
                    arrow
                  >
                    <A2aButton
                      icon={<DiscoverTuneIcon />}
                      aria-label="Settings"
                      selected={settings}
                      onClick={() => setSettings(!settings)}
                    />
                  </Tooltip>
                </div>
                <ScrollFade
                  bottom={settings}
                  color="var(--a2a-sand-100)"
                  className={styles.sidebarFade}
                  scrollClassName={styles.sidebar}
                >
                  <CurrentPromptSection state={state} presets={presets} />
                  <div className={styles.page} hidden={settings}>
                    <div className={`panel ${styles.presetCard}`}>
                      <PromptSection />
                      <PresetSection state={state} presets={presets} />
                      <RoleSection state={state} />
                    </div>
                    <MirrorSection state={state} />
                  </div>
                  <div className={styles.page} hidden={!settings}>
                    <StyleTweaksSection state={state} />
                    <GenerationSection state={state} />
                  </div>
                </ScrollFade>
              </>
            )}
          </div>
        </div>
        <div className={styles.workbench} hidden={!showWorkbench}>
          <CalibrationSection state={state} />
          <AudioDevicesSection state={state} />
          <PromptDevSection state={state} />
          <GenerationDevSection state={state} />
          <MicCalibrationSection
            state={state}
            options={micCalibration}
            onChange={setMicCalibration}
          />
          <LoopbackSection state={state} />
          <EngineSettingsSection state={state} />
          <StatsSection state={state} />
          <A2aButton
            className={styles.workbenchClose}
            icon={<Close />}
            aria-label="Close workbench"
            onClick={() => setShowWorkbench(false)}
          />
        </div>
        {state.resourcesMissing && <Onboarding state={state} />}
        <UpdateDialog update={state.update} hidden={state.resourcesMissing} />
      </ErrorProvider>
    </MidiLearnProvider>
  );
}
